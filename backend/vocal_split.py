"""Local singer diarization and sample-aligned stem routing."""

from contextlib import ExitStack
import json
from math import isfinite
import os
from pathlib import Path
import platform
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ENGINE = "singer-split"
MAX_SINGERS = 12
REVISION = "844f5555b0a98acd0931511fc641a8c5b8ba92c7"
SOURCE_SHA = "0b700a75558abf77d3b5ff03144346baa51d6d8dbc137084d1e0500bf5de8b76"
MODEL_FILES = (
    ("BUT-FIT/diarizen-wavlm-large-s80-md-v2", "027b3e221b9d81dce2be794084f1dbd3ba2da403", (
        ("config.toml", 657, "6eb3dab9c3892efc4a271ef5f88b5453e6e96789961084a15e88ca352de98503"),
        ("plda/plda.npz", 133852, "9b77bcd840692710dd3496f62ecfeed8d8e5f002fd991b785079b244eab7d255"),
        ("plda/xvec_transform.npz", 134376, "325f1ce8e48f7e55e9c8aa47e05d2766b7c48c4b25b8de8dd751e7a4cc5fbe8f"),
        ("pytorch_model.bin", 278071526, "689a10f0cbde6345b4bf9b1670cf3196488634b34e5b07bea0fe40d508e1196b"),
    )),
    ("pyannote/wespeaker-voxceleb-resnet34-LM", "837717ddb9ff5507820346191109dc79c958d614", (
        ("pytorch_model.bin", 26645418, "366edf44f4c80889a3eb7a9d7bdf02c4aede3127f7dd15e274dcdb826b143c56"),
    )),
)
PACKAGES = ("numpy==1.26.4", "scipy==1.13.1", "onnxruntime==1.22.1", "toml==0.10.2",
            "huggingface-hub==0.34.4", "speechbrain==1.0.3", "lightning==2.5.3",
            "torchmetrics==1.7.4", "psutil==7.0.0", "accelerate==1.6.0", "soundfile==0.13.1", "librosa==0.11.0")
TORCH = ("torch==2.8.0", "torchaudio==2.8.0")
OPTIONS = {"singers": 0, "isolated": False, "clustering": "adaptive", "step": 0.1,
           "smooth": True, "min_turn": 0.15}
SHARED = "singers-shared.wav"
LABELS = {SHARED: "Shared or unassigned vocals",
          **{f"singer-{i:02}.wav": f"Singer {i}" for i in range(1, MAX_SINGERS + 1)}}


def settings(raw):
    if not isinstance(raw, dict) or not raw.keys() <= OPTIONS.keys():
        raise ValueError("Choose valid singer analysis options.")
    values = {**OPTIONS, **raw}
    if type(values["singers"]) is not int or not 0 <= values["singers"] <= MAX_SINGERS:
        raise ValueError("Choose Auto or a singer count from 1 to 12.")
    if (type(values["isolated"]) is not bool or type(values["smooth"]) is not bool
            or values["clustering"] not in ("adaptive", "hierarchical")
            or values["step"] not in (0.1, 0.25, 0.5)
            or type(values["min_turn"]) not in (int, float)
            or not 0 <= values["min_turn"] <= 1):
        raise ValueError("Choose valid singer analysis options.")
    if values["singers"]:
        values["clustering"] = "hierarchical"
    return values


def _python(runtime):
    return runtime / "singer-analysis-cpu" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _marker(runtime):
    return runtime / "singer-analysis-installed.txt"


def _assets(models):
    from .adapters import Weight, _asset_url
    for index, (repo, revision, files) in enumerate(MODEL_FILES):
        for filename, size, digest in files:
            path = models / ENGINE / str(index) / filename
            yield _asset_url(repo, revision, filename), path, Weight(filename, size, digest)


def supported():
    return platform.system() in ("Windows", "Linux", "Darwin") and not (
        platform.system() == "Darwin" and platform.machine() == "x86_64")


def _installed(runtime):
    try:
        return _python(runtime).is_file() and _marker(runtime).read_text(encoding="utf8") == REVISION
    except OSError:
        return False


def ready(runtime, models):
    from .adapters import _pinned_asset_ready
    return _installed(runtime) and all(_pinned_asset_ready(path, weight)
                                       for _, path, weight in _assets(models))


def install(runtime, models, report, stop, env):
    from .adapters import Weight, _download, _run
    if not supported():
        raise RuntimeError("Singer analysis is unavailable on this platform.")
    python = _python(runtime)
    if not _installed(runtime):
        report("setup", None, "Installing the singer analysis tools.")
        with TemporaryDirectory(dir=runtime) as temp:
            work = Path(temp)
            archive = work / "source.zip"
            _download(f"https://codeload.github.com/BUTSpeechFIT/DiariZen/zip/{REVISION}", archive,
                      Weight(archive.name, 9512874, SOURCE_SHA), report, stop, "singer analysis tools")
            with ZipFile(archive) as bundle:
                bundle.extractall(work)
            source = work / f"DiariZen-{REVISION}"
            if not python.is_file():
                base = os.environ.get("AKUSTIA_PYTHON", sys.executable)
                _run([base, "-m", "venv", str(python.parent.parent)], cwd=runtime, env=env, stop=stop,
                     label="Singer analysis environment", timeout=300)
            torch_args = [] if platform.system() == "Darwin" else ["--index-url", "https://download.pytorch.org/whl/cpu"]
            for args in ((*TORCH, *torch_args), (*PACKAGES, str(source), str(source / "pyannote-audio"))):
                _run([str(python), "-m", "pip", "install", "--no-cache-dir", *args], cwd=work, env=env,
                     stop=stop, label="Singer analysis libraries", timeout=1200)
        _run([str(python), "-c", "from diarizen.pipelines.inference import DiariZenPipeline"], cwd=runtime,
             env=env, stop=stop, label="Singer analysis runtime check", timeout=120)
        _marker(runtime).write_text(REVISION, encoding="utf8")
    for url, path, weight in _assets(models):
        _download(url, path, weight, report, stop, "singer analysis files")


def analyze(runtime, models, source, target, options, report, stop, env):
    from .adapters import _run
    if not ready(runtime, models):
        raise RuntimeError("Open Akustia setup and install singer analysis.")
    model = models / ENGINE
    env = {**env, "CUDA_VISIBLE_DEVICES": "-1", "HF_HUB_OFFLINE": "1",
           # The worker opens only publisher checkpoints verified against pinned hashes.
           "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1", "OMP_NUM_THREADS": str(max(1, min(6, (os.cpu_count() or 2) // 2)))}
    phases = {"Extracting segmentations.": 54, "Extracting Embeddings.": 66, "Clustering.": 79}

    def observe(line):
        if (progress := phases.get(line.strip())) is not None:
            report("Finding singers", progress, "Identifying singers in the vocal track.")

    _run([str(_python(runtime)), "-u", str(Path(__file__).resolve()), str(model), str(source),
          str(target), json.dumps(options)], cwd=target.parent, env=env, stop=stop, observe=observe,
         label="Singer analysis", timeout=7200)
    return json.loads(target.read_text(encoding="utf8"))


def write_stems(source, out, turns, options, stop, *, layout=None, analysis=None):
    """Route the original stereo samples once, retaining shared and unassigned audio."""
    from .adapters import _check_cancel

    import numpy as np
    import soundfile as sf

    with sf.SoundFile(source) as audio, ExitStack() as stack:
        _stereo_pcm(audio)
        rate, length = audio.samplerate, audio.frames
        width = 2 * (3 if audio.subtype == "PCM_24" else 2)
        events = {}
        indices = {}
        for start, end, label in sorted(turns):
            if not isfinite(start) or not isfinite(end):
                continue
            first = max(0, min(length, round(start * rate)))
            last = max(0, min(length, round(end * rate)))
            if last - first < max(1, round(options["min_turn"] * rate)):
                continue
            index = indices.setdefault(label, len(indices) + 1)
            for edge, change in ((first, 1), (last, -1)):
                events.setdefault(edge, []).append((index, change))
        if not indices:
            for block in audio.blocks(blocksize=8192, dtype="int32"):
                _check_cancel(stop)
                if block.any():
                    audio.seek(0)
                    break
            else:
                raise ValueError("No distinct singers were detected. Try a clean vocal track or reduce the minimum turn length.")
        if len(indices) > MAX_SINGERS:
            raise ValueError("Too many singers were detected. Enter a singer count or use a shorter clip.")

        active, writers = {}, {}
        used = set()
        # Plan intervals before opening files so an overlapping-only label cannot produce a silent singer stem.
        intervals = []
        cursor = 0
        for edge, changes in sorted({**events, length: events.get(length, [])}.items()):
            if edge > cursor:
                label = next(iter(active)) if len(active) == 1 else 0
                category = "assigned" if label else "overlap" if active else "unassigned"
                if intervals and intervals[-1][:2] == (label, category):
                    intervals[-1] = (label, category, intervals[-1][2] + edge - cursor)
                else:
                    intervals.append((label, category, edge - cursor))
                used.add(label)
            for index, change in changes:
                count = active.get(index, 0) + change
                if count:
                    active[index] = count
                else:
                    active.pop(index)
            cursor = edge
        numbered = {index: number for number, index in enumerate(sorted(used - {0}), start=1)}
        if shutil.disk_usage(out).free < len(used) * (length * width + 4096):
            raise RuntimeError("There is not enough disk space to export the singer tracks.")

        def filename(index):
            return f"singer-{numbered[index]:02}.wav" if index else SHARED
        for index in sorted(used):
            stream = stack.enter_context(sf.SoundFile(out / filename(index), "w", rate, 2, subtype=audio.subtype))
            writers[index] = stream
        if layout is not None:
            positions = {}
            start = 0
            for label, _, frames in intervals:
                positions.setdefault(filename(label), []).append([start, start + frames])
                start += frames
            layout.write_text(json.dumps(positions), encoding="utf8")
        coverage = {}
        tracking = analysis is not None
        meter_frames = max(1, rate // 50)
        block_frames = max(1, 8192 // meter_frames) * meter_frames if tracking else 8192

        for label, category, frames in intervals:
            audible = 0
            while frames:
                _check_cancel(stop)
                size = min(frames, block_frames)
                block = _read_pcm(audio, size)
                if tracking:
                    # Ignore quiet gaps in the report while writing every source sample.
                    powers = np.square(block, dtype=np.float64).mean(axis=1)
                    windows, remainder = divmod(size, meter_frames)
                    window_samples = windows * meter_frames
                    cutoff = (96 * 65536) ** 2
                    if windows:
                        audible += meter_frames * np.count_nonzero(
                            powers[:window_samples].reshape(windows, meter_frames).mean(axis=1) >= cutoff)
                    if remainder and powers[window_samples:].mean() >= cutoff:
                        audible += remainder
                silence = np.zeros_like(block)
                for index, writer in writers.items():
                    writer.write(block if index == label else silence)
                frames -= size
            if tracking and audible:
                key = filename(label) if category == "assigned" else category
                segments, samples = coverage.get(key, (0, 0))
                coverage[key] = (segments + 1, samples + audible)
        if tracking:
            def describe(key):
                segments, samples = coverage.get(key, (0, 0))
                return {"sections": segments, "seconds": round(samples / rate, 2)}

            named = {filename(label): describe(filename(label)) for label in sorted(numbered)}
            analysis.update(detected_singers=len(indices), exported_singers=len(numbered),
                            expected_singers=options.get("singers") or None,
                            overlap=describe("overlap"), unassigned=describe("unassigned"),
                            tracks=named)
        return [filename(index) for index in sorted(used, key=lambda index: index or MAX_SINGERS + 1)]


def keep_turns(converted, original, target, spans, stop):
    """Drop any generated sound outside the original singer's assigned turns."""
    from .adapters import _check_cancel

    import soundfile as sf

    with sf.SoundFile(converted) as audio, sf.SoundFile(original) as guide:
        _stereo_pcm(audio)
        _stereo_pcm(guide)
        frames = audio.frames
        if (audio.samplerate, frames) != (guide.samplerate, guide.frames):
            raise ValueError("The converted vocal and singer guide use different timelines.")
        with sf.SoundFile(target, "w", audio.samplerate, 2, format="WAV", subtype=audio.subtype) as out:
            if spans is None:
                # Earlier split jobs stored the mask directly in the WAV samples.
                for first in range(0, frames, 8192):
                    _check_cancel(stop)
                    count = min(8192, frames - first)
                    block = _read_pcm(audio, count)
                    source = _read_pcm(guide, count)
                    block[~source.any(axis=1)] = 0
                    out.write(block)
                return

            cursor = 0
            for first, last in [*spans, (frames, frames)]:
                _check_cancel(stop)
                if not cursor <= first <= last <= frames:
                    raise ValueError("The saved singer turns do not fit this track.")
                for keep, size in ((False, first - cursor), (True, last - first)):
                    while size:
                        _check_cancel(stop)
                        batch = min(size, 8192)
                        block = _read_pcm(audio, batch)
                        if not keep:
                            block.fill(0)
                        out.write(block)
                        size -= batch
                cursor = last


def _stereo_pcm(audio):
    if audio.channels != 2 or audio.format not in ("WAV", "WAVEX", "RF64") or audio.subtype not in ("PCM_16", "PCM_24"):
        raise ValueError("Choose a stereo 16- or 24-bit PCM WAV for singer processing.")


def _read_pcm(audio, frames):
    # libsndfile left-aligns both 16- and 24-bit words in int32. This keeps
    # every source bit while reading a bounded block.
    block = audio.read(frames, dtype="int32", always_2d=True)
    if len(block) != frames:
        raise ValueError("The singer audio ended before all expected samples could be read.")
    return block


def conversion_regions(spans, frames, rate):
    """Keep phrase context while skipping long stretches assigned to other singers."""
    if not spans or frames < 30 * rate:
        return []
    regions = []
    for first, last in spans:
        first = max(0, first - rate)
        last = min(frames, last + rate)
        if regions and first - regions[-1][1] <= 5 * rate:
            regions[-1][1] = max(regions[-1][1], last)
        else:
            regions.append([first, last])
    covered = sum(last - first for first, last in regions)
    return regions if covered < frames * .8 else []


def checkpoint_regions(regions, frames, rate, seconds):
    """Bound each render while retaining overlap for a smooth join."""
    limit = round(max(5, seconds) * rate)
    overlap = rate // 4
    parts = []
    for first, last in regions or [(0, frames)]:
        while last - first > limit:
            # Split a short remainder evenly so the final render has enough vocal context.
            size = min(limit, (last - first + overlap + 1) // 2) if last - first <= limit + rate else limit
            end = first + size
            parts.append((first, end))
            first = end - overlap
        if first < last:
            parts.append((first, last))
    return parts


def assemble_regions(parts, target, frames, rate, stop):
    """Place each finished fragment back at its original sample position."""
    from .adapters import _check_cancel

    import numpy as np
    import soundfile as sf

    parts = list(parts)
    subtypes = set()
    for first, last, path in parts:
        _check_cancel(stop)
        fragment = sf.info(path)
        _stereo_pcm(fragment)
        if fragment.samplerate != rate or fragment.frames != last - first or not 0 <= first < last <= frames:
            raise ValueError("A converted audio section changed the track length.")
        subtypes.add(fragment.subtype)
    subtype = "PCM_24" if "PCM_24" in subtypes else "PCM_16"
    quantum = 256 if subtype == "PCM_24" else 65536
    with sf.SoundFile(target, "w", rate, 2, format="WAV", subtype=subtype) as output:
        def silence(count):
            while count:
                _check_cancel(stop)
                batch = min(8192, count)
                output.write(np.zeros((batch, 2), dtype=np.int32))
                count -= batch

        cursor = 0
        tail = None
        for index, (first, last, path) in enumerate(parts):
            if first < cursor or (tail is not None and first != cursor):
                raise ValueError("The saved audio sections do not join on the original timeline.")
            if first > cursor:
                silence(first - cursor)
            with sf.SoundFile(path) as fragment:
                overlap = 0
                if tail is not None:
                    overlap = len(tail)
                    head = _read_pcm(fragment, overlap)
                    fade = np.linspace(0, 1, overlap)[:, None]
                    blended = np.rint((tail * (1 - fade) + head * fade) / quantum) * quantum
                    output.write(blended.astype(np.int32))
                next_start = parts[index + 1][0] if index + 1 < len(parts) else last
                keep = max(0, last - next_start)
                remaining = last - first - overlap - keep
                if remaining < 0:
                    raise ValueError("The saved audio sections overlap more than once.")
                while remaining:
                    _check_cancel(stop)
                    batch = min(8192, remaining)
                    output.write(_read_pcm(fragment, batch))
                    remaining -= batch
                tail = _read_pcm(fragment, keep) if keep else None
            cursor = last - keep
        silence(frames - cursor)


def _worker(model, source, target, options):
    import toml
    from diarizen.pipelines.inference import DiariZenPipeline

    foundation = Path(model) / "0"
    config = toml.load(str(foundation / "config.toml"))
    config["inference"]["args"].update(segmentation_step=options["step"], batch_size=4,
                                       apply_median_filtering=options["smooth"])
    if options["clustering"] == "hierarchical":
        count = options["singers"]
        # VBx ignores count constraints. The upstream hierarchical implementation uses both.
        config["clustering"]["args"].update(method="AgglomerativeClustering", min_cluster_size=1,
                                            ahc_threshold=0.7, min_speakers=count or 1,
                                            max_speakers=count or MAX_SINGERS)
    pipeline = DiariZenPipeline(foundation, str(Path(model) / "1" / "pytorch_model.bin"), config_parse=config)
    result = pipeline(source)
    Path(target).write_text(json.dumps([(turn.start, turn.end, str(label))
                                       for turn, _, label in result.itertracks(yield_label=True)]), encoding="utf8")


if __name__ == "__main__":
    _worker(*sys.argv[1:4], json.loads(sys.argv[4]))
