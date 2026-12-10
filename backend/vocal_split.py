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
import wave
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


def write_stems(source, out, turns, options, stop, *, layout=None):
    """Route the original stereo samples once, retaining shared and unassigned audio."""
    from .adapters import _check_cancel
    with wave.open(str(source), "rb") as audio, ExitStack() as stack:
        rate, length = audio.getframerate(), audio.getnframes()
        width = audio.getnchannels() * audio.getsampwidth()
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
            for block in iter(lambda: audio.readframes(8192), b""):
                _check_cancel(stop)
                if any(block):
                    audio.rewind()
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
                intervals.append((label, edge - cursor))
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
            stream = stack.enter_context(wave.open(str(out / filename(index)), "wb"))
            stream.setparams(audio.getparams())
            writers[index] = stream
        if layout is not None:
            positions = {}
            start = 0
            for label, frames in intervals:
                positions.setdefault(filename(label), []).append([start, start + frames])
                start += frames
            layout.write_text(json.dumps(positions), encoding="utf8")
        for label, frames in intervals:
            while frames:
                _check_cancel(stop)
                size = min(frames, 8192)
                block = audio.readframes(size)
                silence = bytes(size * width)
                for index, writer in writers.items():
                    writer.writeframesraw(block if index == label else silence)
                frames -= size
        return [filename(index) for index in sorted(used, key=lambda index: index or MAX_SINGERS + 1)]


def keep_turns(converted, original, target, spans, stop):
    """Drop any generated sound outside the original singer's assigned turns."""
    from .adapters import _check_cancel
    with wave.open(str(converted), "rb") as audio, wave.open(str(original), "rb") as guide, \
            wave.open(str(target), "wb") as out:
        out.setparams(audio.getparams())
        frames = audio.getnframes()
        width = audio.getnchannels() * audio.getsampwidth()
        if spans is None:
            # Earlier split jobs stored the mask directly in the WAV samples.
            import numpy as np

            for first in range(0, frames, 8192):
                _check_cancel(stop)
                count = min(8192, frames - first)
                block = np.frombuffer(audio.readframes(count), dtype="<i2").reshape(count, -1).copy()
                source = np.frombuffer(guide.readframes(count), dtype="<i2").reshape(count, -1)
                block[~source.any(axis=1)] = 0
                out.writeframesraw(block.tobytes())
            return

        cursor = 0
        boundaries = [*spans, (frames, frames)]
        for first, last in boundaries:
            _check_cancel(stop)
            for keep, size in ((False, first - cursor), (True, last - first)):
                while size > 0:
                    _check_cancel(stop)
                    batch = min(size, 8192)
                    block = audio.readframes(batch)
                    out.writeframesraw(block if keep else bytes(batch * width))
                    size -= batch
            cursor = last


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
    limit = max(5, seconds) * rate
    overlap = rate // 4
    parts = []
    for first, last in regions or [(0, frames)]:
        while last - first > limit + overlap:
            end = first + limit
            parts.append((first, end))
            first = end - overlap
        parts.append((first, last))
    return parts


def assemble_regions(parts, target, frames, rate, stop):
    """Place each finished fragment back at its original sample position."""
    from .adapters import _check_cancel

    import numpy as np

    with wave.open(str(target), "wb") as output:
        output.setparams((2, 2, rate, frames, "NONE", "not compressed"))

        def silence(count):
            while count:
                _check_cancel(stop)
                batch = min(8192, count)
                output.writeframesraw(bytes(4 * batch))
                count -= batch

        cursor = 0
        tail = None
        for index, (first, last, path) in enumerate(parts):
            if first > cursor:
                silence(first - cursor)
            with wave.open(str(path), "rb") as fragment:
                if fragment.getnframes() != last - first:
                    raise ValueError("A converted audio section changed the track length.")
                overlap = 0
                if tail is not None:
                    overlap = len(tail)
                    head = np.frombuffer(fragment.readframes(overlap), dtype="<i2").reshape(-1, 2)
                    fade = np.linspace(0, 1, overlap, dtype=np.float32)[:, None]
                    blended = np.rint(tail * (1 - fade) + head * fade).astype("<i2")
                    output.writeframesraw(blended.tobytes())
                next_start = parts[index + 1][0] if index + 1 < len(parts) else last
                keep = max(0, last - next_start)
                remaining = last - first - overlap - keep
                while remaining:
                    _check_cancel(stop)
                    batch = min(8192, remaining)
                    output.writeframesraw(fragment.readframes(batch))
                    remaining -= batch
                tail = np.frombuffer(fragment.readframes(keep), dtype="<i2").reshape(-1, 2) if keep else None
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
