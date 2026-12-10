"""Offline pitch tracking and pitch-controllable vocal resynthesis."""

import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ENGINE = "vocal-pitch"
VOCODER_RELEASE = "pc-nsf-hifigan-44.1k-hop512-128bin-2025.02"
VOCODER_NAME = "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02"
VOCODER_URL = f"https://github.com/openvpi/vocoders/releases/download/{VOCODER_RELEASE}/{VOCODER_NAME}.oudep"
VOCODER_SHA = "b297c0c790dbcfe6b2123d87cc20bf8718969f91ffa3170a198c8fb53686155d"
TRACKER_SHA = "648e1a7bf3795f39498841d35c2a100ab4997c045e7d5ed555b02aef0f3dfa32"
TRACKER_REV = "df25b8a1296f183d0bd8ddabeb616f0dcbf26d54"
ASSETS = (("vocoder.onnx", 56616643, VOCODER_SHA), ("rmvpe.onnx", 185845903, TRACKER_SHA))
PACKAGES = ("onnxruntime==1.22.1", "numpy==1.26.4", "scipy==1.13.1", "soundfile==0.13.1", "librosa==0.11.0")
VOCODER_RATE = 44100
VOCODER_HOP = 512
PITCH_RATE = 16000
PITCH_HOP = 160


def supported():
    return platform.system() in ("Windows", "Linux", "Darwin")


def _shared_python(runtime):
    from . import vocal_split
    return vocal_split._python(runtime) if vocal_split._installed(runtime) else None


def _python(runtime):
    return runtime / "vocal-pitch-cpu" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _installed(runtime):
    marker = runtime / "vocal-pitch-installed.txt"
    try:
        if _python(runtime).is_file() and marker.read_text(encoding="utf8") == "\n".join(PACKAGES):
            return _python(runtime)
    except OSError:
        pass
    return _shared_python(runtime)


def ready(runtime, models):
    from .adapters import Weight, _pinned_asset_ready

    return bool(_installed(runtime)) and all(
        _pinned_asset_ready(models / ENGINE / name, Weight(name, size, sha)) for name, size, sha in ASSETS)


def install(runtime, models, report, stop, env):
    from .adapters import Weight, _asset_url, _check_cancel, _download, _pinned_asset_ready, _run

    if not supported():
        raise RuntimeError("Pitch tools are unavailable on this platform.")
    if not _installed(runtime):
        python = _python(runtime)
        if not python.is_file():
            _run([os.environ.get("AKUSTIA_PYTHON", sys.executable), "-m", "venv", str(python.parent.parent)],
                 cwd=runtime, env=env, stop=stop, label="Pitch tools environment", timeout=300)
        report("setup", None, "Installing local pitch tools.")
        _run([str(python), "-m", "pip", "install", "--no-cache-dir", *PACKAGES],
             cwd=runtime, env=env, stop=stop, label="Pitch audio libraries", timeout=900)
        _run([str(python), "-c", "import numpy, scipy, soundfile, onnxruntime, librosa"],
             cwd=runtime, env=env, stop=stop, label="Pitch runtime check", timeout=60)
        (runtime / "vocal-pitch-installed.txt").write_text("\n".join(PACKAGES), encoding="utf8")
    folder = models / ENGINE
    folder.mkdir(parents=True, exist_ok=True)
    vocoder = Weight(*ASSETS[0])
    if not _pinned_asset_ready(folder / vocoder.name, vocoder):
        with TemporaryDirectory(dir=folder) as temp:
            work = Path(temp)
            archive = work / "vocoder.oudep"
            _download(VOCODER_URL, archive, Weight(archive.name, 52760610,
                      "ba7d43142d41f6900c8264b5662ca7125a50feb8760bb8b9615c61a8f5e6902e"),
                      report, stop, "vocal pitch synthesis files")
            with ZipFile(archive) as bundle:
                target = work / vocoder.name
                with bundle.open(f"{VOCODER_NAME}.onnx") as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
                if not _pinned_asset_ready(target, vocoder):
                    raise RuntimeError("The pitch synthesis file failed verification.")
                _check_cancel(stop)
                target.replace(folder / target.name)
                for notice in ("NOTICE.txt", "STATEMENTS.txt"):
                    (folder / notice).write_bytes(bundle.read(notice))
    tracker = Weight(*ASSETS[1])
    _download(_asset_url("Scicom-intl/rmvpe-onnx", TRACKER_REV, tracker.name), folder / tracker.name,
              tracker, report, stop, "vocal pitch detection files")


def options(raw):
    if not isinstance(raw, dict) or not raw.keys() <= {"mode", "semitones"}:
        raise ValueError("Choose a supported pitch adjustment.")
    mode, value = raw.get("mode", "manual"), raw.get("semitones", 0)
    if mode not in ("manual", "match", "octave") or type(value) not in (int, float) or not -12 <= value <= 12:
        raise ValueError("Choose a pitch shift from -12 to +12 semitones.")
    return {"mode": mode, "semitones": value}


def _shift_between(source, reference, mode):
    delta = 12 * math.log2(reference / source)
    return max(-12, min(12, round(delta / 12) * 12 if mode == "octave" else round(delta, 1)))


def run(runtime, models, source, reference, target, settings, report, stop, env):
    from .adapters import _run

    if not ready(runtime, models):
        raise ValueError("Set up Vocal pitch before starting this job.")
    report("Matching pitch", 8, "Measuring vocal pitch.")
    meta = target.with_suffix(".json")
    failure = {
        "SOURCE_UNVOICED": "A clear pitch could not be measured in the source vocal.",
        "REFERENCE_UNVOICED": "A clear pitch could not be measured in the reference. Choose a recording with sustained notes.",
    }
    failure_detail = None

    def observe(line):
        nonlocal failure_detail
        key = line.strip()
        if key in failure:
            failure_detail = failure[key]
        if key.startswith("PITCH_PROGRESS "):
            value = int(key.partition(" ")[2])
            report("Matching pitch", value, "Rendering the adjusted vocal.")

    env = {**env, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    try:
        _run([str(_installed(runtime)), "-u", str(Path(__file__).resolve()),
              str(models / ENGINE), str(source), str(reference or ""), str(target),
              json.dumps(settings)], cwd=target.parent, env=env, stop=stop, observe=observe,
             label="Vocal pitch", timeout=3600)
    except RuntimeError:
        if failure_detail:
            raise ValueError(failure_detail) from None
        raise
    return json.loads(meta.read_text(encoding="utf8"))


def _resample(audio, source, target):
    from scipy.signal import resample_poly

    divisor = math.gcd(source, target)
    return audio if source == target else resample_poly(audio, target // divisor, source // divisor, axis=0)


def _pitch(session, audio):
    import numpy as np

    cents = 1997.3794084376191 + 20 * np.arange(360)
    hop = PITCH_HOP
    count = len(audio) // hop + 1
    track = np.zeros(count, dtype=np.float32)
    for first in range(0, count, 800):
        last = min(count, first + 800)
        start = max(0, first - 45)
        end = min(len(audio), (last + 45) * hop)
        y = audio[start * hop:end]
        if np.max(np.abs(y), initial=0) < .0002:
            continue
        scores = session.run(["salience"], {"audio": np.ascontiguousarray(y[None], dtype=np.float32)})[0][0]
        scores = scores[first - start:last - start]
        bins = np.clip(scores.argmax(axis=1)[:, None] + np.arange(-4, 5), 0, 359)
        weights = np.take_along_axis(scores, bins, axis=1)
        estimate = 10 * 2 ** ((weights * cents[bins]).sum(axis=1) /
                              np.maximum(weights.sum(axis=1), 1e-8) / 1200)
        track[first:first + len(scores)] = np.where(scores.max(axis=1) >= .20, estimate, 0)
    return track


def _render(session, audio, contour):
    import librosa
    import numpy as np

    hop = VOCODER_HOP
    frames = math.ceil(len(audio) / hop)
    bank = librosa.filters.mel(sr=VOCODER_RATE, n_fft=2048, n_mels=128, fmin=40, fmax=16000)
    output = np.empty(frames * hop, dtype=np.float32)
    overlap = 8
    for first in range(0, frames, 256 - overlap):
        last = min(frames, first + 256)
        low, high = max(0, first - 20), min(frames, last + 20)
        window = audio[low * hop:min(len(audio), high * hop)]
        # Compute local features with context. The center of each frame follows the F0 clock.
        magnitude = np.abs(librosa.stft(window, n_fft=2048, hop_length=hop, pad_mode="reflect"))
        bank_output = np.log(np.clip(bank @ magnitude[:, :high - low], 1e-5, None)).T
        f0 = contour[low:high]
        data = session.run(["waveform"], {
            "mel": np.ascontiguousarray(bank_output[None], dtype=np.float32),
            "f0": np.ascontiguousarray(f0[None], dtype=np.float32),
        })[0][0]
        block = data[(first - low) * hop:(last - low) * hop]
        start, end = first * hop, last * hop
        if first:
            length = min(overlap * hop, len(block))
            weight = np.linspace(0, 1, length, dtype=np.float32)
            block[:length] = output[start:start + length] * (1 - weight) + block[:length] * weight
        output[start:end] = block
        print(f"PITCH_PROGRESS {40 + round(54 * last / frames)}", flush=True)
        if last == frames:
            break
    return output[:len(audio)]


def _worker(models, source, reference, destination, settings):
    import numpy as np
    import onnxruntime as ort
    import soundfile as sf
    from scipy.ndimage import gaussian_filter1d

    def session(name):
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = min(os.cpu_count() or 1, 4)
        settings.inter_op_num_threads = 1
        return ort.InferenceSession(str(Path(models) / name), settings, providers=["CPUExecutionProvider"])

    def fail(reason):
        print(reason, flush=True)
        raise SystemExit(1)

    data, rate = sf.read(source, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    tracker = session("rmvpe.onnx")
    pitch = _pitch(tracker, _resample(mono, rate, PITCH_RATE))
    voiced = pitch[pitch > 0]
    if len(voiced) < 15:
        fail("SOURCE_UNVOICED")
    measured = float(np.median(voiced))
    matched = None
    shift = settings["semitones"]
    if reference:
        ref, ref_rate = sf.read(reference, dtype="float32", always_2d=True)
        target_pitch = _pitch(tracker, _resample(ref.mean(axis=1), ref_rate, PITCH_RATE))
        target_pitch = target_pitch[target_pitch > 0]
        if len(target_pitch) < 15:
            fail("REFERENCE_UNVOICED")
        matched = float(np.median(target_pitch))
        shift = _shift_between(measured, matched, settings["mode"])
    del tracker
    if abs(shift) < 0.05:
        shutil.copyfile(source, destination)
    else:
        source_44k = _resample(mono, rate, VOCODER_RATE)
        times = np.arange(len(pitch)) * (PITCH_HOP / PITCH_RATE)
        frames = math.ceil(len(source_44k) / VOCODER_HOP)
        mel_times = np.arange(frames) * (VOCODER_HOP / VOCODER_RATE)
        ids = np.minimum(np.rint(mel_times * PITCH_RATE / PITCH_HOP).astype(int), len(pitch) - 1)
        interp = np.interp(mel_times, times[pitch > 0], pitch[pitch > 0])
        shifted = np.where(pitch[ids] > 0, interp * 2 ** (shift / 12), 0)
        synthesized = _render(session("vocoder.onnx"), source_44k, shifted)
        synth = _resample(synthesized, VOCODER_RATE, rate)[:len(mono)]
        synth = np.pad(synth, (0, len(mono) - len(synth)))
        # Keep the original unvoiced consonants and any stereo side signal there.
        weight = gaussian_filter1d((pitch > 0).astype(np.float32), 1.0, mode="nearest")
        blend = np.interp(np.arange(len(data)) / rate, times, weight).astype(np.float32)[:, None]
        mixed = data * (1 - blend) + synth[:, None] * blend
        if not np.isfinite(mixed).all():
            raise RuntimeError("Pitch adjustment returned invalid audio.")
        peak = float(np.max(np.abs(mixed), initial=0))
        sf.write(destination, mixed * min(1.0, .99 / max(peak, 1e-8)), rate, subtype="PCM_16")
    Path(destination).with_suffix(".json").write_text(json.dumps({
        "semitones": shift, "source_hz": measured, "reference_hz": matched,
    }), encoding="utf8")


if __name__ == "__main__":
    _worker(*sys.argv[1:5], json.loads(sys.argv[5]))
