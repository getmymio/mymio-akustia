"""Pinned, offline ClearVoice workers for the two 48 kHz model stages."""

from argparse import Namespace
from pathlib import Path
import os
import platform
import re
import sys


RATE = 48000
WEIGHTS = {
    "se": ("MossFormer2_SE_48K", "eff8c97925c8bec812af707814b3e5d777fd4503", (
        ("last_best_checkpoint.pt", 221552019, "03692b9f773bbd6bb43b9c5a41f96b1e28affd66e13796b7bec66ad3d8b227c6"),
    )),
    "sr": ("MossFormer2_SR_48K", "39eb1f25ea84f5e0315ade9ac0070fff216fc690", (
        ("last_best_checkpoint_m.pt", 218471889, "6cbadb2b6b839e444bb65223c69eea162c8ad08f36e9d0a64144672c4095ab36"),
        ("last_best_checkpoint_g.pt", 220712702, "0bdd13c21466f5963d9d1f86a9d84fc6196868318fe22c6b0a750f041805adda"),
    )),
}
PACKAGES = ("numpy==1.26.4", "scipy==1.13.1", "soundfile==0.12.1", "librosa==0.10.2",
            "einops==0.8.2", "rotary-embedding-torch==0.9.2", "PyYAML==6.0.2",
            "joblib==1.5.3", "pydub==0.25.1", "torchinfo==1.8.0")


def assets(runtime, models, kind):
    from .adapters import Weight, _asset_url
    from .mossformer_sources import SOURCE_FILES, SOURCE_REVISION

    source = f"https://raw.githubusercontent.com/modelscope/ClearerVoice-Studio/{SOURCE_REVISION}/clearvoice/clearvoice/"
    for filename, size, sha in SOURCE_FILES:
        if not size or f"mossformer2_{'sr' if kind == 'se' else 'se'}/" in filename:
            continue
        yield source + filename, runtime / "clearvoice-source" / "clearvoice" / filename, Weight(filename, size, sha)
    model, revision, weights = WEIGHTS[kind]
    for filename, size, sha in weights:
        yield _asset_url(f"alibabasglab/{model}", revision, filename), models / model / filename, Weight(filename, size, sha)


def worker_python(runtime):
    suffix = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    return Path(os.environ.get("AKUSTIA_MOSSFORMER_PYTHON", runtime / "mossformer-cpu" / suffix)).resolve()


def supported():
    return bool(os.environ.get("AKUSTIA_MOSSFORMER_PYTHON")) or (
        platform.system() in ("Windows", "Linux", "Darwin")
        and not (platform.system() == "Darwin" and platform.machine().lower() == "x86_64")
    )


def runtime_identity(exe):
    return "\n".join((str(exe), str(exe.stat().st_mtime_ns), "torch==2.8.0", *PACKAGES))


def runtime_ready(runtime):
    try:
        exe = worker_python(runtime)
        return (runtime / "mossformer-runtime.txt").read_text(encoding="utf-8") == runtime_identity(exe)
    except OSError:
        return False


def model_ready(runtime, models, kind):
    from .adapters import _pinned_asset_ready
    return all(_pinned_asset_ready(path, weight) for _, path, weight in assets(runtime, models, kind))


def install(runtime, models, kind, report, stop, env):
    from .adapters import _download, _run

    if not supported():
        raise RuntimeError("MossFormer2 needs a compatible local PyTorch CPU runtime on this computer.")
    exe = worker_python(runtime)
    if not runtime_ready(runtime):
        report("setup", None, "Installing the shared CPU audio tools.")
        if "AKUSTIA_MOSSFORMER_PYTHON" not in os.environ:
            root = runtime / "mossformer-cpu"
            base = os.environ.get("AKUSTIA_PYTHON", sys.executable)
            _run([base, "-m", "venv", str(root)], cwd=runtime, env=env, stop=stop,
                 label="MossFormer2 environment", timeout=300)
            torch = ["torch==2.8.0", "torchaudio==2.8.0"]
            if platform.system() != "Darwin":
                torch += ["--index-url", "https://download.pytorch.org/whl/cpu"]
            _run([str(exe), "-m", "pip", "install", *torch], cwd=runtime, env=env, stop=stop,
                 label="MossFormer2 PyTorch", timeout=900)
            _run([str(exe), "-m", "pip", "install", *PACKAGES], cwd=runtime, env=env, stop=stop,
                 label="MossFormer2 audio libraries", timeout=600)
        _run([str(exe), "-c", "import torch,torchaudio,numpy,scipy,soundfile,librosa,einops,yaml,joblib,"
                             "pydub,rotary_embedding_torch,torchinfo"],
             cwd=runtime, env=env, stop=stop, label="MossFormer2 runtime check", timeout=120)
        (runtime / "mossformer-runtime.txt").write_text(runtime_identity(exe), encoding="utf-8")
    for url, path, weight in assets(runtime, models, kind):
        _download(url, path, weight, report, stop, WEIGHTS[kind][0])


def run_worker(runtime, models, kind, source, target, report, stop, env):
    from .adapters import _run

    if not runtime_ready(runtime) or not model_ready(runtime, models, kind):
        raise RuntimeError("Open Akustia setup and install the selected vocal processing tool.")
    model = WEIGHTS[kind][0]
    stage = "cleanup" if kind == "se" else "restoration"
    operation = "Noise reduction" if kind == "se" else "Restoration"
    report(stage, 0, f"Loading vocal {operation.lower()}.")

    def progress(line):
        line = line.strip()
        if line == "RESTORATION_PRESERVED_SECTION":
            report(stage, None, "Kept the original audio where there was no useful frequency band to restore.")
        elif match := re.fullmatch(r"WINDOW (\d+) (\d+)", line):
            number, total = map(int, match.groups())
            report(stage, min(99, number * 100 // total), f"{operation}: section {number} of {total}.")

    env = {**env, "CUDA_VISIBLE_DEVICES": "-1", "HF_HUB_OFFLINE": "1",
           "OMP_NUM_THREADS": str(max(1, min(6, (os.cpu_count() or 2) // 2)))}
    _run([str(worker_python(runtime)), "-B", str(Path(__file__).resolve()), kind,
          str(runtime / "clearvoice-source"), str(models / model), str(source), str(target)],
         cwd=target.parent, env=env, stop=stop, label=model, observe=progress, timeout=21600)


def restoration_cutoff(audio):
    """Estimate the usable source band using ClearVoice's energy threshold."""
    import numpy as np
    from scipy.signal import stft

    if not np.ptp(audio):
        return None
    frequencies, _, spectrum = stft(audio, fs=RATE)
    energy = np.cumsum(np.sum(np.abs(spectrum) ** 2, axis=1, dtype=np.float64))
    if not np.isfinite(energy[-1]) or energy[-1] <= 0:
        return None
    cutoff = float(frequencies[energy.searchsorted(.9996 * energy[-1])])
    # There is little meaningful detail to reconstruct on an already wideband source.
    return cutoff if 0 < cutoff < 18_000 else None


def restore_bandwidth(audio, estimate, cutoff):
    """Keep the source's low band and blend in only the missing upper band."""
    import numpy as np
    from scipy.signal import butter, sosfiltfilt

    length = min(len(audio), len(estimate))
    if length < len(audio) - 1920 or not np.isfinite(estimate).all():
        raise RuntimeError("Vocal restoration returned invalid audio.")
    dry = audio[:length]
    difference = np.asarray(estimate[:length], dtype=np.float64) - dry
    lowpass = butter(4, cutoff, fs=RATE, output="sos")
    restored = dry + difference - sosfiltfilt(lowpass, difference)
    fade = min(length, RATE // 10)
    restored[:fade] = dry[:fade] + (restored[:fade] - dry[:fade]) * np.linspace(0, 1, fade)
    return restored


def predict_model(kind, source, weights, torch):
    import json
    import yaml

    sys.path.insert(0, str(source))
    from clearvoice.utils.decode import decode_one_audio, get_mel

    def load(module, file, key):
        state = torch.load(weights / file, map_location="cpu", weights_only=True, mmap=True)
        state = {name.removeprefix("module."): value for name, value in state.get(key, state).items()}
        module.load_state_dict({name: state[name] for name in module.state_dict()}, strict=True)
        return module.eval()

    config = source / "clearvoice" / "config" / "inference"
    if kind == "se":
        from clearvoice.models.mossformer2_se.mossformer2_se_wrapper import MossFormer2_SE_48K
        settings = Namespace(**yaml.safe_load((config / "MossFormer2_SE_48K.yaml").read_text(encoding="utf-8")))
        model = load(MossFormer2_SE_48K(settings).model, "last_best_checkpoint.pt", "model")
        return lambda audio: decode_one_audio(model, "cpu", audio[None, :], settings)

    from clearvoice.models.mossformer2_sr.mossformer2_sr_wrapper import MossFormer2_SR_48K
    config_data = json.loads((config / "MossFormer2_SR_48K.json").read_text(encoding="utf-8"))
    settings = Namespace(**config_data)
    analysis = generator = None
    reported_preservation = False

    def restore(audio):
        nonlocal analysis, generator, reported_preservation
        cutoff = restoration_cutoff(audio)
        if cutoff is None:
            # Silence, DC-only or full-band input has no valid reconstruction boundary.
            if not reported_preservation:
                print("RESTORATION_PRESERVED_SECTION", flush=True)
                reported_preservation = True
            return audio
        if generator is None:
            model = MossFormer2_SR_48K(settings)
            analysis = load(model.model_m, "last_best_checkpoint_m.pt", "mossformer")
            generator = load(model.model_g, "last_best_checkpoint_g.pt", "generator")
            generator.remove_weight_norm()
        mel = get_mel(torch.from_numpy(audio[None, :]), settings)
        estimate = generator(analysis(mel)).reshape(-1).cpu().numpy()
        return restore_bandwidth(audio, estimate, cutoff)

    return restore


def process(kind, source, weights, input_path, target):
    import numpy as np
    import soundfile as sf
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.set_num_interop_threads(1)
    with sf.SoundFile(input_path) as recording:
        audio = recording.read(dtype="float32", always_2d=True)
        rate = recording.samplerate
        subtype = "PCM_24" if recording.subtype == "PCM_24" else "PCM_16"
    if rate != RATE or audio.shape[1] != 2 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("MossFormer2 needs a valid 48 kHz stereo vocal track.")
    window, overlap = (8 * RATE, 2 * RATE) if kind == "se" else (4 * RATE, RATE)
    border = overlap // 2
    padded = np.pad(audio, ((border, border), (0, 0)), mode="reflect")
    starts = range(0, max(1, len(padded) - overlap), window - overlap)
    fade = np.sin(np.linspace(0, np.pi / 2, overlap, dtype=np.float32)) ** 2
    result = np.zeros_like(padded)
    scale = np.zeros(len(padded), dtype=np.float32)
    predictor = predict_model(kind, source, weights, torch)
    with torch.inference_mode():
        for index, begin in enumerate(starts):
            end = min(begin + window, len(padded))
            section = padded[begin:end]
            length = len(section)
            if length < window:
                section = np.pad(section, ((0, window - length), (0, 0)), mode="reflect")
            weight = np.ones(window, dtype=np.float32)
            if index:
                weight[:overlap] = fade
            if index + 1 < len(starts):
                weight[-overlap:] = 1 - fade
            scale[begin:end] += weight[:length]
            for channel in range(2):
                samples = np.ascontiguousarray(section[:, channel])
                if float(np.max(np.abs(samples))) < 1e-6:
                    continue
                estimate = np.asarray(predictor(samples), dtype=np.float32).reshape(-1)
                if len(estimate) < window - 1920 or not np.isfinite(estimate).all():
                    raise RuntimeError("MossFormer2 returned invalid audio.")
                if len(estimate) < window:
                    estimate = np.pad(estimate, (0, window - len(estimate)), mode="edge")
                result[begin:end, channel] += estimate[:length] * weight[:length]
            print(f"WINDOW {index + 1} {len(starts)}", flush=True)
    crop = slice(border, border + len(audio))
    if np.any(scale[crop] <= 0):
        raise RuntimeError("MossFormer2 skipped part of the vocal timeline.")
    output = result[crop] / scale[crop, None]
    peak = np.max(np.abs(output))
    if not np.isfinite(peak) or peak <= 1e-6:
        raise RuntimeError("MossFormer2 returned a silent or invalid vocal.")
    sf.write(target, output * min(1., .98 / peak), RATE, format="WAV", subtype=subtype)


if __name__ == "__main__":
    process(sys.argv[1], *(Path(argument) for argument in sys.argv[2:]))
