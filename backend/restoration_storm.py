"""Local CPU restoration with the publisher's StoRM WSJ0-Reverb EMA checkpoint."""

from __future__ import annotations

import argparse
from functools import lru_cache
from hashlib import file_digest
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from uuid import uuid4


ENGINE = "storm"
REVISION = "257e9636a7251ca40aa200753d5c0fe918e31879"
SOURCE_NAME = f"storm-{REVISION}.zip"
SOURCE_URL = f"https://codeload.github.com/sp-uhh/storm/zip/{REVISION}"
SOURCE_SIZE = 1_031_773
SOURCE_SHA = "852aeebd67e4ebee4ae6319d9e220012e6f8414c2bf460de9c3c2ffcc13114e9"
CHECKPOINT_NAME = "storm-reverb.ckpt"
CHECKPOINT_ID = "1EMGSMANdHoxsxy4yBlru7_Rcyi57n2kF"
CHECKPOINT_SIZE = 1_084_265_446
CHECKPOINT_SHA = "2a5d66e2eec5b9b79a70f51557d4df7c3f09592ae3458bddf700e6b4d26ead31"
PACKAGE_VERSION = 1
TORCH_VERSION = "2.8.0"
NATIVE_RATE = 16_000
DELIVERY_RATE = 48_000
RESTORATION_CROSSOVER = 6000
STEPS = 12
SNR = 0.5
SEED = 2524
WINDOW = 3 * NATIVE_RATE
OVERLAP = NATIVE_RATE // 2

LIBRARIES = (
    "numpy==1.26.4", "scipy==1.13.1", "soundfile==0.12.1", "matplotlib==3.11.2",
    "pydub==0.25.1", "gdown==6.5.2", "tqdm==4.70.1", "PyYAML==6.0.2",
    "fsspec==2026.9.0", "packaging==26.4", "typing-extensions==4.16.0",
)
# These packages need Torch. Install them without dependencies to keep the
# numerical libraries from the CPU runtime and avoid downloading another Torch.
TORCH_LIBRARIES = (
    "pytorch-lightning==2.5.5", "torchmetrics==1.8.2",
    "lightning-utilities==0.15.3", "torch-ema==0.3",
)


def supported() -> bool:
    return (
        sys.version_info[:2] == (3, 11)
        and platform.system() in {"Windows", "Linux", "Darwin"}
        and platform.machine().lower() in {"amd64", "x86_64", "arm64", "aarch64"}
        and (platform.system() != "Darwin" or platform.machine().lower() in {"arm64", "aarch64"})
        and (platform.system() != "Windows" or platform.machine().lower() in {"amd64", "x86_64"})
    )


def _cancel(stop) -> None:
    if stop.is_set():
        raise InterruptedError("StoRM restoration was cancelled.")


@lru_cache(maxsize=12)
def _digest(path: Path, size: int, changed: int, modified: int) -> str:
    # File metadata invalidates the digest after replacement or modification.
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _verified(path: Path, size: int, checksum: str) -> bool:
    try:
        stat = path.stat()
        return stat.st_size == size and _digest(path, size, stat.st_ctime_ns, stat.st_mtime_ns) == checksum
    except OSError:
        return False


def _environment(runtime: Path) -> tuple[Path, Path] | None:
    directory = runtime / ENGINE
    try:
        details = json.loads((directory / "setup.json").read_text(encoding="utf-8"))
        name = details["dependencies"]
        if details["version"] != PACKAGE_VERSION or not re.fullmatch(r"deps-[0-9a-f]{32}", name):
            return None
        interpreter = Path(details["python"])
        dependencies = directory / name
        if not interpreter.is_file() or not (dependencies / "pytorch_lightning" / "__init__.py").is_file():
            return None
        return interpreter, dependencies
    except (OSError, ValueError, KeyError, TypeError):
        return None


def ready(runtime: Path, models: Path) -> bool:
    return bool(
        supported() and _environment(runtime)
        and _verified(runtime / ENGINE / SOURCE_NAME, SOURCE_SIZE, SOURCE_SHA)
        and _verified(models / ENGINE / CHECKPOINT_NAME, CHECKPOINT_SIZE, CHECKPOINT_SHA)
    )


def _console(python: Path) -> Path:
    if python.name.lower() == "pythonw.exe" and python.with_name("python.exe").is_file():
        python = python.with_name("python.exe")
    return python.absolute()


def _cpu_environment(env: dict[str, str]) -> dict[str, str]:
    return {**env, "CUDA_VISIBLE_DEVICES": "-1", "WANDB_MODE": "disabled",
            "TORCH_FORCE_WEIGHTS_ONLY_LOAD": "1", "MPLBACKEND": "Agg"}


def _download_source(source: Path, staging: Path, report, stop) -> None:
    if _verified(source, SOURCE_SIZE, SOURCE_SHA):
        return
    report("download", None, "Downloading restoration tools (1 MB)")
    pending = staging / SOURCE_NAME
    request = Request(SOURCE_URL, headers={"User-Agent": "Mymio-Akustia/1"})
    try:
        with urlopen(request, timeout=30) as response, pending.open("xb") as output:
            if not response.geturl().startswith("https://"):
                raise RuntimeError("The StoRM download must use HTTPS.")
            remaining = SOURCE_SIZE
            while chunk := response.read(min(remaining + 1, 64 * 1024)):
                _cancel(stop)
                remaining -= len(chunk)
                if remaining < 0:
                    raise RuntimeError("The StoRM source archive is larger than expected.")
                output.write(chunk)
    except OSError as exc:
        raise RuntimeError("Could not download StoRM source. Check the connection and try again.") from exc
    if not _verified(pending, SOURCE_SIZE, SOURCE_SHA):
        raise RuntimeError("The StoRM source did not pass verification. Retry setup.")
    _cancel(stop)
    pending.replace(source)


def install(runtime: Path, models: Path, python: Path, run, env: dict[str, str], report, stop) -> None:
    if not supported():
        raise RuntimeError("Speech de-reverb needs Python 3.11 and a supported CPU runtime. Skip restoration or choose another available tool.")
    _cancel(stop)
    if ready(runtime, models):
        report("setup", 100, "Vocal restoration is installed")
        return
    directory = runtime / ENGINE
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = models / ENGINE / CHECKPOINT_NAME
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    source = directory / SOURCE_NAME
    interpreter = _console(python)
    cpu_env = _cpu_environment(env)
    report("setup", None, "Checking the local CPU audio runtime")
    torch_probe = (
        "import sys, torch, torchaudio; assert sys.version_info[:2] == (3, 11); "
        f"assert torch.__version__.split('+')[0] == {TORCH_VERSION!r}; "
        f"assert torchaudio.__version__.split('+')[0] == {TORCH_VERSION!r}"
    )
    try:
        run([str(interpreter), "-I", "-B", "-c", torch_probe], cwd=directory, env=cpu_env, stop=stop,
            label="StoRM CPU audio runtime check", timeout=90)
    except RuntimeError:
        report("setup", None, "Installing a private CPU runtime. This can take several minutes.")
        venv = directory / "python"
        runner = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not runner.is_file():
            run([str(interpreter), "-I", "-B", "-m", "venv", str(venv)], cwd=directory, env=cpu_env, stop=stop,
                label="StoRM private Python setup", timeout=300)
        interpreter = runner
        packages = [f"torch=={TORCH_VERSION}", f"torchaudio=={TORCH_VERSION}"]
        if platform.system() != "Darwin":
            packages.extend(["--index-url", "https://download.pytorch.org/whl/cpu"])
        run([str(interpreter), "-I", "-B", "-m", "pip", "install", *packages], cwd=directory, env=cpu_env,
            stop=stop, label="StoRM CPU PyTorch setup", timeout=3600)
    with TemporaryDirectory(prefix="setup-", dir=directory) as scratch:
        staging = Path(scratch)
        _download_source(source, staging, report, stop)
        environment = _environment(runtime)
        if environment and environment[0] == interpreter:
            dependencies = environment[1]
        else:
            dependencies = staging / "dependencies"
            requirements = [str(interpreter), "-I", "-B", "-m", "pip", "install", "--no-cache-dir",
                            "--target", str(dependencies)]
            report("setup", None, "Installing the local audio libraries")
            run([*requirements, *LIBRARIES], cwd=directory, env=cpu_env, stop=stop,
                label="StoRM audio library setup", timeout=1800)
            run([*requirements, "--no-deps", *TORCH_LIBRARIES], cwd=directory, env=cpu_env, stop=stop,
                label="StoRM sampler library setup", timeout=1800)
        script = str(Path(__file__).resolve())
        run([str(interpreter), "-I", "-B", script, "--check", str(dependencies), str(source)],
            cwd=directory, env=cpu_env, stop=stop, label="StoRM worker check", timeout=180)
        if not _verified(checkpoint, CHECKPOINT_SIZE, CHECKPOINT_SHA):
            if shutil.disk_usage(checkpoint.parent).free < CHECKPOINT_SIZE:
                raise RuntimeError("Free at least 1.1 GB for the StoRM checkpoint and retry setup.")
            report("download", None, "Downloading restoration files (1.1 GB)")
            with TemporaryDirectory(prefix="download-", dir=checkpoint.parent) as download:
                pending = Path(download) / CHECKPOINT_NAME
                gdown = "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); runpy.run_module('gdown', run_name='__main__')"
                run([str(interpreter), "-I", "-B", "-c", gdown, str(dependencies), "--no-cookies", "--retries", "2",
                     "--timeout", "30", "-O", str(pending), CHECKPOINT_ID], cwd=directory, env=cpu_env, stop=stop,
                    label="StoRM checkpoint download", timeout=3600)
                if not _verified(pending, CHECKPOINT_SIZE, CHECKPOINT_SHA):
                    raise RuntimeError("The StoRM checkpoint did not pass verification. Retry setup.")
                _cancel(stop)
                pending.replace(checkpoint)
        _cancel(stop)
        if dependencies.parent == staging:
            installed = directory / f"deps-{uuid4().hex}"
            dependencies.replace(installed)
            dependencies = installed
        receipt = staging / "setup.json"
        receipt.write_text(json.dumps({"version": PACKAGE_VERSION, "python": str(interpreter),
                                      "dependencies": dependencies.name}), encoding="utf-8")
        receipt.replace(directory / "setup.json")
    report("setup", 100, "Vocal restoration is installed")


def _vocal_info(path: Path):
    import soundfile as sf

    try:
        info = sf.info(path)
        if ((info.samplerate, info.channels) == (DELIVERY_RATE, 2) and info.frames > 0
                and info.format in ("WAV", "WAVEX", "RF64") and info.subtype in ("PCM_16", "PCM_24")):
            return info
    except (OSError, RuntimeError):
        pass
    raise RuntimeError("StoRM needs a nonempty stereo 48 kHz, 16- or 24-bit PCM WAV.")


def restore(source: Path, target: Path, *, runtime: Path, models: Path, python: Path,
            run, env: dict[str, str], report, stop) -> Path:
    """Keep the vocal timeline and publish the result only after the worker completes."""
    _cancel(stop)
    if not ready(runtime, models) or (environment := _environment(runtime)) is None:
        raise RuntimeError("Install StoRM in Akustia setup before restoring vocals.")
    interpreter, dependencies = environment
    original = _vocal_info(source)

    def progress(line: str) -> None:
        output = line.strip()
        match = re.fullmatch(r"STORM_WINDOW (\d+) ([1-9]\d*)", output)
        if match:
            number, total = map(int, match.groups())
            report("restoration", min(99, number * 100 // total), f"Restoring vocals ({number} of {total})")
        elif output == "STORM_HEADROOM":
            report("restoration", 99, "Keeping restored vocal peaks below the clipping limit")
        elif output == "STORM_SILENCE":
            report("restoration", 99, "The vocal is silent. Kept its original timing and silence.")

    report("restoration", 0, "Loading vocal restoration.")
    directory = runtime / ENGINE
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="restoration-", dir=target.parent) as scratch:
        staged = Path(scratch) / "restored.wav"
        # The local audition needed around 77 seconds of CPU time per second of audio.
        timeout = max(3600, 300 * ((original.frames + DELIVERY_RATE - 1) // DELIVERY_RATE))
        run([str(interpreter), "-I", "-B", str(Path(__file__).resolve()), "--worker", str(dependencies),
             str(directory / SOURCE_NAME), str(models / ENGINE / CHECKPOINT_NAME), str(source.resolve()), str(staged)],
            cwd=directory, env=_cpu_environment(env), stop=stop, label="StoRM vocal restoration",
            timeout=timeout, observe=progress)
        restored = _vocal_info(staged)
        if (restored.frames, restored.subtype) != (original.frames, original.subtype):
            raise RuntimeError("StoRM did not preserve the original vocal timing or precision.")
        _cancel(stop)
        staged.replace(target)
    report("restoration", 100, "Vocal restoration is ready")
    return target


def _load_runtime(dependencies: Path, source: Path):
    from types import ModuleType
    from unittest.mock import patch

    if not _verified(source, SOURCE_SIZE, SOURCE_SHA):
        raise RuntimeError("The StoRM source failed verification. Repair it in Akustia setup.")
    sys.path[:0] = [str(dependencies), str(source / f"storm-{REVISION}")]
    import pytorch_lightning  # Load before registering unavailable training metrics.
    import torch
    import torchaudio
    import torch.utils.cpp_extension

    if torch.__version__.split("+")[0] != TORCH_VERSION or torchaudio.__version__.split("+")[0] != TORCH_VERSION:
        raise RuntimeError("The StoRM worker needs the tested PyTorch and Torchaudio versions. Repair it in setup.")

    def training_only(*_args, **_kwargs):
        raise RuntimeError("The StoRM worker only runs inference.")

    for name, attribute in (("pesq", "pesq"), ("pystoi", "stoi"), ("wandb", "log"), ("h5py", "File")):
        module = ModuleType(name)
        setattr(module, attribute, training_only)
        sys.modules[name] = module

    def cuda_build(name, *_args, **_kwargs):
        if name not in {"fused", "upfirdn2d"}:
            raise RuntimeError("The pinned StoRM CPU worker asked to compile an unexpected extension.")
        return None

    # The publisher modules contain Torch CPU implementations and import their
    # optional CUDA kernels eagerly. Keep the inference process pure CPU.
    with patch.object(torch.utils.cpp_extension, "load", cuda_build):
        from sgmse.data_module import SpecsDataModule
        from sgmse.model import StochasticRegenerationModel
    return torch, SpecsDataModule, StochasticRegenerationModel


def _open_model(checkpoint: Path, torch, data_module, architecture):
    allowed = {"sgmse.data_module.SpecsDataModule": data_module, "argparse.Namespace": argparse.Namespace}
    names = set(torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint))
    if names - allowed.keys():
        raise RuntimeError("The StoRM checkpoint references unsupported Python types.")
    with torch.serialization.safe_globals([allowed[name] for name in names]):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    options = dict(state["hyper_parameters"])
    options.update(data_module_cls=data_module, base_dir="", batch_size=1, num_workers=0, gpus=0, nolog=True)
    model = architecture(**options)
    model.load_state_dict(state["state_dict"], strict=True)
    if "ema" not in state or model.condition != "both":
        raise RuntimeError("The StoRM checkpoint is missing its tested EMA or conditioning settings.")
    model.on_load_checkpoint({"ema": state["ema"]})
    del state
    model.eval()
    return model


def _sample(model, samples, torch):
    from sgmse.util.other import pad_spec

    voltage = torch.from_numpy(samples).unsqueeze(0)
    amplitude = voltage.abs().max()
    if not float(amplitude):
        return samples.copy()
    transformed = model._forward_transform(model._stft(voltage / amplitude)).unsqueeze(0)
    transformed = pad_spec(transformed)
    denoised = model.forward_denoiser(transformed)
    sampler = model.get_pc_sampler(
        "reverse_diffusion", "ald", denoised, N=STEPS, corrector_steps=1,
        snr=SNR, intermediate=False, conditioning=[transformed, denoised],
    )
    estimate, _ = sampler()
    return (model.to_audio(estimate.squeeze(), len(samples)) * amplitude).reshape(-1).numpy()


def _windows(audio, predict, progress):
    import numpy as np

    border = OVERLAP // 2
    padded = np.pad(audio, ((border, border), (0, 0)), mode="reflect")
    starts = range(0, len(padded), WINDOW - OVERLAP)
    output = np.zeros_like(padded)
    gains = np.zeros(len(padded), dtype=np.float32)
    fade = np.sin(np.linspace(0, np.pi / 2, OVERLAP, dtype=np.float32)) ** 2
    for index, start in enumerate(starts):
        count = min(WINDOW, len(padded) - start)
        section = padded[start:start + count]
        if count < WINDOW:
            section = np.pad(section, ((0, WINDOW - count), (0, 0)), mode="reflect")
        gain = np.ones(WINDOW, dtype=np.float32)
        if index:
            gain[:OVERLAP] = fade
        if index + 1 < len(starts):
            gain[-OVERLAP:] = 1 - fade
        # Channel-sequential inference avoids batching the two large network states.
        for channel in range(2):
            result = predict(np.ascontiguousarray(section[:, channel]), SEED + index)
            if result.shape != (WINDOW,) or not np.isfinite(result).all():
                raise RuntimeError("AKUSTIA_NONFINITE_WAVE: StoRM returned invalid samples or timing.")
            output[start:start + count, channel] += result[:count] * gain[:count]
        gains[start:start + count] += gain[:count]
        progress(index + 1, len(starts))
    content = slice(border, border + len(audio))
    if (gains[content] <= 0).any():
        raise RuntimeError("StoRM left part of the input timeline unprocessed.")
    return output[content] / gains[content, None]


def preserve_high_band(original, restored):
    """Apply the speech model's correction below its usable band."""
    import numpy as np
    from scipy.signal import butter, sosfiltfilt

    if original.shape != restored.shape or not np.isfinite(original).all() or not np.isfinite(restored).all():
        raise RuntimeError("AKUSTIA_NONFINITE_WAVE: StoRM returned incompatible stereo audio.")
    crossover = butter(8, RESTORATION_CROSSOVER, fs=DELIVERY_RATE, output="sos")
    delta = restored - original
    correction = sosfiltfilt(crossover, delta, axis=0, padlen=min(27, len(delta) - 1))
    return original + correction.astype(np.float32)


def _worker(dependencies: Path, source_zip: Path, checkpoint: Path, source: Path, output: Path) -> None:
    if not _verified(checkpoint, CHECKPOINT_SIZE, CHECKPOINT_SHA):
        raise RuntimeError("The StoRM checkpoint failed verification. Repair it in Akustia setup.")
    torch, data_module, architecture = _load_runtime(dependencies, source_zip)
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile as sf

    original = _vocal_info(source)
    frames = original.frames
    audio, _ = sf.read(source, dtype="float32", always_2d=True)
    if len(audio) != frames:
        raise RuntimeError("The StoRM input WAV ended early.")
    if not audio.any():
        shutil.copyfile(source, output)
        print("STORM_SILENCE", flush=True)
        return
    samples = resample_poly(audio, 1, 3, axis=0).astype(np.float32, copy=False)
    torch.set_num_threads(min(6, max(1, int(os.environ.get("OMP_NUM_THREADS", "6")))))
    torch.set_num_interop_threads(1)
    model = _open_model(checkpoint, torch, data_module, architecture)

    def predict(channel, seed):
        # Correlate diffusion noise across channels to stabilize the stereo image.
        torch.manual_seed(seed)
        return _sample(model, channel, torch)

    with torch.inference_mode():
        restored = _windows(samples, predict, lambda index, total: print(f"STORM_WINDOW {index} {total}", flush=True))
    upsampled = resample_poly(restored, 3, 1, axis=0)[:frames]
    if len(upsampled) != frames or not np.isfinite(upsampled).all():
        raise RuntimeError("AKUSTIA_NONFINITE_WAVE: StoRM did not return a complete finite stem.")
    if not np.abs(upsampled).max():
        raise RuntimeError("AKUSTIA_UNUSABLE_VOICE_WAVE: StoRM returned a silent stem from a non-silent vocal.")
    upsampled = preserve_high_band(audio, upsampled)
    peak = float(np.abs(upsampled).max())
    ceiling = 32767 / 32768
    if peak > ceiling:
        upsampled *= ceiling / peak
        print("STORM_HEADROOM", flush=True)
    sf.write(output, upsampled, DELIVERY_RATE, subtype=original.subtype)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--worker", type=Path, nargs=5)
    action.add_argument("--check", type=Path, nargs=2)
    arguments = parser.parse_args()
    if arguments.worker:
        _worker(*arguments.worker)
    else:
        _load_runtime(*arguments.check)
