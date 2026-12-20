"""Pinned Apollo vocal restoration in a private Windows CPU worker."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from hashlib import file_digest
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
from threading import Event


ENGINE = "apollo"
RATE = 48000
MODEL_RATE = 44100
WINDOW = MODEL_RATE * 4
OVERLAP = MODEL_RATE // 2
CONTEXT = MODEL_RATE * 35 // 100
MODEL_NAME = "pytorch_model.bin"
MODEL_REVISION = "c68bd80fdd9c0d93d2f4a833cb154624f660a561"
SOURCE_REVISION = "e84bcacc59d5455f05d86a5c97dd4aeb3c14dbb6"
WEIGHT_BYTES = 66541845
SOURCE_URL = f"https://raw.githubusercontent.com/JusperLee/Apollo/{SOURCE_REVISION}/"
PYTHON_OVERRIDE = "AKUSTIA_APOLLO_PYTHON"
TORCH_VERSION = "2.8.0+cpu"
PACKAGES = {
    "numpy": "1.26.4",
    "scipy": "1.13.1",
    "soundfile": "0.12.1",
    "huggingface_hub": "0.32.4",
    "omegaconf": "2.3.0",
}

Report = Callable[[str, int | None, str], None]


@dataclass(frozen=True)
class Asset:
    path: str
    url: str
    size: int
    sha256: str


ASSETS = (
    Asset("look2hear/models/__init__.py", SOURCE_URL + "look2hear/models/__init__.py",
          1261, "c78eaabe6c0bba559596118d61fbe96289fd8f279f056533a53f9bfc568d157e"),
    Asset("look2hear/models/base_model.py", SOURCE_URL + "look2hear/models/base_model.py",
          2907, "8fc90f5af762ae1d0d26cc51ec03ef4a2f956483d63d72e0d39b040f90e7c598"),
    Asset("look2hear/models/apollo.py", SOURCE_URL + "look2hear/models/apollo.py",
          12287, "e34d96c2f0320f34f1297023652b741b7e5e1028fe12a946cbf9faf95f442e89"),
    Asset("LICENSE", SOURCE_URL + "LICENSE",
          13962, "eb8364a4474d5b6e207f3800c75b04070dde1f4ea9c210c38cd836f7a3f24203"),
    Asset(MODEL_NAME, f"https://huggingface.co/JusperLee/Apollo/resolve/{MODEL_REVISION}/{MODEL_NAME}",
          WEIGHT_BYTES, "99d9af7f1ff20e63c393035513a655392818d66b4d7fc23d658175c1f15e8d76"),
)


def supported() -> bool:
    return platform.system() == "Windows" and platform.machine().lower() in ("amd64", "x86_64")


def _console_python(path: Path) -> Path:
    sibling = path.with_name("python.exe")
    if path.name.lower() == "pythonw.exe" and sibling.is_file():
        path = sibling
    return path.resolve()


def _worker_python(runtime: Path) -> Path:
    override = os.environ.get(PYTHON_OVERRIDE)
    if override:
        return _console_python(Path(override).expanduser())
    return _console_python(runtime / "apollo-cpu" / "Scripts" / "python.exe")


def _runtime_stamp(runtime: Path) -> Path:
    return runtime / "apollo-cpu.json"


def _runtime_identity(executable: Path) -> dict:
    return {"python": str(executable), "python_mtime_ns": executable.stat().st_mtime_ns,
            "torch": TORCH_VERSION, "packages": PACKAGES}


def _runtime_ready(runtime: Path) -> bool:
    try:
        executable = _worker_python(runtime)
        current = json.loads(_runtime_stamp(runtime).read_text(encoding="utf-8"))
        return executable.is_file() and current == _runtime_identity(executable)
    except (OSError, RuntimeError, ValueError):
        return False


@lru_cache(maxsize=20)
def _asset_digest(path: Path, size: int, mtime_ns: int, ctime_ns: int) -> str:
    # File metadata is part of the cache key so catalog reads do not rehash unchanged weights.
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _assets_ready(folder: Path) -> bool:
    try:
        for asset in ASSETS:
            path = folder / asset.path
            stat = path.stat()
            if (not path.is_file() or stat.st_size != asset.size
                    or _asset_digest(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != asset.sha256):
                return False
    except OSError:
        return False
    return True


def ready(runtime: Path, models: Path) -> bool:
    return supported() and _runtime_ready(runtime) and _assets_ready(models / ENGINE)


def _worker_env(env: dict[str, str]) -> dict[str, str]:
    return {**env, "CUDA_VISIBLE_DEVICES": "-1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "TORCH_FORCE_WEIGHTS_ONLY_LOAD": "1", "PYTHONNOUSERSITE": "1",
            "OMP_NUM_THREADS": str(max(1, min(6, (os.cpu_count() or 2) // 2)))}


def _check_cancelled(stop: Event) -> None:
    if stop.is_set():
        raise InterruptedError("Akustia job was cancelled.")


def install(runtime: Path, models: Path, python: Path, run, env: dict[str, str],
            report: Report, stop: Event) -> None:
    # Keep the download and cancellation behavior shared with the other Akustia engines.
    from .adapters import CPU_ARITHMETIC_CHECK, Weight, _download

    if not supported():
        raise RuntimeError("Apollo Fast supports 64-bit Windows with a CPU runtime.")
    _check_cancelled(stop)
    runtime.mkdir(parents=True, exist_ok=True)
    executable = _worker_python(runtime)
    if os.environ.get(PYTHON_OVERRIDE) and not executable.is_file():
        raise RuntimeError("The configured Apollo Python interpreter could not be found.")
    if not os.environ.get(PYTHON_OVERRIDE) and not _runtime_ready(runtime):
        if not executable.is_file():
            base = _console_python(python)
            report("setup", None, "Creating a private CPU runtime")
            run([str(base), "-c", "import sys; assert sys.version_info[:2] == (3, 11)"], cwd=runtime,
                env=env, stop=stop, label="Apollo Python 3.11 check", timeout=30)
            run([str(base), "-m", "venv", str(executable.parent.parent)], cwd=runtime,
                env=env, stop=stop, label="Apollo CPU environment setup", timeout=300)
        report("setup", None, "Installing CPU audio libraries")
        run([str(executable), "-m", "pip", "install", f"torch=={TORCH_VERSION}",
             "--index-url", "https://download.pytorch.org/whl/cpu"], cwd=runtime, env=env,
            stop=stop, label="Apollo CPU PyTorch setup")
        packages = [f"{package}=={version}" for package, version in PACKAGES.items()]
        run([str(executable), "-m", "pip", "install", *packages], cwd=runtime, env=env,
            stop=stop, label="Apollo audio library setup")

    versions = {"torch": TORCH_VERSION, **PACKAGES}
    check = ("import sys; from importlib.metadata import version; "
             "import torch, numpy, scipy, soundfile, huggingface_hub, omegaconf; "
             f"assert sys.version_info[:2] == (3, 11) and all(version(k) == v for k, v in {versions!r}.items())")
    worker_env = _worker_env(env)
    stamp = _runtime_stamp(runtime)
    try:
        run([str(executable), "-c", check], cwd=runtime, env=worker_env, stop=stop,
            label="Apollo CPU runtime compatibility check", timeout=180)
        run([str(executable), "-c", CPU_ARITHMETIC_CHECK], cwd=runtime, env=worker_env, stop=stop,
            label="Apollo CPU audio runtime check", timeout=30)
    except RuntimeError:
        stamp.unlink(missing_ok=True)
        raise
    for asset in ASSETS:
        _download(asset.url, models / ENGINE / asset.path, Weight(Path(asset.path).name, asset.size, asset.sha256),
                  report, stop, "the verified Apollo checkpoint" if asset.path == MODEL_NAME else Path(asset.path).name)
    if not _assets_ready(models / ENGINE):
        raise RuntimeError("The downloaded Apollo source or checkpoint could not be verified.")
    _check_cancelled(stop)
    pending = stamp.with_suffix(".tmp")
    pending.write_text(json.dumps(_runtime_identity(executable)), encoding="utf-8")
    pending.replace(stamp)


def _vocal_info(path: Path):
    import soundfile as sf

    try:
        info = sf.info(path)
        if ((info.samplerate, info.channels) == (RATE, 2) and info.frames > 0
                and info.format in ("WAV", "WAVEX", "RF64") and info.subtype in ("PCM_16", "PCM_24")):
            return info
    except (OSError, RuntimeError) as error:
        raise RuntimeError("Apollo needs a readable stereo 48 kHz PCM WAV.") from error
    raise RuntimeError("Apollo needs a nonempty stereo 48 kHz, 16- or 24-bit PCM vocal.")


def restore(source: Path, target: Path, *, runtime: Path, models: Path, python: Path,
            run, env: dict[str, str], report: Report, stop: Event) -> None:
    _check_cancelled(stop)
    if not ready(runtime, models):
        raise RuntimeError("Install Apollo Fast in Akustia setup before restoring vocals.")
    source, target = source.resolve(), target.resolve()
    if source == target:
        raise RuntimeError("Choose a separate destination for the restored vocal.")
    original = _vocal_info(source)

    def observe(line: str) -> None:
        match = re.fullmatch(r"APOLLO_WINDOW (\d+) ([1-9]\d*)", line.strip())
        if match:
            count, total = map(int, match.groups())
            report("restoration", min(99, count * 100 // total), f"Restoring vocals ({count} of {total})")
        elif line.strip() == "APOLLO_HEADROOM":
            report("restoration", 99, "Preserving headroom in the restored vocal")

    target.parent.mkdir(parents=True, exist_ok=True)
    report("restoration", 0, "Loading vocal restoration.")
    with tempfile.TemporaryDirectory(prefix="apollo-", dir=target.parent) as scratch:
        pending = Path(scratch) / "restored.wav"
        run([str(_worker_python(runtime)), "-B", str(Path(__file__).resolve()), "--worker",
             str((models / ENGINE).resolve()), str(source), str(pending)], cwd=Path(scratch),
            env=_worker_env(env), stop=stop, label="Apollo vocal restoration", observe=observe)
        restored = _vocal_info(pending)
        if (restored.frames, restored.subtype) != (original.frames, original.subtype):
            raise RuntimeError("Apollo did not preserve the original vocal timing or precision.")
        _check_cancelled(stop)
        pending.replace(target)
    report("restoration", 100, "Vocal restoration is ready")


def _predict_windows(samples, predict, on_window: Callable[[int, int], None]):
    """Preserve the audition settings and blend the half-second overlaps."""
    import numpy as np

    starts = [0]
    while starts[-1] + WINDOW < len(samples):
        starts.append(starts[-1] + WINDOW - OVERLAP)
    restored = np.zeros_like(samples)
    weights = np.zeros(len(samples), dtype=np.float32)
    for index, start in enumerate(starts):
        end = min(start + WINDOW, len(samples))
        head, tail = max(0, start - CONTEXT), min(len(samples), end + CONTEXT)
        request = samples[head:tail]
        estimate = predict(request)
        if estimate.shape != request.shape or not np.isfinite(estimate).all():
            raise RuntimeError("AKUSTIA_NONFINITE_WAVE: Apollo returned invalid samples or timing.")
        blend = np.ones(end - start, dtype=np.float32)
        fade = min(OVERLAP, len(blend))
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        if index:
            blend[:fade] *= ramp
        if index + 1 < len(starts):
            blend[-fade:] *= ramp[::-1]
        restored[start:end] += estimate[start - head:end - head] * blend[:, None]
        weights[start:end] += blend
        on_window(index + 1, len(starts))
    if np.any(weights <= 0):
        raise RuntimeError("Apollo skipped part of the vocal timeline.")
    restored /= weights[:, None]
    return restored


def _load_model(assets: Path):
    from collections import defaultdict
    from typing import Any

    from omegaconf import DictConfig, ListConfig
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.nodes import AnyNode
    import torch
    from torch.torch_version import TorchVersion

    model_source = assets / "look2hear" / "models"
    spec = spec_from_file_location("_akustia_apollo_models", model_source / "__init__.py",
                                   submodule_search_locations=[str(model_source)])
    if spec is None or spec.loader is None:
        raise RuntimeError("The Apollo model source could not be loaded.")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    metadata_types = [TorchVersion, DictConfig, ListConfig, ContainerMetadata, Metadata,
                      AnyNode, Any, defaultdict, dict, list, int]
    with torch.serialization.safe_globals(metadata_types):
        state = torch.load(assets / MODEL_NAME, map_location="cpu", weights_only=True, mmap=True)
    if state.get("model_name") != "Apollo":
        raise RuntimeError("The checkpoint does not identify the Apollo model.")
    model = module.Apollo(sr=MODEL_RATE, win=20, feature_dim=256, layer=6)
    model.load_state_dict(state["state_dict"], strict=True)
    return model.eval()


def _worker(assets: Path, source: Path, target: Path) -> None:
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile as sf
    import torch

    if not _assets_ready(assets):
        raise RuntimeError("The Apollo source or checkpoint did not pass verification.")
    original = _vocal_info(source)
    frames = original.frames
    audio, _ = sf.read(source, dtype="float32", always_2d=True)
    if audio.shape != (frames, 2) or not np.isfinite(audio).all():
        raise RuntimeError("AKUSTIA_NONFINITE_WAVE: Apollo encountered invalid source samples.")
    # Apollo expects 44.1 kHz. The rational round trip preserves source sample positions.
    native = resample_poly(audio, 147, 160, axis=0)
    del audio
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.set_num_interop_threads(1)
    model = _load_model(assets)

    def predict(chunk):
        length = len(chunk)
        minimum = MODEL_RATE // 100 + 1
        if length < minimum:
            chunk = np.pad(chunk, ((0, minimum - length), (0, 0)), mode="edge")
        tensor = torch.from_numpy(chunk.T.copy()).unsqueeze(0)
        return model(tensor).squeeze(0).cpu().numpy().T[:length]

    with torch.inference_mode():
        output = _predict_windows(native, predict, lambda number, total: print(f"APOLLO_WINDOW {number} {total}", flush=True))
    del model, native
    output = resample_poly(output, 160, 147, axis=0)[:frames]
    if output.shape != (frames, 2) or not np.isfinite(output).all():
        raise RuntimeError("AKUSTIA_NONFINITE_WAVE: Apollo did not preserve the vocal timeline.")
    peak = float(np.max(np.abs(output)))
    if peak < 1 / 32768:
        raise RuntimeError("AKUSTIA_UNUSABLE_VOICE_WAVE: Apollo produced a silent stem.")
    ceiling = 32767 / 32768
    if peak > ceiling:
        output *= ceiling / peak
        print("APOLLO_HEADROOM", flush=True)
    sf.write(target, output, RATE, subtype=original.subtype)


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] != "--worker":
        sys.exit("Use Akustia to setup and run the Apollo model.")
    _worker(*(Path(argument) for argument in sys.argv[2:]))
