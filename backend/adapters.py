"""Private local runtimes for Akustia's music, separation and vocal conversion."""

from __future__ import annotations

from array import array
from collections import deque
from collections.abc import Callable
import ctypes
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import ntpath
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import wave
import zipfile


Report = Callable[[str, int | None, str], None]

ACE_RELEASE_ROOT = "https://github.com/getmymio/mymio-akustia/releases"
ACE_ARCHIVE = "akustia-ace-windows-x64.zip"
ACE_REVISION = "666ac70204440867d8c01ba4b119cc79c95b370a"
ACE_CONTEXT_SECONDS = 20
ACE_VOCAL_CONTEXT_SECONDS = 30
VOCAL_LANGUAGES = {
    "en": "English", "pl": "Polish", "de": "German", "fr": "French",
    "it": "Italian", "sv": "Swedish", "es": "Spanish",
}
SEED_COMMIT = "51383efd921027683c89e5348211d93ff12ac2a8"
SEED_SOURCE = f"https://codeload.github.com/Plachtaa/seed-vc/zip/{SEED_COMMIT}"
SEED_ARCHIVE_SIZE = 49003480
SEED_ARCHIVE_SHA = "72a27a1d20efec1489041eac2854e3e1c9c23d650ac15900821ad3ab367f0290"
SEED_REVISION = "257283f9f41585055e8f858fba4fd044e5caed6e"
SEED_CHECKPOINT = "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth"
SEED_CONFIG = "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"
DEMUCS_MODEL = "955717e8-8726e21a.th"
DEMUCS_URL = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/" + DEMUCS_MODEL
DEMUCS_SIZE = 84141911
DEMUCS_SHA = "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4"
STAGES = {"ace-step": "Music generation", "demucs": "Vocal separation", "seed-vc": "Singing voice conversion"}
PYTORCH_DISTRIBUTIONS = {"cpu": ("2.8.0", "0.23.0", "cpu"), "cuda": ("2.4.0", "0.19.0", "cu124")}


@dataclass(frozen=True)
class Weight:
    name: str
    size: int
    sha256: str


# The exact public GGUFs at ACE_REVISION. The bundled tokenizer, DiT metadata and
# VAE are paired with these weights, so setup never downloads an entire repo.
ACE_WEIGHTS = (
    Weight("Qwen3-Embedding-0.6B-Q8_0.gguf", 784144960, "972f23255e46adfe744a0eb9a0039f3c63988f65753b0968d776e8b27168c321"),
    Weight("acestep-5Hz-lm-0.6B-Q8_0.gguf", 709846656, "bdaf9e292d4470f31c19cafeaca1b74936a114667e3a85e5d33b65247e9908ec"),
    Weight("acestep-v15-turbo-Q4_K_M.gguf", 1445710272, "55b4d8514850f3d0f82536f37e99673aaf48df802b5ae5b153eea32a2e2daa5e"),
    Weight("vae-BF16.gguf", 337420928, "0599862ac5d15cd308e1d2e368373aea6c02e25ebd1737ad4a4562a0901b0ef8"),
)
SEED_WEIGHTS = (
    Weight(SEED_CHECKPOINT, 820865494, "42aef93ffe65857c840d270252fa040f7ba04514945ec460f3ac1ac2a96de684"),
    Weight(SEED_CONFIG, 2408, "ff86f343b08c2def405f075022eeb10dafba23c4eda36d151010f4ca6d7a1a0a"),
)
SEED_DEPENDENCIES = (
    ("lj1995/VoiceConversionWebUI", "e6d0c1a17da07c33557852f9dfa2bd44cc75737d", "checkpoints", (
        Weight("rmvpe.pt", 181184272, "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193"),
    )),
    ("funasr/campplus", "e4b6ede7ce16997aff4ae69fbca1f0175e2afede", "checkpoints", (
        Weight("campplus_cn_common.bin", 28036335, "3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8"),
    )),
    ("openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d", "checkpoints/hf_cache", (
        Weight("config.json", 1967, "e6a2b489da1b5aed65a8eb8d1e7466fa867ad5643a8bc138ba708bd56b2875c4"),
        Weight("model.safetensors", 966995080, "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b"),
        Weight("preprocessor_config.json", 184990, "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666"),
    )),
    ("nvidia/bigvgan_v2_44khz_128band_512x", "95a9d1dcb12906c03edd938d77b9333d6ded7dfb", "checkpoints/hf_cache", (
        Weight("config.json", 1403, "65b7f487bfaf15256056a75f6667ef5f640214c981922a111927873705ea4ddb"),
        Weight("bigvgan_generator.pt", 489041291, "d9fe7ec6bd0b44ed9d66973d5012d8181c1570b01e5c72df51973e241dccd357"),
    )),
)
SEED_PACKAGES = (
    "numpy==1.26.4", "scipy==1.13.1", "librosa==0.10.2", "huggingface-hub==0.32.4",
    "munch==4.0.0", "einops==0.8.0", "descript-audio-codec==1.0.0",
    "transformers==4.46.3", "soundfile==0.12.1", "pyyaml==6.0.2",
)

# The pinned upstream CLI hardcodes FP16 for the Whisper encoder. Its CPU
# kernels are substantially slower in FP16. Keep the upstream source intact
# and apply the precision override only in the isolated CPU subprocess.
SEED_CPU_ENTRY = """
import os
import runpy

import torch
from transformers import WhisperModel

torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
load_whisper = WhisperModel.from_pretrained


def load_cpu_whisper(*args, **kwargs):
    kwargs['torch_dtype'] = torch.float32
    return load_whisper(*args, **kwargs)


WhisperModel.from_pretrained = staticmethod(load_cpu_whisper)
torch.backends.mps.is_available = lambda: False
runpy.run_path('inference.py', run_name='__main__')
"""
SEED_AUDIO_VALIDATION = """
import sys

import numpy as np
import soundfile as sf

samples = clipped = 0
total = power = 0.
for block in sf.blocks(sys.argv[1], blocksize=65536, dtype='float32'):
    if not np.isfinite(block).all():
        sys.exit('AKUSTIA_NONFINITE_WAVE')
    samples += block.size
    clipped += np.count_nonzero(np.abs(block) >= .9999)
    total += np.sum(block, dtype='float64')
    power += np.sum(np.square(block, dtype='float64'))
if not samples or power / samples - (total / samples) ** 2 <= 1e-10 or clipped / samples >= .25:
    sys.exit('AKUSTIA_UNUSABLE_VOICE_WAVE')
"""
CPU_ARITHMETIC_CHECK = """
import os
import sys

import torch

torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
samples = torch.ones((5000, 10)).transpose(0, 1)
if torch.isfinite(samples).sum().item() != samples.numel() or samples.sum().item() != samples.numel():
    sys.exit('AKUSTIA_CPU_ARITHMETIC_FAILED')
"""
# The checksum-pinned htdemucs archive stores one Demucs class and NumPy
# metadata. Keep PyTorch's weights-only reader and authorize those exact
# types only while this private CPU subprocess loads its model.
DEMUCS_CPU_ENTRY = """
from fractions import Fraction
import os
import runpy

import numpy as np
import torch
from demucs.htdemucs import HTDemucs

torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
checkpoint_types = [Fraction, np.dtype, np.core.multiarray.scalar, type(np.dtype('float64')), HTDemucs]
with torch.serialization.safe_globals(checkpoint_types):
    runpy.run_module('demucs', run_name='__main__')
"""


def _check_cancel(stop: threading.Event) -> None:
    if stop.is_set():
        raise InterruptedError("Akustia job was cancelled.")


def _present(path: Path, size: int) -> bool:
    try:
        actual = path.stat().st_size
        return path.is_file() and (actual == size if size else actual > 0)
    except OSError:
        return False


def _asset_url(repo: str, revision: str, file: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{file}"


@lru_cache(maxsize=1)
def _cuda_available() -> bool:
    try:
        cuda = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        devices = ctypes.c_int()
        return cuda.cuInit(0) == 0 and cuda.cuDeviceGetCount(ctypes.byref(devices)) == 0 and devices.value > 0
    except (OSError, AttributeError):
        return False


def _download(url: str, path: Path, weight: Weight, report: Report, stop: threading.Event,
              description: str | None = None) -> None:
    _check_cancel(stop)
    if _present(path, weight.size):
        try:
            with path.open("rb") as cached:
                if hashlib.file_digest(cached, "sha256").hexdigest() == weight.sha256:
                    return
        except OSError:
            raise RuntimeError(f"Could not open {weight.name}. Check access to the Akustia model folder.") from None
    path.parent.mkdir(parents=True, exist_ok=True)
    if weight.size and shutil.disk_usage(path.parent).free < weight.size:
        raise RuntimeError(f"There is not enough disk space to download {weight.name}.")
    temporary = path.with_name(path.name + ".part")
    downloaded = 0
    last_percent = -1
    digest = hashlib.sha256()
    try:
        request = Request(url, headers={"User-Agent": "Mymio-Akustia/1"})
        with urlopen(request, timeout=20) as response, temporary.open("wb") as output:
            if urlparse(response.geturl()).scheme != "https":
                raise RuntimeError("The asset publisher redirected the download to an insecure connection.")
            total = weight.size or int(response.headers.get("Content-Length", "0"))
            while True:
                _check_cancel(stop)
                block = response.read(1024 * 1024)
                if not block:
                    break
                downloaded += len(block)
                if total and downloaded > total:
                    raise RuntimeError(f"{weight.name} is larger than expected.")
                digest.update(block)
                output.write(block)
                percent = min(99, downloaded * 100 // total) if total else None
                if percent is not None and percent != last_percent:
                    last_percent = percent
                    report("download", percent, f"Downloading {description or weight.name}")
        if not downloaded or weight.size and downloaded != weight.size:
            raise RuntimeError(f"{weight.name} ended before the expected file size.")
        if digest.hexdigest() != weight.sha256:
            raise RuntimeError(f"{weight.name} did not pass its checksum. Try the download again.")
        _check_cancel(stop)
        temporary.replace(path)
    except InterruptedError:
        raise
    except (HTTPError, URLError, OSError) as exc:
        raise RuntimeError(f"Could not download {weight.name}. Check the internet connection and free disk space.") from exc
    finally:
        temporary.unlink(missing_ok=True)


def _stop_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/pid", str(process.pid), "/t", "/f"], timeout=4,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=subprocess.CREATE_NO_WINDOW, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if process.poll() is None:
        process.kill()
    process.wait(timeout=5)


def _run(command: list[str], *, cwd: Path, env: dict[str, str], stop: threading.Event,
         label: str, timeout: int = 3600, observe: Callable[[str], None] | None = None) -> None:
    _check_cancel(stop)
    tail: deque[str] = deque(maxlen=30)
    updates: deque[str] = deque(maxlen=100)
    creationflags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
    try:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   encoding="utf-8", errors="replace", creationflags=creationflags,
                                   start_new_session=os.name != "nt")
    except OSError as exc:
        raise RuntimeError(f"Could not start {label}. Check its runtime in Akustia setup.") from exc

    def read_output() -> None:
        assert process.stdout is not None
        with process.stdout:
            for line in process.stdout:
                tail.append(line[-800:])
                if observe:
                    updates.append(line)

    def report_updates() -> None:
        if observe:
            while updates:
                observe(updates.popleft())

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    deadline = time.monotonic() + timeout
    try:
        while process.poll() is None:
            stop.wait(0.2)
            _check_cancel(stop)
            report_updates()
            if time.monotonic() > deadline:
                raise RuntimeError(f"{label} ran out of time. Try a shorter clip or review the engine setup.")
        reader.join(timeout=2)
        _check_cancel(stop)
        report_updates()
    finally:
        if process.poll() is None:
            _stop_process(process)
        reader.join(timeout=2)
    if process.returncode:
        diagnostic = "".join(tail).lower()
        if "akustia_nonfinite_wave" in diagnostic:
            raise RuntimeError("The voice model returned invalid audio. Try a different clean recording and render again.")
        if "akustia_unusable_voice_wave" in diagnostic:
            raise RuntimeError("The voice model returned silent or severely distorted audio. Try a different clean recording and render again.")
        if "akustia_cpu_arithmetic_failed" in diagnostic:
            raise RuntimeError("The installed CPU audio libraries produced incorrect results. Repair this model in Akustia setup.")
        if "ggml_backend=" in diagnostic or "cuda is not available" in diagnostic:
            guidance = "The selected device is unavailable. Choose CPU in Akustia setup or check the GPU runtime."
        elif any(token in diagnostic for token in ("out of memory", "bad_alloc", "cannot allocate memory")):
            guidance = "The device ran out of memory. Try a shorter clip, free memory or switch to CPU."
        elif "no space left" in diagnostic or "disk full" in diagnostic:
            guidance = "Free disk space and retry."
        elif "modulenotfounderror" in diagnostic or "dll load failed" in diagnostic:
            guidance = "Repair the runtime in Akustia setup. A dependency could not be loaded."
        else:
            guidance = "Check Akustia setup and try again."
        raise RuntimeError(f"{label} exited with code {process.returncode}. {guidance}")


def _checked_wav(path: Path) -> Path:
    try:
        with path.open("rb") as stream:
            header = stream.read(12)
        if path.stat().st_size > 44 and header[:4] in (b"RIFF", b"RF64") and header[8:] == b"WAVE":
            return path
    except OSError:
        pass
    raise RuntimeError("The engine finished without a readable WAV file. Try a shorter clip or repair the engine in setup.")


def _checked_music(path: Path, stop: threading.Event) -> Path:
    try:
        with wave.open(str(_checked_wav(path)), "rb") as recording:
            channels = recording.getnchannels()
            if channels not in (1, 2) or recording.getsampwidth() != 2:
                raise wave.Error("Expected signed 16-bit PCM")
            sums = [0] * channels
            squares = [0] * channels
            frames = 0
            while chunk := recording.readframes(32768):
                _check_cancel(stop)
                samples = array("h", chunk)
                if sys.byteorder != "little":
                    samples.byteswap()
                frames += len(samples) // channels
                for channel in range(channels):
                    values = samples[channel::channels]
                    sums[channel] += sum(values)
                    squares[channel] += sum(value * value for value in values)
            if frames == recording.getnframes() and frames:
                means = [total / frames for total in sums]
                variances = [power / frames - mean * mean for power, mean in zip(squares, means, strict=True)]
                biased = any(abs(mean) > 1024 and mean * mean > variance
                             for mean, variance in zip(means, variances, strict=True))
                if max(variances) >= 64 and not biased:
                    return path
    except (EOFError, OSError, ValueError, wave.Error) as exc:
        raise RuntimeError("ACE-Step returned an unreadable music track. Try rendering again.") from exc
    raise RuntimeError("ACE-Step returned silent or distorted music. Try a longer length or a different seed.")


class Engines:
    def __init__(self, home: Path, ffmpeg: str | None):
        self.home = home.resolve()
        self.ffmpeg = ffmpeg
        self.runtime = self.home / "runtimes"
        self.models = self.home / "models"

    def _base_env(self) -> dict[str, str]:
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONNOUSERSITE": "1", "PYTHONUNBUFFERED": "1",
               "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_CACHE_DIR": "1",
               "HF_HUB_DISABLE_TELEMETRY": "1"}
        for name in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
            env.pop(name, None)
        if self.ffmpeg and Path(self.ffmpeg).is_file():
            env["PATH"] = str(Path(self.ffmpeg).resolve().parent) + os.pathsep + env.get("PATH", "")
        return env

    def _ace_bin(self) -> Path:
        return Path(os.environ.get("AKUSTIA_ACE_BIN", self.runtime / "ace-step")).expanduser().resolve()

    def _ace_models(self) -> Path:
        return Path(os.environ.get("AKUSTIA_ACE_MODELS", self.models / "ace-step")).expanduser().resolve()

    def _ace_tools(self) -> list[Path]:
        suffix = ".exe" if os.name == "nt" else ""
        return [self._ace_bin() / f"ace-{name}{suffix}" for name in ("lm", "synth")]

    def _seed_dir(self) -> Path:
        return Path(os.environ.get("AKUSTIA_SEED_VC_DIR", self.runtime / "seed-vc")).expanduser().resolve()

    def _python(self, engine: str, device: str) -> Path:
        override = os.environ.get({"demucs": "AKUSTIA_DEMUCS_PYTHON", "seed-vc": "AKUSTIA_SEED_VC_PYTHON"}[engine])
        if override:
            return Path(override).expanduser().resolve()
        suffix = "Scripts/python.exe" if os.name == "nt" else "bin/python"
        return self.runtime / f"python-{device}" / suffix

    def _settings_path(self, engine: str) -> Path:
        return self.runtime / f"{engine}.json"

    def _settings(self, engine: str) -> dict:
        try:
            value = json.loads(self._settings_path(engine).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    def _remember(self, engine: str, device: str) -> None:
        path = self._settings_path(engine)
        temporary = path.with_suffix(".tmp")
        settings = {"device": device}
        if engine != "ace-step":
            settings["torch_version"] = PYTORCH_DISTRIBUTIONS[device][0]
        temporary.write_text(json.dumps(settings), encoding="utf-8")
        temporary.replace(path)

    def _python_ready(self, engine: str, device: str) -> bool:
        expected = PYTORCH_DISTRIBUTIONS[device][0]
        return self._python(engine, device).is_file() and self._settings(engine).get("torch_version") == expected

    def _device(self, engine: str, candidate: str | None = None) -> str:
        supported = ("cpu", "vulkan", "cuda") if engine == "ace-step" else ("cpu", "cuda")
        saved = self._settings(engine).get("device")
        device = saved if saved in supported else "cpu"
        if candidate not in (None, "", "auto"):
            device = candidate
        if device not in supported:
            raise RuntimeError(f"{STAGES[engine]} does not support the selected device. Choose CPU in Akustia setup.")
        return device

    def _demucs_cache(self) -> Path:
        return self.models / "demucs"

    def _seed_model_files(self) -> list[tuple[str, Path, Weight]]:
        root = self.models / "seed-vc"
        files = [(_asset_url("Plachta/Seed-VC", SEED_REVISION, item.name), root / item.name, item)
                 for item in SEED_WEIGHTS]
        for repo, revision, cache, weights in SEED_DEPENDENCIES:
            snapshot = self._seed_dir() / cache / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
            files.extend((_asset_url(repo, revision, item.name), snapshot / item.name, item) for item in weights)
        return files

    def _seed_references(self) -> list[tuple[Path, str]]:
        return [(self._seed_dir() / cache / ("models--" + repo.replace("/", "--")) / "refs/main", revision)
                for repo, revision, cache, _ in SEED_DEPENDENCIES]

    def _seed_models_ready(self) -> bool:
        try:
            return (all(_present(path, weight.size) for _, path, weight in self._seed_model_files()) and
                    all(path.read_text(encoding="utf-8") == revision for path, revision in self._seed_references()))
        except (OSError, UnicodeError):
            return False

    def catalog(self) -> list[dict]:
        statuses = []
        managed_ace = os.name == "nt" and platform.machine().lower() in ("amd64", "x86_64")
        external_ace = "AKUSTIA_ACE_BIN" in os.environ
        for engine, label in STAGES.items():
            device = self._device(engine)
            if engine == "ace-step":
                runtime_ready = all(tool.is_file() for tool in self._ace_tools())
                model_ready = all(_present(self._ace_models() / item.name, item.size) for item in ACE_WEIGHTS)
                devices = ["cpu", "vulkan"] if external_ace else ["cpu"]
                if external_ace and _cuda_available():
                    devices.append("cuda")
                download_gb = 3.28
                size_label = "3.3 GB for compact music weights"
                can_setup = runtime_ready or managed_ace and not external_ace
                missing_runtime = ("Install the local ACE-Step runner and compact models." if managed_ace and not external_ace
                                   else "Set AKUSTIA_ACE_BIN to a source-built ACE-Step runtime folder, then open setup again.")
            elif engine == "demucs":
                runtime_ready = self._python_ready(engine, device)
                model_ready = _present(self._demucs_cache() / "hub/checkpoints" / DEMUCS_MODEL, DEMUCS_SIZE)
                devices = ["cpu", "cuda"] if _cuda_available() else ["cpu"]
                download_gb = 0.08
                size_label = "84 MB plus the first-time PyTorch runtime"
                can_setup = True
                missing_runtime = "Install the Demucs runtime and the vocal separation model."
            else:
                runtime_ready = self._python_ready(engine, device) and (self._seed_dir() / "inference.py").is_file()
                model_ready = self._seed_models_ready()
                devices = ["cpu", "cuda"] if _cuda_available() else ["cpu"]
                download_gb = 2.49
                size_label = "2.5 GB plus the first-time PyTorch runtime"
                can_setup = True
                missing_runtime = "Install Seed-VC and its singing conversion models."
            ready = runtime_ready and model_ready and device in devices
            message = f"Ready on {device.upper()}." if ready else missing_runtime
            if runtime_ready and not model_ready:
                message = "Model files are missing. Open setup to download them."
            if device not in devices:
                message = f"The selected {device.upper()} device is unavailable. Open setup and choose CPU."
            statuses.append({"id": engine, "label": label, "ready": ready, "message": message,
                             "runtime_ready": runtime_ready, "model_ready": model_ready, "device": device,
                             "devices": devices, "can_setup": can_setup, "download_gb": download_gb,
                             "download_size_label": size_label})
        return statuses

    def _install_ace(self, device: str, report: Report, stop: threading.Event) -> None:
        tools = self._ace_tools()
        if not all(tool.is_file() for tool in tools):
            if "AKUSTIA_ACE_BIN" in os.environ:
                raise RuntimeError("The configured ACE-Step folder must contain both ace-lm and ace-synth.")
            if os.name != "nt" or platform.machine().lower() not in ("amd64", "x86_64"):
                raise RuntimeError("Build ACE-Step for this system and set AKUSTIA_ACE_BIN to its output folder.")
            if device != "cpu":
                raise RuntimeError("The managed ACE-Step runner uses CPU. Set AKUSTIA_ACE_BIN to your GPU build to use GPU.")
            self._install_ace_release(report, stop)
        if device != "cpu" and "AKUSTIA_ACE_BIN" not in os.environ:
            raise RuntimeError("This ACE-Step runner uses CPU. To use GPU, set AKUSTIA_ACE_BIN to your GPU build.")
        for tool in tools:
            _run([str(tool), "--help"], cwd=tool.parent, env=self._base_env(), stop=stop,
                 timeout=30, label="ACE-Step runtime check")
        labels = ("the music text encoder", "the lyrics writer", "the music generation model", "the music audio decoder")
        for item, description in zip(ACE_WEIGHTS, labels, strict=True):
            url = _asset_url("Serveurperso/ACE-Step-1.5-GGUF", ACE_REVISION, item.name)
            _download(url, self._ace_models() / item.name, item, report, stop, description)

    def _install_ace_release(self, report: Report, stop: threading.Event) -> None:
        report("setup", None, "Finding the official Akustia CPU runner")
        try:
            request = Request(f"{ACE_RELEASE_ROOT}/latest/download/akustia-release.json",
                              headers={"User-Agent": "Mymio-Akustia/1"})
            with urlopen(request, timeout=20) as response:
                raw = response.read(128 * 1024 + 1)
            if len(raw) > 128 * 1024:
                raise ValueError("Invalid release manifest size")
            metadata = json.loads(raw)
            asset = next(item for item in metadata["assets"] if item["name"] == ACE_ARCHIVE)
            tag = metadata["tag_name"]
            digest = asset["digest"].removeprefix("sha256:").lower()
            size = asset["size"]
            if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,100}", tag) or not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError("Invalid release tag or checksum")
            if type(size) is not int or not 0 < size <= 200 * 1024 * 1024:
                raise ValueError("Invalid archive size")
            url = f"{ACE_RELEASE_ROOT}/download/{tag}/{ACE_ARCHIVE}"
            if asset["browser_download_url"] != url:
                raise ValueError("Unexpected release source")
        except (URLError, OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration) as exc:
            raise RuntimeError("The official Akustia CPU runner could not be found. Try setup again or configure a source-built runner.") from exc
        _check_cancel(stop)
        with tempfile.TemporaryDirectory(prefix="ace-install-", dir=self.runtime) as scratch:
            directory = Path(scratch)
            archive = directory / ACE_ARCHIVE
            _download(url, archive, Weight(ACE_ARCHIVE, size, digest), report, stop, "the ACE-Step CPU runner")
            binaries = directory / "bin"
            binaries.mkdir()
            expected = {"ace-lm.exe", "ace-synth.exe"}
            found: set[str] = set()
            with zipfile.ZipFile(archive) as bundle:
                entries = bundle.infolist()
                if not 2 <= len(entries) <= 80 or sum(entry.file_size for entry in entries) > 200 * 1024 * 1024:
                    raise RuntimeError("The ACE-Step runner archive contains unexpected files.")
                for entry in entries:
                    name = entry.filename.lower()
                    allowed = name in expected or bool(re.fullmatch(r"[a-z0-9_.-]+\.(dll|txt|md)", name))
                    allowed = allowed or name in {"license", "copying"}
                    if not allowed or entry.is_dir() or name in found or ntpath.basename(name) != name:
                        raise RuntimeError("The ACE-Step runner archive contains an unexpected path or file.")
                    _check_cancel(stop)
                    with bundle.open(entry) as source, (binaries / entry.filename).open("wb") as output:
                        shutil.copyfileobj(source, output)
                    found.add(name)
            if not expected.issubset(found):
                raise RuntimeError("The official runner is missing an ACE-Step program.")
            target = self._ace_bin()
            target.mkdir(parents=True, exist_ok=True)
            for file in sorted(binaries.iterdir(), key=lambda value: value.suffix == ".exe"):
                file.replace(target / file.name)

    def _python_env(self, engine: str, device: str) -> dict[str, str]:
        env = self._base_env()
        env["TORCH_HOME"] = str(self._demucs_cache())
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        if engine == "seed-vc":
            env["HF_HUB_CACHE"] = str(self._seed_dir() / "checkpoints/hf_cache")
        env["OMP_NUM_THREADS"] = str(max(1, min(6, (os.cpu_count() or 2) // 2)))
        if device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = "-1"
        return env

    def _prepare_python(self, engine: str, device: str, report: Report, stop: threading.Event) -> Path:
        python = self._python(engine, device)
        env = self._base_env()
        override = os.environ.get({"demucs": "AKUSTIA_DEMUCS_PYTHON", "seed-vc": "AKUSTIA_SEED_VC_PYTHON"}[engine])
        if override and not python.is_file():
            raise RuntimeError(f"The configured {engine} Python interpreter could not be found.")
        if not override:
            if not python.is_file():
                base = os.environ.get("AKUSTIA_PYTHON", sys.executable)
                _run([base, "-c", "import sys; assert sys.version_info[:2] == (3, 11)"], cwd=self.home,
                     env=env, stop=stop, label="Akustia Python 3.11 check", timeout=30)
                report("setup", None, "Creating a private Python runtime for Akustia")
                _run([base, "-m", "venv", str(python.parent.parent)], cwd=self.home, env=env, stop=stop,
                     label="Private Python environment setup", timeout=300)
            torch_version, vision_version, index = PYTORCH_DISTRIBUTIONS[device]
            report("setup", None, f"Installing the {device.upper()} audio libraries. This can take several minutes.")
            _run([str(python), "-m", "pip", "install", f"torch=={torch_version}", f"torchaudio=={torch_version}",
                  f"torchvision=={vision_version}", "--index-url", f"https://download.pytorch.org/whl/{index}"],
                 cwd=self.home, env=env, stop=stop,
                 label="PyTorch setup")
            packages = ("demucs==4.0.1", "numpy==1.26.4", "soundfile==0.12.1") if engine == "demucs" else SEED_PACKAGES
            report("setup", None, f"Installing the {STAGES[engine].lower()} libraries")
            _run([str(python), "-m", "pip", "install", *packages], cwd=self.home, env=env, stop=stop,
                 label=f"{STAGES[engine]} library setup")
        imports = ("import demucs.separate, torch, soundfile" if engine == "demucs" else
                   "import torch, torchaudio, transformers, librosa, scipy, yaml, dac, munch, soundfile")
        if device == "cuda":
            imports += "; assert torch.cuda.is_available(), 'CUDA is not available'"
        runtime_env = self._python_env(engine, device)
        _run([str(python), "-c", imports], cwd=self.home, env=runtime_env, stop=stop,
             label=f"{STAGES[engine]} runtime check", timeout=180)
        if device == "cpu":
            _run([str(python), "-c", CPU_ARITHMETIC_CHECK], cwd=self.home, env=runtime_env, stop=stop,
                 label="CPU audio runtime check", timeout=30)
        return python

    def _prepare_seed_source(self, report: Report, stop: threading.Event) -> None:
        source = self._seed_dir()
        if (source / "inference.py").is_file():
            return
        if "AKUSTIA_SEED_VC_DIR" in os.environ:
            raise RuntimeError("The configured Seed-VC source folder does not contain inference.py.")
        report("setup", None, "Preparing the pinned Seed-VC source")
        with tempfile.TemporaryDirectory(prefix="seed-source-", dir=self.runtime) as scratch:
            directory = Path(scratch)
            archive = directory / "seed-vc.zip"
            _download(SEED_SOURCE, archive, Weight(archive.name, SEED_ARCHIVE_SIZE, SEED_ARCHIVE_SHA), report, stop,
                      "the Seed-VC source code")
            temporary = directory / "seed-vc"
            temporary.mkdir()
            with zipfile.ZipFile(archive) as package:
                entries = package.infolist()
                if len(entries) > 3000 or sum(entry.file_size for entry in entries) > 200 * 1024 * 1024:
                    raise RuntimeError("The Seed-VC source archive contains unexpected files.")
                for entry in entries:
                    _check_cancel(stop)
                    parts = PurePosixPath(entry.filename).parts
                    safe = parts and parts[0] == f"seed-vc-{SEED_COMMIT}"
                    safe = safe and all(part != ".." and ":" not in part and "\\" not in part for part in parts)
                    if not safe:
                        raise RuntimeError("The Seed-VC source archive contains an unexpected path.")
                    if entry.is_dir():
                        continue
                    target = temporary.joinpath(*parts[1:])
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with package.open(entry) as content, target.open("xb") as output:
                        shutil.copyfileobj(content, output)
            if not (temporary / "inference.py").is_file():
                raise RuntimeError("The Seed-VC source is incomplete. Retry setup.")
            temporary.replace(source)

    def setup(self, engine: str, device: str, report: Report, stop: threading.Event) -> None:
        engine = {"ace": "ace-step", "ace_step": "ace-step", "seed_vc": "seed-vc"}.get(engine, engine)
        if engine not in STAGES:
            raise RuntimeError("Select an Akustia engine to install.")
        device = self._device(engine, device)
        if device == "cuda" and not _cuda_available():
            raise RuntimeError("Akustia could not find an NVIDIA CUDA device. Choose CPU, or use Vulkan with a compatible ACE-Step build.")
        self.runtime.mkdir(parents=True, exist_ok=True)
        _check_cancel(stop)
        if engine == "ace-step":
            self._install_ace(device, report, stop)
        else:
            if engine == "seed-vc":
                self._prepare_seed_source(report, stop)
            self._prepare_python(engine, device, report, stop)
            if engine == "demucs":
                path = self._demucs_cache() / "hub/checkpoints" / DEMUCS_MODEL
                _download(DEMUCS_URL, path, Weight(DEMUCS_MODEL, DEMUCS_SIZE, DEMUCS_SHA), report, stop,
                          "the vocal separation model")
            else:
                labels = {SEED_CHECKPOINT: "the singing conversion model", SEED_CONFIG: "the singing model configuration",
                          "rmvpe.pt": "the pitch tracker", "campplus_cn_common.bin": "the voice reference encoder",
                          "model.safetensors": "the singing analysis model", "bigvgan_generator.pt": "the singing audio decoder"}
                for url, path, weight in self._seed_model_files():
                    _download(url, path, weight, report, stop, labels.get(weight.name, "voice model settings"))
                for main, revision in self._seed_references():
                    main.parent.mkdir(parents=True, exist_ok=True)
                    main.write_text(revision, encoding="utf-8")
        _check_cancel(stop)
        self._remember(engine, device)
        report("setup", 100, f"{STAGES[engine]} is ready on {device.upper()}.")

    def _require(self, engine: str, device: str) -> None:
        status = next(item for item in self.catalog() if item["id"] == engine)
        if not status["ready"]:
            raise RuntimeError(f"{STAGES[engine]} is not set up. {status['message']}")
        if engine == "ace-step" and device not in status["devices"]:
            raise RuntimeError("The installed ACE-Step runtime uses CPU. Choose CPU or configure an external GPU build.")
        if engine != "ace-step" and device != status["device"]:
            raise RuntimeError(f"Set up {STAGES[engine]} on {device.upper()} before using it on this device.")

    def music(self, spec: dict, target: Path, report: Report, stop: threading.Event) -> None:
        device = self._device("ace-step", spec.get("device"))
        self._require("ace-step", device)
        caption = str(spec.get("prompt") or spec.get("caption") or "").strip() or "A melodic song shaped around these lyrics"
        instrumental = spec.get("instrumental", False)
        isolated_vocal = spec.get("kind") == "vocals"
        if isolated_vocal:
            caption = "Solo lead singing from the first beat, with clear vocals and sparse accompaniment. " + caption
        lyrics = "[Instrumental]" if instrumental else str(spec.get("lyrics") or "").strip()
        language = spec.get("language") or spec.get("vocal_language") or "auto"
        vocal_language = "unknown" if instrumental else "" if language == "auto" else language
        seed = spec.get("seed")
        context = ACE_VOCAL_CONTEXT_SECONDS if isolated_vocal else ACE_CONTEXT_SECONDS
        duration = max(context, spec.get("duration", 30))
        request = {"caption": caption, "lyrics": lyrics, "duration": duration,
                   "vocal_language": vocal_language,
                   "seed": seed if type(seed) is int else -1, "lm_seed": seed if type(seed) is int else -1,
                   "output_format": "wav16", "inference_steps": 8, "lm_batch_size": 1, "synth_batch_size": 1,
                   "lm_mode": "generate", "use_cot_caption": False}
        lm, synth = self._ace_tools()
        env = self._base_env()
        env["GGML_BACKEND"] = {"cpu": "CPU", "vulkan": "Vulkan0", "cuda": "CUDA0"}[device]
        target = target.resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="ace-job-", dir=target.parent) as scratch:
            directory = Path(scratch)
            original = directory / "request.json"
            planner_request = request
            if not lyrics and vocal_language in VOCAL_LANGUAGES:
                # With no lyrics, the native planner reads the caption to write the song.
                planner_request = {**request, "caption": caption +
                                   f"\nWrite all sung lyrics in {VOCAL_LANGUAGES[vocal_language]}."}
            original.write_text(json.dumps(planner_request, ensure_ascii=False), encoding="utf-8")
            active = original
            if not instrumental:
                report("arrangement", None, "Arranging the sung performance" if lyrics else "Writing lyrics and planning the song")
                _run([str(lm), "--models", str(self._ace_models()), "--request", str(original)], cwd=lm.parent,
                     env=env, stop=stop, label="ACE-Step song planning")
                active = directory / "request0.json"
                try:
                    plan = json.loads(active.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise RuntimeError("ACE-Step could not plan the song. Add lyrics or choose instrumental and retry.") from exc
                planned_lyrics = lyrics or (plan.get("lyrics") if isinstance(plan, dict) else None)
                if not isinstance(planned_lyrics, str) or not planned_lyrics.strip():
                    raise RuntimeError("ACE-Step could not write lyrics. Add your own lyrics or choose instrumental and retry.")
                codes = plan.get("audio_codes") if isinstance(plan, dict) else None
                if not isinstance(codes, str) or not codes.strip():
                    raise RuntimeError("ACE-Step could not arrange a vocal performance. Try a different prompt or seed.")
                directions = {key: plan[key] for key in ("bpm", "keyscale", "timesignature", "vocal_language") if plan.get(key)}
                if request["vocal_language"]:
                    directions["vocal_language"] = request["vocal_language"]
                active.write_text(json.dumps({**request, **directions, "lyrics": planned_lyrics,
                                              "audio_codes": codes}, ensure_ascii=False), encoding="utf-8")
            report("synthesis", None, "Generating the stereo track")

            def observe(line: str) -> None:
                if line.startswith("[Encode-Text] Per-batch encoding done"):
                    report("synthesis", 15, "Prepared the musical directions")
                elif line.startswith("[Init-Noise] Starting"):
                    report("synthesis", None, "Synthesizing the performance")
                elif line.startswith("[DiT-Generate] Total"):
                    report("synthesis", 80, "Decoding the generated music into audio")
                elif line.startswith("[VAE-Decode") and "] Decode:" in line:
                    report("synthesis", 97, "Writing the stereo track")

            _run([str(synth), "--models", str(self._ace_models()), "--request", str(active)], cwd=synth.parent,
                 env=env, stop=stop, label="ACE-Step music generation", observe=observe)
            _check_cancel(stop)
            _checked_music(active.with_name(active.stem + "0.wav"), stop).replace(target)

    def separate(self, source: Path, directory: Path, report: Report, stop: threading.Event) -> tuple[Path, Path]:
        engine = "demucs"
        device = self._device(engine)
        self._require(engine, device)
        directory = directory.resolve()
        directory.mkdir(parents=True, exist_ok=True)
        report("separation", 0, "Separating the singing from the backing track")

        def observe(line: str) -> None:
            matched = re.match(r"\s*(\d{1,3})%\|", line)
            if matched:
                report("separation", min(99, int(matched[1])), "Separating the singing from the backing track")

        invocation = ["-c", DEMUCS_CPU_ENTRY] if device == "cpu" else ["-m", "demucs"]
        _run([str(self._python(engine, device)), *invocation, "--name", "htdemucs", "--two-stems", "vocals",
              "--device", device, "--shifts", "0", "--jobs", "0", "-o", str(directory), str(source.resolve())],
             cwd=self.home, env=self._python_env(engine, device), stop=stop, label="Demucs vocal separation", observe=observe)
        stems = directory / "htdemucs" / source.stem
        return _checked_wav(stems / "vocals.wav"), _checked_wav(stems / "no_vocals.wav")

    def convert(self, source: Path, reference: Path, target: Path, spec: dict, report: Report, stop: threading.Event) -> None:
        engine = "seed-vc"
        requested_device = spec.get("device")
        device = self._device(engine, requested_device if requested_device in ("cpu", "cuda") else None)
        self._require(engine, device)
        model = self.models / engine
        target = target.resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        report("conversion", None, "Applying the selected voice to the singing guide")
        steps = 30
        semitone = int(spec.get("semitone_shift", 0))
        semitone = max(-12, min(12, semitone))
        section = 0
        last_step = 0

        def observe(line: str) -> None:
            nonlocal section, last_step
            match = re.search(r"\|\s*(\d{1,3})/(\d{1,3})\s*\[", line)
            if not match:
                return
            current, total = int(match[1]), int(match[2])
            if current < last_step or section == 0:
                section += 1
            last_step = current
            report("conversion", None, f"Converting section {section} · {current} of {total} processing steps")

        with tempfile.TemporaryDirectory(prefix="voice-convert-", dir=target.parent) as scratch:
            directory = Path(scratch)
            invocation = ["-c", SEED_CPU_ENTRY] if device == "cpu" else ["inference.py"]
            _run([str(self._python(engine, device)), *invocation, "--source", str(source.resolve()),
                  "--target", str(reference.resolve()), "--output", str(directory), "--diffusion-steps", str(steps),
                  "--length-adjust", "1.0", "--inference-cfg-rate", "0.7", "--f0-condition", "True",
                  "--auto-f0-adjust", "False", "--semi-tone-shift", str(semitone),
                  "--fp16", "True" if device == "cuda" else "False", "--checkpoint", str(model / SEED_CHECKPOINT),
                  "--config", str(model / SEED_CONFIG)], cwd=self._seed_dir(), env=self._python_env(engine, device),
                 stop=stop, label="Seed-VC singing conversion", observe=observe)
            source_name = source.name.split(".", 1)[0]
            reference_name = reference.name.split(".", 1)[0]
            expected = directory / f"vc_{source_name}_{reference_name}_1.0_{steps}_0.7.wav"
            _check_cancel(stop)
            _checked_wav(expected)
            report("conversion", None, "Checking the converted audio before export")
            _run([str(self._python(engine, device)), "-c", SEED_AUDIO_VALIDATION, str(expected)],
                 cwd=self._seed_dir(), env=self._python_env(engine, device), stop=stop,
                 label="Converted audio check", timeout=120)
            expected.replace(target)
