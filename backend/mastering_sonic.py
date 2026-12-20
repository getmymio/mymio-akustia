"""Optional local mix restoration using pinned inference assets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha1, sha256
from importlib.metadata import version
import inspect
import json
from math import isfinite
import os
from pathlib import Path
import platform
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from types import ModuleType


ENGINE = "sonicmaster"
LABEL = "AI mix polish"
SOURCE_REVISION = "ab32b2d456e461b6bbc188d666caf2eabefa2f31"
MODEL_REVISION = "93c7fa73c4dd446c9e656af34524b5f6a416afda"
TEXT_REVISION = "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a"
VAE_REVISION = "f21265c1e2710b3bd2386596943f0007f55f802e"
PYTHON_OVERRIDE = "AKUSTIA_SONIC_PYTHON"
ASSETS_OVERRIDE = "AKUSTIA_SONIC_ASSETS"
RATE = 44100
WINDOW = RATE * 30
OVERLAP = RATE * 10
STRIDE = WINDOW - OVERLAP
LATENT_FRAMES = 645
PROBE_REVISION = 2
DEFAULT_PROMPT = "Improve clarity and tonal balance. Keep the existing dynamics, instruments and timing."
PACKAGES = {"diffusers": "0.30.0", "transformers": "4.44.0", "accelerate": "0.34.2"}
CPU_TORCH = "2.8.0+cpu"
MANAGED_PACKAGES = {**PACKAGES, "numpy": "1.26.4", "safetensors": "0.4.5", "soundfile": "0.12.1",
                    "sentencepiece": "0.2.1", "huggingface-hub": "0.32.4"}


@dataclass(frozen=True)
class Asset:
    name: str
    size: int
    digest: str


SOURCE = (
    Asset("model.py", 26109, "b0c16cb6bf9c32f9106ca9385041ef2994e52e1cc1f571b89a84844af91aebde"),
    Asset("LICENSE", 11357, "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"),
    Asset("text_encoder/config.json", 662, "bfa5beeb5a4630a97f043f071b9b5d858c842604cff5db874680f33b56090c8c"),
    Asset("text_encoder/tokenizer.json", 2424064, "fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a"),
    Asset("text_encoder/tokenizer_config.json", 2539, "5d19985330a9123285cc583fc60616d083aa9df7435812b5d8bb3e749f435d56"),
    Asset("text_encoder/special_tokens_map.json", 2201, "5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f"),
    Asset("text_encoder/spiece.model", 791656, "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"),
)
PROVIDED = (
    Asset("model.safetensors", 3452039648, "d6af20753f79824321b62a797780ff04ff277590804793f56bd83a2f3b7a5ed4"),
    # The gated repository publishes this config's Git blob ID.
    Asset("vae/config.json", 350, "b8419aca11a4ddd9dd4ce3ea26dd59dd563cb189"),
    Asset("vae/diffusion_pytorch_model.safetensors", 624490240,
          "2131cdb52020b2473707465449d8bdb4f6cca61c93150a947baca02bc58ffd7b"),
)
MODEL_CONFIG = {"num_layers": 6, "num_single_layers": 18, "in_channels": 64,
                "attention_head_dim": 128, "joint_attention_dim": 1024, "num_attention_heads": 8,
                "audio_seq_len": LATENT_FRAMES, "max_duration": 30, "uncondition": False}


def _python_path(runtime: Path) -> Path:
    suffix = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    selected = Path(os.environ.get(PYTHON_OVERRIDE) or runtime / ENGINE / suffix).expanduser()
    if selected.name.lower() == "pythonw.exe" and selected.with_name("python.exe").is_file():
        selected = selected.with_name("python.exe")
    return selected.resolve()


def _managed_cpu() -> bool:
    return (not os.environ.get(PYTHON_OVERRIDE) and sys.platform in ("win32", "linux") and
            platform.machine().lower() in ("amd64", "x86_64"))


def _asset_path(models: Path) -> Path:
    return Path(os.environ.get(ASSETS_OVERRIDE) or models / ENGINE).expanduser().resolve()


def _source_path(runtime: Path) -> Path:
    return runtime / "sonicmaster-source" / SOURCE_REVISION


def _stamp(runtime: Path) -> Path:
    return runtime / "sonicmaster-attach.json"


def _read_stamp(runtime: Path) -> dict:
    try:
        info = json.loads(_stamp(runtime).read_text(encoding="utf-8"))
        return info if isinstance(info, dict) else {}
    except (OSError, ValueError):
        return {}


def selected_device(runtime: Path) -> str:
    return "cuda" if _read_stamp(runtime).get("device") == "cuda" else "cpu"


def _identity(path: Path, expected_size: int | None = None) -> list:
    resolved = path.resolve(strict=True)
    stat = resolved.stat()
    if not resolved.is_file() or expected_size is not None and stat.st_size != expected_size:
        raise ValueError(f"Missing or incomplete inference file: {path.name}.")
    return [str(resolved), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino]


def _ffmpeg_path(ffmpeg: str | None) -> Path | None:
    supplied = ffmpeg or shutil.which("ffmpeg")
    return Path(supplied).resolve() if supplied and Path(supplied).is_file() else None


def _bundle_identity(runtime: Path, models: Path, device: str, ffmpeg: Path) -> dict:
    assets = _asset_path(models)
    source = _source_path(runtime)
    return {"device": device, "revision": SOURCE_REVISION, "probe": PROBE_REVISION,
            "ffmpeg": _identity(ffmpeg),
            "python": _identity(_python_path(runtime)),
            "assets": [_identity(assets / asset.name, asset.size) for asset in PROVIDED],
            "source": [_identity(source / asset.name, asset.size) for asset in SOURCE]}


def catalog(runtime: Path, models: Path, device: str, ffmpeg: str | None = None) -> dict:
    decoder_folder = models / ENGINE / "vae"
    try:
        executable = _python_path(runtime)
        assets = _asset_path(models)
        decoder_folder = assets / "vae"
        runtime_ready = executable.is_file()
        gated_ready = all(_size_matches(assets / asset.name, asset.size) for asset in PROVIDED[1:])
        main_ready = _size_matches(assets / PROVIDED[0].name, PROVIDED[0].size)
    except (OSError, ValueError, RuntimeError):
        runtime_ready = gated_ready = main_ready = False
    model_ready = gated_ready and main_ready
    managed = device == "cpu" and _managed_cpu()
    try:
        converter = _ffmpeg_path(ffmpeg)
    except (OSError, ValueError, RuntimeError):
        converter = None
    try:
        ready = bool(converter and runtime_ready and model_ready and
                     _read_stamp(runtime) == _bundle_identity(runtime, models, device, converter))
    except (OSError, ValueError, RuntimeError):
        ready = False
    if ready:
        message = f"Ready on {device.upper()}."
    elif not gated_ready:
        message = ("Accept the audio decoder publisher's terms. Download config.json and "
                   f"diffusion_pytorch_model.safetensors from the setup link and place both in {decoder_folder}.")
    elif not converter:
        message = "Install or repair Akustia's FFmpeg audio runtime before testing AI mix polish."
    elif not managed and not runtime_ready:
        message = ("Attach a dedicated local Python environment in AKUSTIA_SONIC_PYTHON. "
                   "See the AI mix polish setup instructions.")
    elif not main_ready or not runtime_ready:
        message = "Install the verified mix polish files in Akustia setup."
    else:
        message = "Test the installed model and audio decoder in Akustia setup."
    size_label = ("About 4 MB to verify or refresh local inference files" if main_ready else
                  "3.45 GB for the verified model plus any missing runtime libraries")
    available = bool(converter and gated_ready and (managed or runtime_ready))
    if device == "cuda" and not os.environ.get(PYTHON_OVERRIDE):
        available = False
        if gated_ready and not ready:
            message = "Attach a dedicated CUDA-enabled Python environment in AKUSTIA_SONIC_PYTHON, or choose CPU."
    return {"id": ENGINE, "label": LABEL, "ready": ready, "message": message,
            "runtime_ready": runtime_ready, "model_ready": model_ready, "device": device,
            "devices": ["cpu", "cuda"], "can_setup": available,
            "download_gb": 0.004 if main_ready else 3.46, "download_size_label": size_label}


def _size_matches(path: Path, size: int) -> bool:
    try:
        return path.is_file() and path.stat().st_size == size
    except OSError:
        return False


def _verify(path: Path, asset: Asset, stop=None) -> None:
    try:
        _identity(path, asset.size)
        digest = sha256() if len(asset.digest) == 64 else sha1()
        if len(asset.digest) == 40:
            digest.update(f"blob {asset.size}\0".encode("ascii"))
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                if stop is not None and stop.is_set():
                    raise InterruptedError("Akustia job was cancelled.")
                digest.update(block)
        if digest.hexdigest() != asset.digest:
            raise ValueError(f"{asset.name} did not pass its checksum.")
    except InterruptedError:
        raise
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"{asset.name} could not be verified. Use the pinned inference files in the setup instructions.") from exc


def _environment(env: dict, device: str) -> dict:
    cleaned = {k: v for k, v in env.items() if not k.startswith("HF_TOKEN") and k not in
               {"HUGGINGFACE_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"}}
    cleaned.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                   TORCH_FORCE_WEIGHTS_ONLY_LOAD="1", PYTHONUTF8="1", PYTHONNOUSERSITE="1",
                   OMP_NUM_THREADS=str(max(1, min(6, (os.cpu_count() or 2) // 2))))
    if device == "cpu":
        cleaned["CUDA_VISIBLE_DEVICES"] = "-1"
    return cleaned


def _worker_command(runtime: Path, models: Path, device: str) -> list[str]:
    return [str(_python_path(runtime)), "-I", "-u", str(Path(__file__).resolve()), "--device", device,
            "--assets", str(_asset_path(models)), "--source", str(_source_path(runtime))]


def _prepare_cpu(runtime: Path, env: dict, report, stop) -> None:
    from .adapters import _run

    executable = _python_path(runtime)
    if not executable.is_file():
        base = Path(os.environ.get("AKUSTIA_PYTHON") or sys.executable).expanduser()
        if base.name.lower() == "pythonw.exe" and base.with_name("python.exe").is_file():
            base = base.with_name("python.exe")
        report("setup", None, "Creating the dedicated local CPU environment")
        compatibility = ("import sys; sys.exit(0 if sys.version_info[:2] in ((3, 11), (3, 12)) else "
                         "'AI mix polish needs a local Python 3.11 or 3.12 environment.')")
        _run([str(base), "-c", compatibility],
             cwd=runtime, env=env, stop=stop, label="Mix polish Python compatibility", timeout=30)
        _run([str(base), "-m", "venv", str(runtime / ENGINE)], cwd=runtime, env=env, stop=stop,
             label="Mix polish local environment", timeout=300)
    report("setup", None, "Installing CPU audio libraries in the dedicated environment")
    _run([str(executable), "-m", "pip", "install", "--no-input", f"torch=={CPU_TORCH}",
          "--index-url", "https://download.pytorch.org/whl/cpu"], cwd=runtime, env=env, stop=stop,
         label="Mix polish CPU audio libraries", timeout=3600)
    packages = [f"{name}=={expected}" for name, expected in MANAGED_PACKAGES.items()]
    _run([str(executable), "-m", "pip", "install", "--no-input", "--index-url", "https://pypi.org/simple", *packages],
         cwd=runtime, env=env, stop=stop, label="Mix polish inference libraries", timeout=1800)


def setup(runtime: Path, models: Path, device: str, report, stop, env: dict,
          *, ffmpeg: str | None = None) -> None:
    from .adapters import Weight, _check_cancel, _download, _run

    _check_cancel(stop)
    status = catalog(runtime, models, device, ffmpeg)
    if not status["can_setup"]:
        raise RuntimeError(status["message"])
    if status["ready"]:
        report("setup", 100, status["message"])
        return
    runtime.mkdir(parents=True, exist_ok=True)
    assets = _asset_path(models)
    for asset in PROVIDED[1:]:
        report("setup", None, f"Verifying {Path(asset.name).name}")
        _verify(assets / asset.name, asset, stop)
    main = PROVIDED[0]
    main_path = assets / main.name
    if not main_path.exists():
        _download(f"https://huggingface.co/amaai-lab/SonicMaster/resolve/{MODEL_REVISION}/{main.name}",
                  main_path, Weight(main.name, main.size, main.digest), report, stop, "the verified mix polish model")
    else:
        report("setup", None, "Verifying the supplied mix polish checkpoint")
        _verify(main_path, main, stop)
    if device == "cpu" and _managed_cpu():
        _prepare_cpu(runtime, env, report, stop)
    source = _source_path(runtime)
    for asset in SOURCE:
        text_asset = asset.name.startswith("text_encoder/")
        url = (f"https://huggingface.co/google/flan-t5-large/resolve/{TEXT_REVISION}/{Path(asset.name).name}"
               if text_asset else f"https://raw.githubusercontent.com/AMAAI-Lab/SonicMaster/{SOURCE_REVISION}/{asset.name}")
        _download(url, source / asset.name, Weight(asset.name, asset.size, asset.digest), report, stop,
                  "the pinned mix polish runtime files")
    converter = _ffmpeg_path(ffmpeg)
    if converter is None:
        raise RuntimeError("AI mix polish needs Akustia's FFmpeg audio runtime.")
    identity = _bundle_identity(runtime, models, device, converter)
    with TemporaryDirectory(prefix="sonicmaster-attach-", dir=runtime) as folder:
        work = Path(folder)
        report("setup", None, "Testing the audio decoder and model on a short local sample")
        _smoke_test(runtime, models, device, converter, work, report, stop, _environment(env, device))
        _check_cancel(stop)
        if identity != _bundle_identity(runtime, models, device, converter):
            raise RuntimeError("Mix polish files changed during verification. Run setup again.")
        temporary = work / "attach.json"
        temporary.write_text(json.dumps(identity), encoding="utf-8")
        temporary.replace(_stamp(runtime))
    report("setup", 100, f"{LABEL} is ready on {device.upper()}.")


def _settings(settings: dict) -> dict:
    if not isinstance(settings, dict):
        raise ValueError("Choose valid AI mix polish settings.")
    prompt = settings.get("prompt", DEFAULT_PROMPT)
    steps = settings.get("steps", 10)
    guidance = settings.get("guidance_scale", 1.0)
    seed = settings.get("seed", 0)
    solver = settings.get("solver", "euler")
    if (not isinstance(prompt, str) or not 0 < len(prompt.strip()) <= 400 or "\0" in prompt or
            type(steps) is not int or not 2 <= steps <= 64 or
            type(guidance) not in (int, float) or not 1 <= guidance <= 8 or not isfinite(guidance) or
            type(seed) is not int or not 0 <= seed <= 2**32 - 1 or
            not isinstance(solver, str) or solver.lower() not in ("euler", "rk4")):
        raise ValueError("Choose valid AI mix polish settings.")
    return {"prompt": prompt.strip(), "steps": steps, "guidance_scale": guidance, "seed": seed,
            "solver": "rk4" if solver.lower() == "rk4" else "Euler"}


def _wav_info(path: Path) -> tuple[int, int]:
    import soundfile as sf

    try:
        info = sf.info(str(path))
    except (OSError, RuntimeError) as exc:
        raise RuntimeError("AI mix polish needs a readable stereo WAV file.") from exc
    if info.format not in ("WAV", "WAVEX", "RF64") or info.channels != 2 or not info.frames or not info.samplerate:
        raise RuntimeError("AI mix polish needs a readable stereo WAV file.")
    return info.samplerate, info.frames


def _smoke_test(runtime: Path, models: Path, device: str, ffmpeg: Path, work: Path,
                report, stop, env: dict) -> None:
    from .adapters import _music_signal_peak, _run
    import soundfile as sf

    incoming, enhanced, options = (work / name for name in ("probe.wav", "result.wav", "options.json"))
    _run([str(ffmpeg), "-nostdin", "-v", "error", "-f", "lavfi", "-i",
          "sine=frequency=440:sample_rate=48000:duration=2", "-ar", str(RATE),
          "-ac", "2", "-c:a", "pcm_f32le", str(incoming)],
         cwd=work, env=env, stop=stop, label="Mix polish setup audio conversion", timeout=60)
    if _wav_info(incoming) != (RATE, RATE * 2):
        raise RuntimeError("The mix polish setup sample could not be prepared.")
    options.write_text(json.dumps(_settings({"steps": 2})), encoding="utf-8")

    def observe(line):
        if match := re.fullmatch(r"akustia_polish_progress ([012]) 2 1", line.strip()):
            report("setup", None, f"Running local inference, step {match[1]} of 2")
            return True
        return False

    _run([*_worker_command(runtime, models, device), "--input", str(incoming), "--output", str(enhanced),
          "--options", str(options)], cwd=work, env=env, stop=stop, label="Mix polish setup inference",
         timeout=1800, observe=observe)
    if _wav_info(enhanced) != (RATE, RATE * 2):
        raise RuntimeError("The mix polish decoder did not preserve the setup sample's timing.")
    try:
        with sf.SoundFile(enhanced) as recording:
            _music_signal_peak(recording, stop)
    except RuntimeError as exc:
        raise RuntimeError("The mix polish model returned a silent or invalid setup sample.") from exc
    _check_audio_cover(incoming, enhanced, stop)


def _check_audio_cover(source: Path, output: Path, stop) -> None:
    """Catch generated dropouts that a whole-file peak check cannot detect."""
    from .adapters import _check_cancel
    import numpy as np
    import soundfile as sf

    with sf.SoundFile(source) as original, sf.SoundFile(output) as rendered:
        block = max(1, original.samplerate // 4)
        absent = 0
        for before, after in zip(original.blocks(blocksize=block, dtype="float32", always_2d=True),
                                 rendered.blocks(blocksize=block, dtype="float32", always_2d=True)):
            _check_cancel(stop)
            old = np.sqrt(np.mean(before ** 2, dtype=np.float64))
            new = np.sqrt(np.mean(after ** 2, dtype=np.float64))
            if old >= .003 and new <= old * .01:
                absent += len(before)
                if absent >= original.samplerate:
                    seconds = (original.tell() - absent) / original.samplerate
                    raise RuntimeError(f"AI mix polish removed audible material near {seconds:.1f} seconds.")
            else:
                absent = 0


def run(runtime: Path, models: Path, source: Path, target: Path, settings: dict, report, stop,
        env: dict, ffmpeg: str | None) -> None:
    from .adapters import _check_cancel, _run, _music_signal_peak
    import soundfile as sf

    _check_cancel(stop)
    device = selected_device(runtime)
    converter = _ffmpeg_path(ffmpeg)
    status = catalog(runtime, models, device, ffmpeg)
    if not status["ready"]:
        raise RuntimeError(status["message"])
    if converter is None:
        raise RuntimeError("AI mix polish needs Akustia's FFmpeg audio runtime.")
    options = _settings(settings)
    rate, frames = _wav_info(source)
    if source.resolve() == target.resolve():
        raise ValueError("AI mix polish requires a separate output file.")
    output_dir = target.resolve().parent
    output_dir.mkdir(parents=True, exist_ok=True)
    worker_env = _environment(env, device)
    with TemporaryDirectory(prefix="mix-polish-", dir=output_dir) as folder:
        work = Path(folder)
        incoming, enhanced, outgoing = (work / name for name in ("input.wav", "polished.wav", "output.wav"))
        arguments = work / "options.json"
        arguments.write_text(json.dumps(options, ensure_ascii=False), encoding="utf-8")
        command = [str(converter), "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe"]
        _run([*command, "-i", str(source.resolve()), "-map", "0:a:0", "-ar", str(RATE),
              "-c:a", "pcm_f32le", str(incoming)], cwd=work, env=worker_env, stop=stop,
             label="Mix polish audio conversion", timeout=600)
        _, model_frames = _wav_info(incoming)
        chunks = 1 + (max(0, model_frames - WINDOW) + STRIDE - 1) // STRIDE

        def observe(line: str) -> bool:
            if match := re.fullmatch(r"akustia_polish_progress (\d+) (\d+) (\d+)", line.strip()):
                current, maximum, chunk = map(int, match.groups())
                if maximum == chunks * options["steps"] and 0 <= current <= maximum and 1 <= chunk <= chunks:
                    report("master", min(99, current * 100 // maximum), f"Polishing mix, section {chunk} of {chunks}")
                    return True
            return False

        report("master", 0, "Loading the local mix polish engine")
        _run([*_worker_command(runtime, models, device), "--input", str(incoming), "--output", str(enhanced),
              "--options", str(arguments)], cwd=work, env=worker_env, stop=stop, label=LABEL,
             timeout=max(3600, chunks * 1800), progress_timeout=1800, observe=observe)
        if _wav_info(enhanced) != (RATE, model_frames):
            raise RuntimeError("AI mix polish changed the track length or audio format.")
        filters = f"aresample={rate},apad=whole_len={frames},atrim=end_sample={frames}"
        _run([*command, "-i", str(enhanced), "-map", "0:a:0", "-af", filters,
              "-c:a", "pcm_f32le", str(outgoing)], cwd=work, env=worker_env, stop=stop,
             label="Mix polish output conversion", timeout=600)
        if _wav_info(outgoing) != (rate, frames):
            raise RuntimeError("AI mix polish did not preserve the mix timing.")
        try:
            with sf.SoundFile(outgoing) as recording:
                peak = _music_signal_peak(recording, stop)
        except RuntimeError as exc:
            raise RuntimeError("AI mix polish returned a silent or invalid WAV.") from exc
        _check_audio_cover(source, outgoing, stop)
        if peak > 0.99:
            adjusted = work / "normalized.wav"
            _run([*command, "-i", str(outgoing), "-map", "0:a:0", "-af", f"volume={0.99 / peak:.12f}",
                  "-c:a", "pcm_f32le", str(adjusted)], cwd=work, env=worker_env, stop=stop,
                 label="Mix polish peak protection", timeout=600)
            if _wav_info(adjusted) != (rate, frames):
                raise RuntimeError("AI mix polish did not preserve the mix timing.")
            outgoing = adjusted
        _check_cancel(stop)
        outgoing.replace(target.resolve())
    report("master", 100, "Mix polish complete")


def _check_environment(device: str) -> None:
    for name, expected in PACKAGES.items():
        if version(name) != expected:
            raise RuntimeError(f"Install {name}=={expected} in the dedicated mix polish environment.")
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in the attached Python environment.")
    if "assign" not in inspect.signature(torch.nn.Module.load_state_dict).parameters:
        raise RuntimeError("The dedicated mix polish environment needs PyTorch 2.4 or later.")


def _network(source: Path):
    from accelerate import init_empty_weights
    from transformers import T5Config, T5EncoderModel

    for asset in SOURCE:
        _verify(source / asset.name, asset)
    original = (source / "model.py").read_text(encoding="utf-8")
    # The pinned file imports these exclusively for training and data loading.
    training_imports = ("from datasets import load_dataset, Audio", "from utils import sample_linear_plus_uniform",
                        "from diffusers.training_utils import compute_density_for_timestep_sampling")
    for statement in training_imports:
        if original.count(statement) != 1:
            raise RuntimeError("The mix polish inference source does not match the reviewed revision.")
        original = original.replace(statement, "")
    upstream = ModuleType("_akustia_sonicmaster_model")
    exec(compile(original, "verified_mix_polish_model.py", "exec"), upstream.__dict__)
    text = source / "text_encoder"

    class EmbeddedEncoder:
        @staticmethod
        def from_pretrained(directory):
            return T5EncoderModel(T5Config.from_json_file(str(Path(directory) / "config.json")))

    upstream.T5EncoderModel = EmbeddedEncoder
    with init_empty_weights(include_buffers=False):
        return upstream.TangoFlux(config=MODEL_CONFIG, text_encoder_dir=str(text))


def _load_model(assets: Path, source: Path, device: str):
    import torch
    from safetensors.torch import load_file

    model = _network(source)
    # Memory-map the single checkpoint, including its embedded text encoder.
    state = load_file(str(assets / "model.safetensors"), device="cpu")
    alias = "text_encoder.encoder.embed_tokens.weight"
    if alias not in state:
        state[alias] = state["text_encoder.shared.weight"]
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model.text_encoder.tie_weights()
    return model.to(device=device, dtype=torch.float32).eval()


def _written_samples(decoded, source, emitted: int):
    """Conform the codec's rounded frames without stretching or shifting the music."""
    import numpy as np

    if decoded.ndim != 2 or decoded.shape[1] != 2 or not np.isfinite(decoded).all():
        raise RuntimeError("AI mix polish returned invalid audio.")
    if abs(len(decoded) - WINDOW) > 4096:
        raise RuntimeError("AI mix polish changed the track length unexpectedly.")
    if len(decoded) >= emitted:
        return decoded[:emitted]
    aligned = source[:emitted].copy()
    valid = len(decoded)
    fade = min(1024, valid)
    aligned[:valid] = decoded
    alpha = np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
    aligned[valid-fade:valid] = (decoded[-fade:] * alpha +
                                source[valid-fade:valid] * (1.0 - alpha))
    return aligned


def _inference(args) -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from diffusers import AutoencoderOobleck

    with args.options.open(encoding="utf-8") as stream:
        options = _settings(json.load(stream))
    with torch.inference_mode():
        model = _load_model(args.assets, args.source, args.device)
        vae = AutoencoderOobleck.from_pretrained(str(args.assets / "vae"), local_files_only=True,
                                                 use_safetensors=True, low_cpu_mem_usage=True).to(args.device).eval()
        with sf.SoundFile(args.input) as source, sf.SoundFile(
                args.output, "w", RATE, 2, subtype="FLOAT") as target:
            if (source.samplerate, source.channels) != (RATE, 2) or not source.frames:
                raise RuntimeError("AI mix polish needs 44.1 kHz stereo input.")
            size = source.frames
            chunks = 1 + (max(0, size - WINDOW) + STRIDE - 1) // STRIDE
            total = options["steps"] * chunks
            alpha = np.linspace(0.0, 1.0, OVERLAP, dtype=np.float32)[:, None]
            carry = condition = None
            for chunk in range(chunks):
                offset = chunk * STRIDE
                source.seek(offset)
                original = source.read(WINDOW, dtype="float32", always_2d=True)
                length = len(original)
                if not np.isfinite(original).all():
                    raise RuntimeError("The input mix contains invalid audio.")
                padded = np.pad(original, ((0, WINDOW-length), (0, 0)))
                audio = torch.from_numpy(padded.T.copy()).unsqueeze(0).to(args.device)
                latent = vae.encode(audio).latent_dist.mode().transpose(1, 2)
                if latent.shape[1] != LATENT_FRAMES:
                    raise RuntimeError("The attached audio decoder has an incompatible latent frame count.")
                current = chunk * options["steps"]

                def advance():
                    nonlocal current
                    current += 1
                    print(f"akustia_polish_progress {current} {total} {chunk+1}", flush=True)

                print(f"akustia_polish_progress {current} {total} {chunk+1}", flush=True)
                result = model.inference_flow(
                    latent, options["prompt"], audiocond_latents=condition,
                    num_inference_steps=options["steps"], guidance_scale=options["guidance_scale"],
                    duration=30, seed=options["seed"], disable_progress=True, callback_on_step_end=advance,
                    solver=options["solver"],
                )
                waveform = vae.decode(result.transpose(1, 2)).sample[0].T.cpu().numpy()
                aligned = _written_samples(waveform, original, length)
                if carry is not None:
                    boundary = min(OVERLAP, length)
                    aligned[:boundary] = carry[:boundary] * (1.0 - alpha[:boundary]) + aligned[:boundary] * alpha[:boundary]
                last = chunk == chunks - 1
                target.write(aligned if last else aligned[:STRIDE])
                if not last:
                    carry = aligned[STRIDE:].copy()
                    tail = torch.from_numpy(carry.T.copy()).unsqueeze(0).to(args.device)
                    condition = vae.encode(tail).latent_dist.mode().transpose(1, 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--options", type=Path, required=True)
    args = parser.parse_args()
    _check_environment(args.device)
    _inference(args)
