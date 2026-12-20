"""One local render through the official ACE-Step 1.5 v0.1.8 Python API.

The host supplies its pinned source tree, isolated Python and verified weights.
Keep this module importable without torch in the web application's interpreter.
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
import os
from pathlib import Path
import random
import re
import shutil
import sys
from tempfile import TemporaryFile


MODELS = ("acestep-v15-turbo", "acestep-v15-base", "acestep-v15-sft",
          "acestep-v15-xl-base", "acestep-v15-xl-sft")
TASKS = ("cover", "cover-nofsq", "complete", "repaint", "text2music")


class InvalidRequest(ValueError):
    """Safe to display in the render log."""


def _codes(value: str) -> str:
    """Accept the local planner's comma-separated IDs or official token syntax."""
    value = value.strip() if isinstance(value, str) else None
    if value == "":
        return ""
    if value and (re.fullmatch(r"(?:<\|audio_code_[0-9]{1,5}\|>\s*)+", value)
                  or re.fullmatch(r"[0-9]{1,5}(?:\s*,\s*[0-9]{1,5})*", value)):
        # Upstream clamps invalid IDs to 63999, changing the arrangement.
        ids = [int(item) for item in re.findall(r"[0-9]+", value)]
        if max(ids) <= 63999:
            return "".join(f"<|audio_code_{item}|>" for item in ids)
    raise InvalidRequest("The song planner returned invalid audio codes. Retry the arrangement.")


def _number(request, key, default, low=0.0, high=1.0, *, integer=False):
    value = request.get(key, default)
    allowed = (int,) if integer else (int, float)
    if type(value) not in allowed or not low <= value <= high:
        raise InvalidRequest(f"Choose {key.replace('_', ' ')} between {low} and {high}.")
    return value


def _switch(request, key, default=False):
    value = request.get(key, default)
    if type(value) is not bool:
        raise InvalidRequest(f"Switch {key.replace('_', ' ')} on or off.")
    return value


def cover_schedule(steps, shift, noise, strength, *, timesteps=None):
    """Return remaining steps, source-conditioned steps and the native strength.

    Both samplers start at the timestep nearest 1 - noise, then truncate
    strength * remaining_steps to a whole number of source-conditioned steps.
    The host can estimate this without torch. The worker can pass the exact
    reduced-precision schedule used by the selected device.
    """
    remaining = steps
    if noise:
        if timesteps is None:
            raw = (1.0 - index / steps for index in range(steps))
            timesteps = [shift * t / (1.0 + (shift - 1.0) * t) for t in raw]
        start = min(range(steps), key=lambda index: abs(timesteps[index] - (1.0 - noise)))
        remaining -= start
    if strength and int(remaining * strength) == 0:
        strength = 1.0 / remaining
        if remaining * strength < 1.0:
            strength = math.nextafter(strength, 1.0)
    return remaining, int(remaining * strength), strength


def _generation_controls(request, model, task, seed):
    """Resolve controls that depend on each other before loading any weights."""
    turbo = model.endswith("-turbo")
    flow = _switch(request, "flow_edit_morph")
    # The v0.1.8 service normalizer clamps Turbo to 8 before the sampler.
    steps = _number(request, "inference_steps", 8 if turbo else 50 if model.endswith("-sft") else 32,
                    1, 8 if turbo else 100, integer=True)
    solver = request.get("sampler_mode", request.get("solver", "euler"))
    method = request.get("infer_method", "ode")
    if solver not in ("euler", "heun") or method not in ("ode", "sde"):
        raise InvalidRequest("Choose Euler or Heun and a supported sampling method.")
    if request.get("solver", solver) != solver:
        raise InvalidRequest("Choose a single solver for this render.")
    if solver == "heun" and method == "sde":
        raise InvalidRequest("Choose Euler for SDE or use Heun with ODE.")
    cfg_start = _number(request, "cfg_interval_start", 0.0)
    cfg_end = _number(request, "cfg_interval_end", 1.0)
    if cfg_start >= cfg_end:
        raise InvalidRequest("The guidance interval must end after it starts.")
    guidance = _number(request, "guidance_scale", 5.0, 1, 10)
    if turbo:
        guidance = 1.0
    options = {
        "inference_steps": steps,
        "guidance_scale": guidance,
        "sampler_mode": solver,
        "infer_method": method,
        "shift": _number(request, "shift", 3.0, 1, 5),
        "dcw_enabled": _switch(request, "dcw_enabled", turbo and not flow),
        "use_adg": guidance > 1 and _switch(request, "use_adg"),
        "cfg_interval_start": cfg_start if guidance > 1 else 0.0,
        "cfg_interval_end": cfg_end if guidance > 1 else 1.0,
    }
    variance = _number(request, "retake_variance", 0.0)
    if variance:
        # Upstream draws random noise when the retake seed is absent. Derive
        # an independent, repeatable second seed for jobs with just a main seed.
        retake = request.get("retake_seed")
        if retake is None:
            retake = (seed + 1) % 2**32
        if type(retake) is not int or not 0 <= retake < 2**32 or retake == seed:
            raise InvalidRequest("Choose a different seed for the variation.")
        options.update(retake_variance=variance, retake_seed=retake)

    if task not in ("cover", "cover-nofsq"):
        if flow or request.get("cover_noise_strength"):
            raise InvalidRequest("Source blending and Flow Edit require a cover.")
        return options
    noise = _number(request, "cover_noise_strength", 0.0)
    if not flow:
        options.update(audio_cover_strength=_number(request, "audio_cover_strength", 1.0),
                       cover_noise_strength=noise)
        return options

    # v0.1.8 runs paired branches with a shared audio context. It bypasses
    # the normal cover schedule and does not implement these sampler options.
    if (method != "ode" or solver != "euler" or options["use_adg"] or options["dcw_enabled"]
            or variance or noise):
        raise InvalidRequest("Flow Edit needs Euler and ODE with ADG, DCW, variation and source blend off.")
    caption = (request.get("flow_edit_source_caption") or "").strip()
    lyrics = (request.get("flow_edit_source_lyrics") or "").strip()
    if not (caption or lyrics):
        raise InvalidRequest("Describe the original recording or enter its lyrics for Flow Edit.")
    if (caption, lyrics) == (request["caption"].strip(), (request.get("lyrics") or "").strip()):
        raise InvalidRequest("Change the new description or lyrics so Flow Edit has a change to apply.")
    start = _number(request, "flow_edit_n_min", 0.0)
    end = _number(request, "flow_edit_n_max", 1.0)
    if int(steps * end) <= int(steps * start):
        raise InvalidRequest("Widen the Flow Edit interval to include at least one generation step.")
    options.update(flow_edit_morph=True, flow_edit_source_caption=caption, flow_edit_source_lyrics=lyrics,
                   flow_edit_n_min=start, flow_edit_n_max=end,
                   flow_edit_n_avg=_number(request, "flow_edit_n_avg", 1, 1, 8, integer=True),
                   audio_cover_strength=1.0, cover_noise_strength=0.0)
    return options


def _parameters(request, model, handler, source, reference):
    task = request.get("task_type", "text2music")
    if task not in TASKS or model not in MODELS:
        raise InvalidRequest("Unsupported task or music model.")
    if (task == "text2music") != (source is None):
        raise InvalidRequest("Check the source audio for this type of render.")
    seed = request.get("seed")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise InvalidRequest("A fixed render seed is required.")
    duration = request.get("duration")
    if type(duration) not in (float, int) or not 0 < duration <= 600:
        raise InvalidRequest("Check the length of the prepared audio.")
    codes = _codes(request.get("audio_codes") or "")
    if task != "text2music" and codes:
        # The upstream handler discards src_audio if audio_codes are present.
        raise InvalidRequest("Remove the saved arrangement codes before editing audio.")
    tracks = None
    if task == "complete":
        if not model.endswith("-base"):
            raise InvalidRequest("Choose a setup that supports complete arrangements.")
        tracks = [item.strip().lower() for item in request.get("track", "").split("|") if item.strip()]
        if not tracks:
            raise InvalidRequest("Choose instruments to add to the vocal.")

    lyrics = request.get("lyrics") or ""
    values = {
        "task_type": task,
        "instruction": handler.generate_instruction(task, complete_track_classes=tracks),
        "src_audio": str(source) if source else None,
        "reference_audio": str(reference) if reference else None,
        "audio_codes": codes,
        "caption": request["caption"],
        "lyrics": lyrics,
        "instrumental": lyrics.strip().lower() == "[instrumental]",
        "vocal_language": request.get("vocal_language") or "unknown",
        "duration": duration,
        "bpm": request.get("bpm"),
        "keyscale": request.get("keyscale") or "",
        "timesignature": str(request.get("timesignature") or ""),
        "seed": seed,
        **_generation_controls(request, model, task, seed),
        # The host has already resolved the caption, lyrics, language and timing.
        "thinking": False,
        "use_cot_caption": False,
        "use_cot_language": False,
        "use_cot_metas": False,
    }
    if task == "repaint":
        start, end = request.get("repainting_start"), request.get("repainting_end")
        if type(start) not in (int, float) or type(end) not in (int, float) or not 0 <= start < end <= duration:
            raise InvalidRequest("The edit must be inside the prepared audio.")
        # v0.1.8 _resolve_repaint_config computes injection = 1 - strength.
        strength = _number(request, "repaint_strength", None)
        values.update(chunk_mask_mode="explicit", repainting_start=start, repainting_end=end,
                      repaint_mode="balanced", repaint_strength=strength)
    return values


def _check_prompt_lengths(handler, params, caption_without_extras=None):
    """Check the formatted strings before v0.1.8 silently truncates them."""
    metadata = handler._build_metadata_dict(params.bpm, params.keyscale, params.timesignature, params.duration)

    def token_count(text):
        return len(handler.text_tokenizer(text, truncation=False).input_ids)

    def check(label, count, maximum):
        if count > maximum:
            raise InvalidRequest(
                f"Shorten the {label}. The formatted input uses {count} tokens and the limit is {maximum}."
            )

    # conditioning_text.py uses 256 for the full prompt (including metadata)
    # and 2048 for the language header, lyrics and end token together.
    instructions = [handler.generate_instruction("cover") if params.audio_codes else params.instruction]
    if params.audio_cover_strength < 1.0:
        # A partial cover switches to a second, text-only prompt.
        instructions.append(handler.generate_instruction("text2music"))

    def caption_tokens(caption, lyrics, lyric_label):
        prompts = [handler.build_dit_inputs(
            params.task_type, instruction, caption, lyrics, metadata, params.vocal_language)
            for instruction in instructions]
        check(lyric_label, token_count(prompts[0][1]), 2048)
        return max(token_count(prompt) for prompt, _ in prompts)

    caption = handler.extract_caption_from_sft_format(params.caption)
    caption_count = caption_tokens(caption, params.lyrics, "lyrics")
    if (caption_count > 256 and isinstance(caption_without_extras, str) and caption_without_extras
            and caption.startswith(caption_without_extras)):
        # Only discard the adapter's optional generated backing hints.
        params.caption = caption_without_extras
        caption_count = caption_tokens(params.caption, params.lyrics, "lyrics")
    check("description", caption_count, 256)
    if params.flow_edit_morph:
        original = caption_tokens(params.flow_edit_source_caption, params.flow_edit_source_lyrics, "original lyrics")
        check("original description", original, 256)


def _scratch_directory(args):
    """Experimental CPU scratch storage. 1 enables it, auto checks Windows commit."""
    mode = os.environ.get("AKUSTIA_ACE_FILE_BACKED", "0").lower()
    if mode not in ("auto", "0", "1"):
        raise InvalidRequest("Use auto, 0 or 1 for AKUSTIA_ACE_FILE_BACKED.")
    if args.device != "cpu" or mode == "0" or (mode == "auto" and os.name != "nt"):
        return None
    if mode == "auto":
        import ctypes

        # MEMORYSTATUSEX is two DWORDs and seven DWORDLONGs. The first
        # DWORDLONG slot below holds the length and memory-load DWORDs.
        memory = (ctypes.c_uint64 * 8)(64)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            return None
        available_commit = memory[4]  # ullAvailPageFile
        weights = sum(path.stat().st_size for name in (args.model, "Qwen3-Embedding-0.6B")
                      for path in (args.checkpoints / name).glob("*.safetensors"))
        if available_commit > weights * 2 + 3 * 1024**3:
            return None
    return args.output.resolve().parent


def _scratch_state(folder, scratch, torch, dtype):
    """Read only validated tensors. Never map the installed weights writable.

    Windows charges private copy-on-write mappings against the page file even
    for unchanged weights. Stream one tensor at a time to disposable, writable
    file storage. Each torch storage retains its mapping. TemporaryFile is
    unlinked on Unix or marked for deletion on final handle close on Windows,
    including cancellation by process termination.
    """
    from safetensors import safe_open

    state = {}
    for path in sorted(folder.glob("*.safetensors")):
        with safe_open(str(path), framework="pt", backend="pread") as reader:
            shapes = {name: reader.get_slice(name).get_shape() for name in reader.keys()}
            total = sum(map(math.prod, shapes.values())) * dtype.itemsize
            if total <= 0 or state.keys() & shapes.keys():
                raise InvalidRequest("Invalid model shard. Repair music setup.")
            if shutil.disk_usage(scratch).free < total + 512 * 1024**2:
                raise InvalidRequest("Not enough space on the disk for temporary audio processing.")
            with TemporaryFile(dir=scratch) as file:
                file.truncate(total)
                mapping = mmap.mmap(file.fileno(), total, access=mmap.ACCESS_WRITE)
                offset = 0
                for name, shape in shapes.items():
                    src = reader.get_tensor(name)
                    if not src.is_floating_point() or not src.numel():
                        raise InvalidRequest("Unexpected tensor format in the music weights.")
                    dest = torch.frombuffer(mapping, dtype=dtype, count=src.numel(), offset=offset)
                    state[name] = dest.view(shape).copy_(src)
                    offset += src.numel() * dtype.itemsize
                    del src
    return state


def _scratch_model(folder, scratch, torch, dtype, *, dit):
    from transformers import AutoConfig, Qwen3Model
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    # DiT classes are supplied by the pinned local ACE-Step source tree.
    config = AutoConfig.from_pretrained(str(folder), local_files_only=True, trust_remote_code=dit)
    model_class = Qwen3Model
    if dit:
        model_class = get_class_from_dynamic_module(config.auto_map["AutoModel"], str(folder), local_files_only=True)
    state = _scratch_state(folder, scratch, torch, dtype)
    return model_class.from_pretrained(None, config=config, state_dict=state, dtype=dtype,
                                       local_files_only=True, attn_implementation="sdpa").eval()


def _local_handler(base, torch, scratch=None):
    class LocalHandler(base):
        def _ensure_models_present(self, *, checkpoint_path, config_path, **_):
            # The upstream downloader checks *all* default models, including a
            # 1.7B planner and Turbo even for a Base-only installation.
            for folder in (config_path, "vae", "Qwen3-Embedding-0.6B"):
                if not any((checkpoint_path / folder).glob("*.safetensors")):
                    return "Music setup is incomplete.", False
            return None

        def _load_main_model_from_checkpoint(self, **kwargs):
            # Keep the native BF16 weights on supported CPUs. The VAE uses
            # float32 separately through the handler's _get_vae_dtype.
            if self.device == "cpu" and getattr(torch.cpu, "_is_avx512_bf16_supported", lambda: False)():
                self.dtype = torch.bfloat16
            if scratch is not None:
                path = Path(kwargs["model_checkpoint_path"])
                self.model = _scratch_model(path, scratch, torch, self.dtype, dit=True)
                self.config = self.model.config
                self._sync_alignment_config()
                silence = torch.load(path / "silence_latent.pt", weights_only=True, map_location="cpu")
                self.silence_latent = silence.transpose(1, 2).to(self.dtype)
                return "sdpa"
            return super()._load_main_model_from_checkpoint(**kwargs)

        def _load_text_encoder_and_tokenizer(self, *, checkpoint_dir, device):
            if scratch is None and (device != "cpu" or self.dtype != torch.bfloat16):
                return super()._load_text_encoder_and_tokenizer(checkpoint_dir=checkpoint_dir, device=device)
            # Avoid an extra float32 copy of the embedding model during load.
            from transformers import AutoModel, AutoTokenizer

            path = str(Path(checkpoint_dir) / "Qwen3-Embedding-0.6B")
            self.text_tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            if scratch is not None:
                self.text_encoder = _scratch_model(Path(path), scratch, torch, self.dtype, dit=False)
            else:
                self.text_encoder = AutoModel.from_pretrained(path, dtype=self.dtype, local_files_only=True).eval()
            return path

        def tiled_encode(self, audio, **kwargs):
            if self.device == "cpu":
                kwargs.update(chunk_size=8 * 48000, overlap=48000)
            return super().tiled_encode(audio, **kwargs)

        def tiled_decode(self, latents, **kwargs):
            if self.device == "cpu":
                kwargs.update(chunk_size=200, overlap=25)
            return super().tiled_decode(latents, **kwargs)

    return LocalHandler()


def _render(args):
    os.environ.update(ACESTEP_CHECKPOINTS_DIR=str(args.checkpoints.resolve()),
                      ACESTEP_PROJECT_ROOT=str(args.checkpoints.resolve().parent),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import numpy as np
    import soundfile as sf
    import torch
    from loguru import logger

    # Upstream info logs include the user's lyrics, captions and file paths.
    logger.remove()
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music

    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    elif args.device == "cuda" and not torch.cuda.is_available():
        raise InvalidRequest("CUDA is not available. Choose CPU and retry.")

    def progress(value, **_):
        print(f"ACE018_PROGRESS {min(99, max(0, round(float(value) * 100)))}", flush=True)

    progress(.02)
    handler = _local_handler(AceStepHandler, torch, _scratch_directory(args))
    request = json.loads(args.request.read_text(encoding="utf-8"))
    params = GenerationParams(**_parameters(request, args.model, handler, args.src_audio, args.ref_audio))
    config = GenerationConfig(batch_size=1, seeds=[params.seed], use_random_seed=False, audio_format="wav32")
    message, ready = handler.initialize_service(
        project_root=str(args.checkpoints.resolve().parent), config_path=args.model,
        device=args.device, compile_model=False, use_flash_attention=False, use_mlx_dit=False,
        vae_checkpoint="official",
    )
    if not ready:
        raise RuntimeError(message)
    if params.task_type in ("cover", "cover-nofsq") and not params.flow_edit_morph:
        timesteps = None
        if params.cover_noise_strength and not handler.is_turbo_model():
            # Non-turbo models calculate the nearest timestep in the active
            # tensor dtype. Near a midpoint this can differ from the host.
            from acestep.models.common.flow_edit_helpers import build_timestep_schedule

            timesteps = build_timestep_schedule(
                params.inference_steps, params.shift, None, handler.device, handler.dtype)[:-1].tolist()
        # Recompute from the user's fraction, before the host rounded to its
        # estimated schedule. Send the device-specific counts back for the receipt.
        strength = _number(request, "requested_source_strength", params.audio_cover_strength)
        remaining, conditioned, params.audio_cover_strength = cover_schedule(
            params.inference_steps, params.shift, params.cover_noise_strength, strength, timesteps=timesteps)
        print(f"ACE018_SCHEDULE {remaining} {conditioned}", flush=True)
    _check_prompt_lengths(handler, params, request.get("caption_without_extras"))
    # Source VAE encoding and randomized style excerpts use separate RNGs.
    random.seed(params.seed)
    np.random.seed(params.seed)
    torch.manual_seed(params.seed)
    progress(.48)
    # A timer-based estimate can reach its ceiling long before a CPU render
    # finishes. Keep the watchdog informed only when the decoder advances.
    decoder = getattr(handler.model, "decoder", None)
    hook = None
    if decoder is not None:
        def completed_pass(module, inputs, output):
            print("ACE018_DENOISE", flush=True)
        hook = decoder.register_forward_hook(completed_pass)
    try:
        with torch.inference_mode():
            result = generate_music(handler, None, params, config, progress=progress)
    finally:
        if hook is not None:
            hook.remove()
    sf.write(args.output, _stereo_samples(result), 48000, format="WAV", subtype="FLOAT")
    print("ACE018_PROGRESS 100", flush=True)


def _stereo_samples(result):
    """Validate the single channels-first result and return frames for soundfile."""
    import numpy as np

    if not result.success:
        raise RuntimeError(result.error or result.status_message)
    invalid = "The renderer returned invalid audio. Try a different seed."
    if not result.audios or len(result.audios) != 1:
        raise InvalidRequest(invalid)
    audio = result.audios[0]
    if audio.get("sample_rate") != 48000 or audio.get("tensor") is None:
        raise InvalidRequest(invalid)
    samples = audio["tensor"].detach().cpu().float().numpy()
    if (samples.ndim != 2 or samples.shape[0] != 2 or not samples.size
            or not np.isfinite(samples).all() or np.max(np.abs(samples)) < 1e-6):
        raise InvalidRequest(invalid)
    return samples.T


def _error(exc):
    if isinstance(exc, InvalidRequest):
        return str(exc)
    text = str(exc).lower()
    if isinstance(exc, MemoryError) or any(term in text for term in (
            "out of memory", "allocate memory", "paging file", "not enough memory", "memoryerror", "bad_alloc",
            "insufficient free vram")):
        return "Not enough memory. Choose a shorter clip or close unused apps and retry."
    if "nan or inf latents" in text or "zero latents" in text:
        return "The renderer returned invalid audio. Try a different seed or switch to CPU."
    if "timed out" in text or isinstance(exc, TimeoutError):
        return "Music generation hit its time limit. Choose fewer steps, a shorter clip or a smaller model."
    if isinstance(exc, ImportError) or "no module named" in text or "dll load failed" in text:
        return "ImportError loading music dependencies. Repair the music runtime and retry."
    if "invalid source audio" in text or "invalid reference audio" in text:
        return "The source or reference could not be decoded. Choose a different clip."
    if "not enough space" in text or "no space left" in text:
        return "Not enough space on the disk for temporary audio processing."
    return f"Music generation failed ({type(exc).__name__}). Check music setup and retry."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--src-audio", type=Path)
    parser.add_argument("--ref-audio", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        _render(args)
    except Exception as exc:
        print(f"ACE018_ERROR {_error(exc)}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
