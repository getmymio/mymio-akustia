"""Format a caption or expand a song with the local ACE-Step 1.5 v0.1.8 language model."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
import math
import os
from pathlib import Path
import random
import re
import sys


MODEL = "acestep-5Hz-lm-0.6B"
METADATA = {"bpm", "keyscale", "timesignature", "language", "duration"}
MARKERS = ("<|", "<think>", "</think>", "\x00")
# The isolated model worker cannot import the desktop adapter's language list.
LANGUAGE_NAMES = {"en": "English", "pl": "Polish", "de": "German", "fr": "French",
                  "it": "Italian", "sv": "Swedish", "es": "Spanish"}


class FormatError(Exception):
    """Only constant, non-sensitive error codes cross the worker boundary."""


def _request(path: Path):
    with path.open("rb") as stream:
        data = stream.read(131073)
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeError, ValueError):
        raise FormatError("invalid_request") from None
    if len(data) > 131072 or not isinstance(payload, dict):
        raise FormatError("invalid_request")
    caption, lyrics = payload.get("caption", ""), payload.get("lyrics", "")
    seed = payload.get("seed", 0)
    metadata = payload.get("user_metadata", {})
    mode = payload.get("rewrite_mode", "ace_format")
    sections = payload.get("sections", [])
    workflow = payload.get("workflow", "music")
    if (not isinstance(caption, str) or len(caption) > 2400
            or not isinstance(lyrics, str) or len(lyrics) > 6000
            or not (caption.strip() or lyrics.strip())
            or mode not in ("ace_format", "ace_expand", "ace_lyrics")
            or (mode == "ace_lyrics" and (workflow not in ("music", "vocals") or lyrics.strip()))
            or workflow not in ("music", "generate", "vocals", "cover", "mashup", "repaint", "vocal2bgm")
            or (mode == "ace_expand" and (workflow == "vocal2bgm" or lyrics.strip().casefold() == "[instrumental]"))
            or not isinstance(sections, list) or len(sections) > 32
            or any(not isinstance(s, str) or not re.fullmatch(r"\[[^\[\]\r\n\x00]{1,80}\]", s)
                   for s in sections)
            or type(seed) is not int or not 0 <= seed < 2**32
            or not isinstance(metadata, dict) or metadata.keys() - METADATA):
        raise FormatError("invalid_request")
    locks = {}
    for name, value in metadata.items():
        if value is None or value in ("", "auto", "unknown"):
            continue
        if name in {"bpm", "duration"}:
            if type(value) not in (int, float) or not 0 < value <= 600:
                raise FormatError("invalid_request")
        elif name == "timesignature":
            value = str(value).partition("/")[0]
            if value not in ("2", "3", "4", "6"):
                raise FormatError("invalid_request")
        elif not isinstance(value, str) or len(value) > 24:
            raise FormatError("invalid_request")
        locks[name] = value
    return caption, lyrics, locks, seed, mode, sections, workflow


def _failure(message, default):
    text = str(message).lower()
    if any(term in text for term in ("out of memory", "allocate memory", "paging file", "bad_alloc", "memoryerror")):
        return "memory"
    if "no module named" in text or "dll load failed" in text:
        return "runtime_missing"
    return default


def _caption_result(metadata, *, lyrics_only=False):
    caption = metadata.get("caption")
    text = " ".join(caption.split()) if isinstance(caption, str) else ""
    if not lyrics_only and (not text or len(text) > 1200 or any(marker in text for marker in MARKERS)):
        raise FormatError("invalid_result")
    output = {} if lyrics_only else {"caption": text}
    for field in sorted(METADATA):
        value = metadata.get(field)
        if isinstance(value, str) and len(value) <= 24 and not any(marker in value for marker in MARKERS):
            output[field] = value.strip()
        elif type(value) in (int, float) and math.isfinite(value):
            output[field] = value
    return output


def _native_locks(locks):
    # ACE decodes whole seconds from 10 to 600. Shorter edits retain their
    # actual timing in the query and the render, outside this metadata field.
    constraints = locks.copy()
    duration = constraints.pop("duration", None)
    if duration is not None and duration >= 10:
        constraints["duration"] = int(round(duration))
    return constraints or None


def _expansion_query(caption, lyrics, locks, sections, workflow):
    lines = [caption.strip(), "Describe genre, mood, instruments, vocal texture, phrasing and production."]
    duration = locks.get("duration")
    if workflow == "cover":
        lines.append("Describe the new arrangement. Fit the words to the existing song form.")
    elif workflow == "mashup":
        lines.append("Blend the requested influences in one coherent arrangement.")
    if workflow == "repaint":
        lines.append("Write only the replacement vocal fragment. No extra intro or outro.")
    elif duration is not None and duration <= 30 and not sections:
        lines.append("Write a short hook in just a few lines.")
    elif not sections:
        lines.append("Write a complete song.")
    if duration is not None:
        lines.append(f"Fit the lyrics to {duration:g} seconds.")
    if "language" in locks:
        lines.append(f"Sing in {LANGUAGE_NAMES.get(locks['language'], locks['language'])}.")
    if sections:
        lines.append("Use exactly this section order\n" + "\n".join(sections))
    elif workflow != "repaint":
        lines.append("Put bracketed section labels on separate lines.")
    lines.append("Use sparse bracketed delivery cues and singable lines of about 6 to 10 syllables. No prose.")
    if lyrics.strip():
        lines.append("Complete this draft, keeping its words, hooks, uppercase emphasis and (backing vocals).")
        if "language" not in locks:
            lines.append("Keep the draft's language.")
        lines.append(lyrics.strip())
    return "\n".join(lines).strip()


def _lyric_words(text):
    # Adding section labels alone does not complete a lyric draft.
    plain = re.sub(r"\[[^\]\r\n]*\]", "", text)
    return " ".join(re.findall(r"[^\W_]+", plain.casefold()))


def _expand(handler, caption, lyrics, locks, sections, workflow, *, lyrics_only=False):
    # Use create_sample_from_query's native inspiration path directly. The v0.1.8
    # wrapper only accepts a language lock and omits genres from its public result.
    query = _expansion_query(caption, lyrics, locks, sections, workflow)
    prompt = handler.build_formatted_prompt_for_inspiration(query=query, instrumental=False)
    raw, status = handler.generate_from_formatted_prompt(
        formatted_prompt=prompt,
        cfg={"temperature": 0.85, "generation_phase": "understand", "user_metadata": _native_locks(locks),
             "skip_caption": False, "skip_language": False, "skip_genres": False},
        use_constrained_decoding=True, stop_at_reasoning=False,
    )
    if not raw:
        raise FormatError(_failure(status, "format_failed"))
    # The pinned PyTorch path decodes with special tokens intact. Without an
    # end token generation hit the token limit, leaving a partial lyric sheet.
    if not raw.rstrip().endswith(("<|im_end|>", "<|endoftext|>")):
        raise FormatError("invalid_result")
    metadata, codes = handler.parse_lm_output(raw)
    sheet = handler._extract_lyrics_from_output(raw).removesuffix("<|endoftext|>").strip()
    sheet = re.sub(r"^#\s*lyrics?\s*(?:\n|$)", "", sheet, flags=re.IGNORECASE).strip()
    words = _lyric_words(sheet)
    if (codes or len(sheet) > 6000 or any(marker in sheet for marker in MARKERS)
            or words in ("", "instrumental", "n a", "no user input")
            or words == _lyric_words(lyrics)):
        raise FormatError("invalid_result")
    output = _caption_result(metadata, lyrics_only=lyrics_only)
    output["lyrics"] = sheet
    if lyrics_only:
        return output
    genres = metadata.get("genres")
    if isinstance(genres, str) and genres != "N/A" and not any(marker in genres for marker in MARKERS):
        tags = [tag.strip() for tag in re.split(r"[,;\n]", genres) if 0 < len(tag.strip()) <= 80]
        if tags:
            output["tags"] = tags[:16]
    return output


def _format(checkpoints: Path, request: Path) -> dict:
    caption, lyrics, locks, seed, mode, sections, workflow = _request(request)
    folder = checkpoints / MODEL
    if not (folder / "config.json").is_file() or not any(folder.glob("*.safetensors")):
        raise FormatError("model_missing")
    os.environ.update(
        ACESTEP_CHECKPOINTS_DIR=str(checkpoints), ACESTEP_PROJECT_ROOT=str(checkpoints.parent),
        ACESTEP_DISABLE_TQDM="1", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="",
    )
    import numpy as np
    import torch
    from loguru import logger

    logger.remove()
    from acestep.llm_inference import LLMHandler

    class MusicHandler(LLMHandler):
        def _forward_pass(self, model, generated_ids, model_kwargs, past_key_values, use_cache):
            # The pinned Qwen3 head projects 217,204 logits per token. Only
            # the last position is sampled, even when prefilling long lyrics.
            return super()._forward_pass(model, generated_ids, {**model_kwargs, "logits_to_keep": 1},
                                         past_key_values, use_cache)

        def generate_from_formatted_prompt(self, *args, **kwargs):
            # Only caption formatting stops at the metadata boundary.
            kwargs["stop_at_reasoning"] = mode == "ace_format"
            return super().generate_from_formatted_prompt(*args, **kwargs)

    torch.set_num_threads(min(torch.get_num_threads(), 8))
    handler = MusicHandler()
    dtype = torch.bfloat16 if getattr(torch.cpu, "_is_avx512_bf16_supported", lambda: False)() else torch.float32
    status, ready = handler.initialize(checkpoint_dir=str(checkpoints), lm_model_path=MODEL,
                                       backend="pt", device="cpu", dtype=dtype)
    if not ready:
        raise FormatError(_failure(status, "load_failed"))
    if mode == "ace_format":
        from acestep.inference import format_sample

        handler.llm.config.max_new_tokens = 512
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    with torch.inference_mode():
        if mode in ("ace_expand", "ace_lyrics"):
            return _expand(handler, caption, lyrics, locks, sections, workflow, lyrics_only=mode == "ace_lyrics")
        result = format_sample(handler, caption=caption, lyrics=lyrics, user_metadata=_native_locks(locks),
                               use_constrained_decoding=True)
    if not result.success:
        raise FormatError(_failure(result.error or result.status_message, "format_failed"))
    return _caption_result(result.to_dict())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        # Upstream diagnostics can include the complete private brief and lyrics.
        with open(os.devnull, "w", encoding="utf-8") as sink, redirect_stdout(sink), redirect_stderr(sink):
            output = _format(args.checkpoints.resolve(), args.request)
        args.output.write_text(json.dumps(output, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        return 0
    except FormatError as exc:
        code = str(exc)
    except ImportError:
        code = "runtime_missing"
    except MemoryError:
        code = "memory"
    except OSError as exc:
        code = _failure(exc, "io")
    except Exception as exc:
        code = _failure(exc, "format_failed")
    print(f"ACE018_FORMAT_ERROR {code}", file=sys.stderr, flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
