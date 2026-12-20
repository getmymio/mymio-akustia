"""Reference, metadata and prompt contracts for source-to-music and text-to-music jobs."""
from __future__ import annotations

import math
import re
import secrets
import unicodedata

from .adapters import VOCAL_LANGUAGES, has_sung_words


ROLE_BY_WORKFLOW = {"music": "style_reference", "generate": "style_reference", "vocals": "style_reference",
                    "mashup": "style_reference", "cover": "structure_source", "repaint": "inpaint_base",
                    "vocal2bgm": "vocal_stem"}
ROLES = frozenset(ROLE_BY_WORKFLOW.values())
MODES = frozenset({"off", "normalize_only", "creative_expand", "ace_format", "ace_expand"})
MUSICAL = frozenset({"bpm", "key_scale", "time_signature", "duration_seconds", "language", "sections"})
TUNING = frozenset({"shift", "infer_method", "use_adg", "dcw_enabled", "cfg_interval_start", "cfg_interval_end",
                    "retake_variance"})
INFERENCE = TUNING | frozenset({"seed", "steps", "guidance_scale", "strengths", "music_profile", "solver"})
MUSIC_PROFILES = frozenset({"compact", "base", "xl-base", "xl-sft"})
MUSIC_SOLVERS = frozenset({"euler", "heun", "dpm3m"})
STYLE_REFERENCE_WORKFLOWS = frozenset({"cover", "vocal2bgm"})
SECTION_NAMES = {name.casefold(): name for name in (
    "Intro", "Verse", "Pre-Chorus", "Chorus", "Bridge", "Solo", "Interlude", "Break", "Outro", "Hook", "Instrumental", "Drop", "Build", "Breakdown", "Post-Chorus",
)}
SECTION_NAMES.update(dict.fromkeys(("wstęp", "einleitung", "introducción", "inledning"), "Intro"))
SECTION_NAMES.update(dict.fromkeys(("zwrotka", "strophe", "couplet", "estrofa", "verso", "strofa", "vers"), "Verse"))
SECTION_NAMES.update(dict.fromkeys(("refren", "refrain", "coro", "refräng", "ritornello"), "Chorus"))
SECTION_NAMES.update(dict.fromkeys(("mostek", "brücke", "pont", "puente", "ponte", "brygga"), "Bridge"))
SECTION_NAMES.update(dict.fromkeys(("zakończenie", "schluss", "fin", "cierre", "finale", "avslutning"), "Outro"))
SECTION_NAMES["przedrefren"] = "Pre-Chorus"
_SECTION = re.compile(r"^\[?\s*([^\W\d_]+(?:[- ]chorus)?)\s*(\d{0,2})\s*\]?:?$", re.IGNORECASE)
_BARE_SECTION = re.compile(r"^\[([^\[\]]+)\]$")
_INLINE_SECTION = re.compile(r"^(\[[^\[\]]{1,80}\])\s+(.+)$")
_CUE = re.compile(r"^(.+?)\s+(?:-|–|—)\s+([^\[\]\r\n]{1,60})$")
_ID = re.compile(r"[0-9a-f]{32}")
_ASSET = re.compile(r"[a-z0-9][a-z0-9_.-]{0,79}\.(?:wav|flac)")
_KEY = re.compile(r"([A-G])([#b♯♭]?) +(major|minor)", re.IGNORECASE)
_TAG_SPLIT = re.compile(r"[,;\n]+")
_RATE = 48000
_MAX_REFERENCE = 600


class ConditioningError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _number(value, lo, hi, label, *, integer=False, code="metadata_invalid"):
    if type(value) not in (int, float) or not lo <= value <= hi or not math.isfinite(value):
        raise ConditioningError(code, f"{label} must be between {lo:g} and {hi:g}.")
    if integer and int(value) != value:
        raise ConditioningError(code, f"{label} must be a whole number.")
    return int(value) if integer else float(value)


def _object(value, allowed, code, label):
    if not isinstance(value, dict) or value.keys() - allowed:
        raise ConditioningError(code, f"{label} contains an unsupported field.")
    return value


def _text(value, maximum, label):
    if (not isinstance(value, str) or len(value) > maximum or any(
            (ord(c) < 32 and c not in "\t\n\r") or 0xD800 <= ord(c) <= 0xDFFF for c in value)):
        raise ConditioningError("query_invalid", f"{label} must contain at most {maximum} text characters.")
    return value


def parse_options(options):
    """Validate the public object without generating a seed or consulting an adapter."""
    options = _object(options if options is not None else {}, {"references", "musical", "inference", "rewrite_mode"},
                      "conditioning_invalid", "Conditioning")
    mode = options.get("rewrite_mode", "off")
    if not isinstance(mode, str) or mode not in MODES:
        raise ConditioningError("rewrite_mode_invalid", "Choose the original, tidy the text, improve the description, or expand the description and lyrics.")
    musical = _normalize_metadata(options.get("musical", {}), strict=True)
    inference = _object(options.get("inference", {}), INFERENCE, "inference_invalid", "Inference settings")
    result = {"musical": musical, "inference": {}, "rewrite_mode": mode}
    settings = result["inference"]
    for key, choices in (("music_profile", MUSIC_PROFILES), ("solver", MUSIC_SOLVERS), ("infer_method", ("ode", "sde"))):
        value = inference.get(key)
        if value is not None:
            if not isinstance(value, str) or value not in choices:
                raise ConditioningError("inference_invalid", f"Choose a supported {key.replace('_', ' ')}.")
            settings[key] = value
    for key, lo, hi, label in (("seed", 0, 2147483647, "Seed"), ("steps", 1, 100, "Generation steps"),
                               ("guidance_scale", 1, 10, "Guidance"), ("shift", 1, 5, "Schedule shift"),
                               ("retake_variance", 0, 1, "Variation"),
                               ("cfg_interval_start", 0, 1, "Guidance start"),
                               ("cfg_interval_end", 0, 1, "Guidance end")):
        if inference.get(key) is not None:
            settings[key] = _number(inference[key], lo, hi, label, integer=key in {"seed", "steps"}, code="inference_invalid")
    for key in ("use_adg", "dcw_enabled"):
        if key in inference:
            if type(inference[key]) is not bool:
                raise ConditioningError("inference_invalid", "Choose on or off for the selected guidance control.")
            settings[key] = inference[key]
    if settings.get("cfg_interval_end", 1) <= settings.get("cfg_interval_start", 0):
        raise ConditioningError("inference_invalid", "Guidance must end after it starts.")
    if settings.get("solver") == "heun" and settings.get("infer_method") == "sde":
        raise ConditioningError("inference_invalid", "Choose Euler for SDE or use Heun with ODE.")
    if settings.get("music_profile") == "compact" and settings.get("steps", 8) > 8:
        raise ConditioningError("inference_invalid", "Choose up to 8 steps for the fast profile or switch to a higher quality profile.")
    strengths = _object(inference.get("strengths", {}), ROLES, "inference_invalid", "Conditioning strengths")
    if strengths:
        settings["strengths"] = {key: _number(value, 0, 1, "Reference strength", code="inference_invalid")
                                 for key, value in strengths.items()}
    if "references" in options:
        result["references"] = options["references"]
    return result


def preparation_key(workflow, prompt, lyrics, options, references, paths, defaults, context, engine):
    """Bind an approved decision to normalized inputs and the prepared runtime."""
    files = []
    for path in paths:
        info = path.stat()
        files.append([str(path.resolve()), info.st_size, info.st_mtime_ns])
    return [workflow, prompt, lyrics, {key: value for key, value in options.items() if key != "references"},
            references, files, defaults, context, engine]


def parse_references(workflow, items):
    """Validate roles, reference counts, ownership handles and intervals without opening audio."""
    expected = ROLE_BY_WORKFLOW.get(workflow) if isinstance(workflow, str) else None
    if expected is None:
        raise ConditioningError("reference_role_invalid", "Choose a workflow that accepts audio references.")
    bounds = (2, 6) if workflow == "mashup" else (0, 6) if workflow in {"music", "generate", "vocals"} else (1, 1)
    secondary_style = workflow in STYLE_REFERENCE_WORKFLOWS
    if secondary_style:
        bounds = (1, 2)
    if not isinstance(items, list) or not bounds[0] <= len(items) <= bounds[1]:
        message = ("Choose one source recording and an optional style reference." if secondary_style else
                   "Choose two to six references." if bounds[0] == 2 else
                   "Choose one source recording." if bounds[0] else "Choose up to six reference recordings.")
        raise ConditioningError("reference_count_invalid", message)
    result = []
    for index, row in enumerate(items):
        allowed = {"role", "upload_id", "job_id", "name", "start_time", "end_time", "weight", "bpm", "keyscale", "offset"}
        row = _object(row, allowed, "reference_invalid", "Audio reference")
        role = row.get("role", expected)
        required_role = "style_reference" if secondary_style and index == 1 else expected
        if role != required_role:
            raise ConditioningError("reference_role_invalid", f"Choose a {required_role.replace('_', ' ')} in this slot.")
        upload, job, name = (row.get(key) for key in ("upload_id", "job_id", "name"))
        if isinstance(upload, str) and _ID.fullmatch(upload) and job is None and name is None:
            source = {"upload_id": upload}
        elif upload is None and isinstance(job, str) and _ID.fullmatch(job) and isinstance(name, str) and _ASSET.fullmatch(name):
            source = {"job_id": job, "name": name}
        else:
            raise ConditioningError("reference_handle_invalid", "Choose an uploaded file or a finished audio result.")
        maximum = 100 if "role" not in row and workflow == "mashup" else 1
        weight = _number(row.get("weight", 1), 0, maximum, "Reference influence", code="reference_weight_invalid")
        source.update(role=role, weight=weight / (100 if maximum == 100 else 1))
        for key in ("start_time", "end_time"):
            if row.get(key) is not None:
                source[key] = _number(row[key], 0, _MAX_REFERENCE, "Reference crop", code="reference_crop_invalid")
        if "end_time" in source and source["end_time"] - source.get("start_time", 0) < .25 - 1e-9:
            raise ConditioningError("reference_crop_invalid", "Choose at least a quarter second between crop points.")
        if "offset" in row:
            if workflow not in {"mashup", "music", "generate", "vocals"}:
                raise ConditioningError("reference_invalid", "Offsets are available for blended style references.")
            source["offset"] = _number(row["offset"], -180, 180, "Reference offset", code="reference_crop_invalid")
        if row.get("bpm") is not None:
            source["bpm"] = _number(row["bpm"], 30, 300, "Source tempo", integer=True)
        if row.get("keyscale"):
            source["keyscale"] = _metadata_value("key_scale", row["keyscale"])
        result.append(source)
    # A file may contribute distinct excerpts to a blend. Two identical excerpts
    # carry the same signal and would make the weighting control misleading.
    fingerprints = {(row.get("upload_id"), row.get("job_id"), row.get("name"), row.get("start_time", 0), row.get("end_time"))
                    for row in result}
    if len(fingerprints) != len(result):
        raise ConditioningError("reference_duplicate", "Choose a different recording or a different crop for each reference.")
    if (secondary_style and result[0]["weight"] == 0
            or result and sum(row["weight"] > 0 for row in result) < max(1, bounds[0])):
        raise ConditioningError("reference_weight_invalid", "Give each required reference more than zero influence.")
    if secondary_style and len(result) == 2 and result[1]["weight"] not in {0, 1}:
        raise ConditioningError("reference_weight_invalid", "The separate style reference can be enabled or disabled.")
    return result


def crops_and_lengths(references, paths):
    import soundfile as sf

    if len(references) != len(paths):
        raise ConditioningError("reference_count_invalid", "Choose every reference before rendering.")
    result, seen = [], set()
    for item, path in zip(references, paths):
        try:
            info = sf.info(path)
        except (OSError, ValueError, RuntimeError) as exc:
            raise ConditioningError("reference_decode_failed", "A reference could not be decoded. Upload the recording again.") from exc
        if not 1 <= info.channels <= 8 or not 8000 <= info.samplerate <= 384000:
            raise ConditioningError("reference_format_invalid", "Choose audio with a supported sample rate and up to eight channels.")
        total = round(info.frames * _RATE / info.samplerate)
        if total > _MAX_REFERENCE * _RATE or total < _RATE // 4:
            raise ConditioningError("reference_duration_invalid", "Use reference recordings between 0.25 seconds and 10 minutes long.")
        start = round(item.get("start_time", 0) * _RATE)
        end = round(item["end_time"] * _RATE) if "end_time" in item else total
        if end > total or end - start < _RATE // 4:
            raise ConditioningError("reference_crop_invalid", "The reference crop must fit within the recording and last at least 0.25 seconds.")
        span = (path, start, end)
        if span in seen:
            raise ConditioningError("reference_duplicate", "Choose a different recording or crop for each reference.")
        seen.add(span)
        result.append((start, end))
    return result


def reference_paths(app, references, paths, work, stop):
    from . import music_transform as audio

    bounds = crops_and_lengths(references, paths)
    output = []
    for index, (path, (start, end)) in enumerate(zip(paths, bounds)):
        info = audio._info(path)
        if not start and end == round(info.frames * _RATE / info.samplerate):
            output.append(audio._shape(app, path, work / f"canonical-reference-{index}.wav", stop))
            continue
        target = work / f"cropped-reference-{index}.wav"
        if audio._canonical(info):
            audio._write_slice(path, target, start, end, stop)
        else:
            app._media(["-protocol_whitelist", "file,pipe", "-ss", f"{start / _RATE:.9f}", "-i", path, "-map", "0:a:0",
                        "-vn", "-sn", "-dn", "-af", f"aresample={_RATE},apad=whole_len={end - start},atrim=end_sample={end - start}",
                        "-ac", "2", "-c:a", "pcm_s24le", target], stop, "The reference could not be cropped.")
        output.append(target)
    return output


def extract_primary(app, references, paths, work, stop, *, fields=None):
    """Analyze at most the first 36 seconds of the first active reference."""
    from . import music_transform as audio

    bounds = crops_and_lengths(references, paths)
    fields = MUSICAL if fields is None else fields
    for index, item in enumerate(references):
        if item["weight"] <= 0:
            continue
        start, end = bounds[index]
        source = paths[index]
        info = audio._info(source)
        bpm, key = item.get("bpm"), item.get("keyscale")
        wants_tempo, wants_key = "bpm" in fields and bpm is None, "key_scale" in fields and key is None
        if (wants_tempo or wants_key) and end - start >= 8 * _RATE:
            if info.samplerate != _RATE or start or end - start != audio._clock(source):
                probe = {**item, "start_time": start / _RATE, "end_time": min(end, start + 36 * _RATE) / _RATE}
                source, = reference_paths(app, [probe], [source], work, stop)
            detected_tempo, detected_key = audio._metadata(source, stop, wants_tempo=wants_tempo, wants_key=wants_key)
            bpm, key = bpm or detected_tempo, key or detected_key
        return {k: v for k, v in {"bpm": bpm, "key_scale": key, "duration_seconds": (end - start) / _RATE}.items() if v is not None}
    return {}


def _section_label(value):
    if not isinstance(value, str):
        return None
    text = value.strip()
    # Keep delivery cues in their section, including in localized lyric sheets.
    body = text[1:-1].strip() if text.startswith("[") and text.endswith("]") else text
    cue = _CUE.fullmatch(body)
    match = _SECTION.fullmatch(cue[1].strip() if cue else text)
    if not match:
        return None
    name, number = match.groups()
    canonical = SECTION_NAMES.get(name.casefold().replace("pre chorus", "pre-chorus").replace("post chorus", "post-chorus"))
    direction = f" - {cue[2].strip()}" if cue else ""
    return f"[{canonical}{' ' + number if number else ''}{direction}]" if canonical else None


def _metadata_value(key, value):
    if key == "bpm":
        return _number(value, 30, 300, "Tempo", integer=True)
    if key == "duration_seconds":
        return _number(value, .25, _MAX_REFERENCE, "Length")
    if key == "key_scale":
        match = _KEY.fullmatch(value.strip()) if isinstance(value, str) else None
        if match:
            note, accidental, scale = match.groups()
            return note.upper() + accidental.lower().replace("♯", "#").replace("♭", "b") + " " + scale.lower()
    elif key == "time_signature":
        if type(value) is int:
            value = str(value)
        if isinstance(value, str):
            match = re.fullmatch(r"([2346])(?:/(4|8))?", value.strip())
            if match:
                beats, unit = match.groups()
                expected = "8" if beats == "6" else "4"
                if unit in (None, expected):
                    return f"{beats}/{expected}"
    elif key == "language":
        if isinstance(value, str) and value in VOCAL_LANGUAGES:
            return value
    elif key == "sections" and isinstance(value, list) and len(value) <= 32:
        result = [_section_label(item) for item in value]
        if result and all(result):
            return result
    hints = {"key_scale": "Choose a musical key such as C major or F# minor.",
             "time_signature": "Choose a supported time signature such as 4/4 or 6/8.",
             "language": "Choose Auto or a supported lyric language.",
             "sections": "Choose up to 32 named song sections."}
    raise ConditioningError("metadata_invalid", hints.get(key, "That musical setting is unavailable."))


def _normalize_metadata(values, *, strict):
    if strict:
        _object(values, MUSICAL, "metadata_invalid", "Music settings")
    if not isinstance(values, dict):
        return {}
    result = {}
    for key, value in values.items():
        if key not in MUSICAL or value in (None, "") or (key == "language" and value == "auto") or (key == "sections" and value == []):
            continue
        try:
            result[key] = _metadata_value(key, value)
        except ConditioningError:
            if strict:
                raise
    return result


def _normalize_lyrics(lyrics):
    lines = [line.strip() for line in unicodedata.normalize("NFC", lyrics).splitlines()]
    result = []
    for line in lines:
        inline = _INLINE_SECTION.match(line)
        if inline and (section := _section_label(inline[1])):
            result.extend((section, inline[2]))
            continue
        marker = _section_label(line) if line.startswith("[") or line.endswith(":") else None
        if line or (result and result[-1]):
            result.append(marker or line)
    return "\n".join(result).strip()


def prompt_tips(caption, words, duration=None):
    """Advisory only. Never cut a line, repeat a chorus or change the user's clock."""
    tips = []
    if len(caption.split()) < 5:
        tips.append("missing_detail")
    lines = [re.sub(r"\[[^\]\n]*\]", "", line).strip() for line in words.splitlines()]
    lines = [line for line in lines if any(ch.isalnum() for ch in line)]
    if not lines:
        return tips
    if len(lines) >= 4 and not any(_section_label(line) for line in _normalize_lyrics(words).splitlines()):
        tips.append("unstructured")
    # Approximate syllable counts conservatively for the supported Latin scripts.
    # The guide's 6–10 target is a writing aid, never a hard cap on rap or ad libs.
    counts = [len(re.findall(r"[aeiouyąęáéíóúàèìòùäöüâêîôûëïÿœå]+", line.casefold())) for line in lines]
    if any(n > 14 for n in counts):
        tips.append("long_lines")
    if type(duration) in (int, float) and duration > 0 and sum(counts) > duration * 5:
        tips.append("dense_lyrics")
    return tips


def _descriptor_tags(values):
    seen = set()
    tags = []
    for value in values:
        if not isinstance(value, str):
            continue
        tag = " ".join(value.split()).strip(" .,-")
        if 1 <= len(tag) <= 80 and tag.casefold() not in seen:
            tags.append(tag)
            seen.add(tag.casefold())
        if len(tags) == 16:
            break
    return tags


def _prompt_metadata(caption):
    """Recognize unambiguous musical values the writer included in prose."""
    tempo = set(re.findall(r"\b(?<![-–])([0-9]{2,3})\s*bpm\b", caption, re.IGNORECASE))
    ranges = re.search(r"[0-9]\s*[-–]\s*[0-9]{2,3}\s*bpm\b", caption, re.IGNORECASE)
    keys = set(match.group() for match in re.finditer(r"\b[A-G][#b♯♭]? +(?:major|minor)\b", caption, re.IGNORECASE))
    meters = set(re.findall(r"\b([234]/4|6/8)\b", caption))
    hints = {}
    if len(tempo) == 1 and not ranges:
        hints["bpm"] = int(next(iter(tempo)))
    if len(keys) == 1:
        hints["key_scale"] = next(iter(keys))
    if len(meters) == 1:
        hints["time_signature"] = next(iter(meters))
    return _normalize_metadata(hints, strict=False)


def prepare(workflow, prompt, lyrics, options, *, extracted=None, defaults=None, rewrite_result=None):
    """Resolve and record the exact inputs for a generation attempt."""
    prompt, lyrics = _text(prompt, 1200, "Style prompt"), _text(lyrics, 6000, "Lyrics")
    options = parse_options(options)
    defaults = defaults or {}
    mode = options["rewrite_mode"]
    provider = rewrite_result.get("provider") if isinstance(rewrite_result, dict) else None
    provider_kind = provider.get("kind") if isinstance(provider, dict) else None
    protected = (workflow == "vocal2bgm" or defaults.get("instrumental")
                 or lyrics.strip().casefold() == "[instrumental]")
    if mode in {"ace_expand", "creative_expand"} and (protected or provider_kind == "ace_format"):
        mode = "ace_format"
    elif mode == "creative_expand" and provider_kind == "ace_expand":
        mode = "ace_expand"
    manual = options["musical"]
    normalized_caption = " ".join(unicodedata.normalize("NFC", prompt).split())
    tags = _descriptor_tags(_TAG_SPLIT.split(normalized_caption))
    caption, words, proposals = prompt, lyrics, {}
    state, notices = "off", []
    if mode != "off":
        caption, words, state = normalized_caption, _normalize_lyrics(lyrics), "normalized"
        proposals = _prompt_metadata(caption)
    if mode in {"creative_expand", "ace_format", "ace_expand"}:
        try:
            result = _object(rewrite_result, {"caption", "lyrics", "tags", "metadata", "suggested_metadata",
                                              "provider", "prompt_tips"}, "rewrite_failed", "Prompt rewrite")
            candidate = _text(result.get("caption", ""), 1200, "Expanded caption").strip()
            if not candidate:
                raise ConditioningError("rewrite_failed", "The prompt rewriter returned no caption.")
            if mode == "ace_expand" or (mode == "creative_expand" and not words):
                expanded = _normalize_lyrics(_text(result.get("lyrics", ""), 6000, "Expanded lyrics"))
                if len(expanded) > 6000 or not has_sung_words(expanded):
                    raise ConditioningError("rewrite_failed", "The prompt rewriter returned no singable lyrics.")
                words = expanded
            proposed_tags = result.get("tags", [])
            if isinstance(proposed_tags, list):
                tags = _descriptor_tags([*proposed_tags[:32], *_TAG_SPLIT.split(candidate), *tags])
            proposals = {**_normalize_metadata(result.get("metadata", result.get("suggested_metadata")), strict=False), **proposals}
            if mode == "ace_format":
                caption, words, state = candidate, lyrics, "formatted"
            else:
                caption, state = candidate, "expanded"
        except ConditioningError:
            caption, words, state = prompt, lyrics, "fallback"
            notices.append("rewrite_fallback")
    extracted = _normalize_metadata(extracted, strict=False)
    fallback = _normalize_metadata(defaults, strict=False)
    # Caption formatting must not truncate the arrangement to a planner's guessed length.
    if mode in {"ace_format", "ace_expand", "creative_expand"}:
        for key in ("duration_seconds", "language", "sections"):
            proposals.pop(key, None)
    if workflow in {"music", "generate", "vocals", "mashup"}:
        if manual.get("duration_seconds", 10) < 10:
            raise ConditioningError("metadata_invalid", "Choose a generation length of at least 10 seconds.")
        for row in (extracted, proposals, fallback):
            if row.get("duration_seconds", 10) < 10:
                row.pop("duration_seconds")
    metadata = {}
    provenance = {}
    for source, row in (("default", fallback), ("rewrite", proposals), ("reference", extracted), ("manual", manual)):
        metadata.update(row)
        provenance.update(dict.fromkeys(row, source))
    sections = [_section_label(line) for line in words.splitlines() if _BARE_SECTION.fullmatch(line.strip())]
    sections = [section for section in sections if section]
    if "sections" not in metadata and sections:
        metadata["sections"], provenance["sections"] = sections, "lyrics"
    strength = options["inference"].get("strengths", {})
    role = ROLE_BY_WORKFLOW.get(workflow)
    if any(name != role for name in strength):
        raise ConditioningError("reference_role_invalid", "That reference strength does not apply to the selected workflow.")
    inference = {**{key: defaults[key] for key in INFERENCE if key in defaults and defaults[key] is not None},
                 **options["inference"]}
    if inference.get("music_profile") == "compact" and defaults.get("accompaniment_mode") != "complete":
        inference.setdefault("steps", 8)
        inference.setdefault("guidance_scale", 1.0)
    seed = inference.get("seed", defaults.get("seed"))
    inference["seed"] = secrets.randbelow(2**31) if seed is None else _number(seed, 0, 2**31 - 1, "Seed", integer=True)
    tips = prompt_tips(caption, "" if protected else words, metadata.get("duration_seconds"))
    if workflow == "repaint" and state == "expanded" and "dense_lyrics" in (rewrite_result.get("prompt_tips") or []):
        if "dense_lyrics" not in tips:
            tips.append("dense_lyrics")
    return {"original": {"prompt": prompt, "lyrics": lyrics}, "caption": caption, "lyrics": words, "tags": tags,
            **({"rewrite_provider": rewrite_result["provider"]} if state in {"expanded", "formatted"}
               and isinstance(rewrite_result.get("provider"), dict) else {}),
            "prompt_tips": tips,
            "metadata": metadata, "reference_metadata": extracted,
            "suggested_metadata": {key: value for key, value in proposals.items() if key not in manual},
            "inference": inference, "provenance": provenance, "rewrite_mode": mode, "rewrite_state": state, "notices": notices}


def apply(spec, receipt):
    """Project a resolved receipt onto the stable native render recipe."""
    result = {**spec, "prompt": receipt["caption"], "lyrics": receipt["lyrics"], "conditioning_receipt": receipt}
    fields = {"bpm": "bpm", "key_scale": "keyscale", "time_signature": "timesignature", "duration_seconds": "duration", "language": "language"}
    for key, field in fields.items():
        if key in receipt["metadata"]:
            value = receipt["metadata"][key]
            result[field] = value.partition("/")[0] if key == "time_signature" else value
    result.update({key: receipt["inference"][key] for key in sorted(INFERENCE - {"strengths"})
                   if key in receipt["inference"]})
    role = ROLE_BY_WORKFLOW.get(spec.get("kind"))
    if role in receipt["inference"].get("strengths", {}):
        result["strength"] = receipt["inference"]["strengths"][role]
    # Avoid duplicating an outline that is already explicit in the lyrics.
    structure = receipt["metadata"].get("sections")
    if structure and receipt["provenance"].get("sections") != "lyrics":
        written = [_section_label(line) for line in result["lyrics"].splitlines() if _BARE_SECTION.fullmatch(line.strip())]
        if structure == [section for section in written if section]:
            return result
        outline = " → ".join(receipt["metadata"]["sections"])
        result["prompt"] += (" " if result["prompt"] else "") + "Structure: " + outline + "."
    return result
