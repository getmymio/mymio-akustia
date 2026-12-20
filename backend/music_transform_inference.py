"""Run source-conditioned music jobs on Akustia's local music renderer."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Event
import unicodedata

from . import ace018
from .ace018_worker import cover_schedule
from .adapters import _check_cancel, _write_generated_music
from .music_transform import STRENGTHS


TRANSFORMS = frozenset({"mashup", "cover", "repaint", "vocal2bgm"})
INSTRUMENTS = {
    "drums": "drum drums kit kick kicks snare snares cymbals perkusja perkusje perkusji bebny bebnow stopa schlagzeug batterie batteria bateria trummor",
    "bass": "bass basses bassline basslines subbass 808 bas basu basem bajo basse basso",
    "guitar": "guitar guitars riff riffs gitara gitary gitar gitarach gitarowy gitarowe gitarren gitarre guitare guitares chitarra guitarra guitarras",
    "keyboard": "keyboard keyboards piano pianos organ organs keys klawisze fortepian pianino organy orgue organo klaviatur",
    "percussion": "percussion conga congas timbales bongo bongos kongi bongosy tambourine maracas perkusjonalia percussionen percusion percussioni slagverk",
    "strings": "strings violin violins cello cellos fiddle fiddles smyczki skrzypce wiolonczela corde cuerdas streicher strangar",
    "synth": "synth synths synthesizer synthesizers synthesiser saw supersaw syntezator syntezatory syntezatorow sintetizador sintetizzatore syntar",
    "fx": "fx effects efekty effekte effets effetti efectos",
    "brass": "brass horns horn trumpet trumpets trombone trombones trabki trabka trabek trabkami puzon waltornia trompete trompette trompeta tromba cuivres blechblaser bleckblas",
    "woodwinds": "woodwind woodwinds flute flutes clarinet clarinets saxophone saxophones flet flety klarnet oboj saksofon holzblaser flauta flauto traversflot",
}
INSTRUMENT_WORDS = {word: name for name, words in INSTRUMENTS.items() for word in words.split()}
EXCLUDE = frozenset("no not without avoid omit exclude bez pomin wyklucz keine keinen kein ohne sans sauf pas senza sin excluye utan undvik".split())
TURN_POSITIVE = frozenset("but with instead rather ale z lecz aber mit sondern mais avec ma con pero med fast".split())
GENRE_TRACKS = {
    "metal": ("drums", "bass", "guitar"), "hardstyle": ("drums", "bass", "synth"),
    "drill": ("drums", "bass", "synth"), "techno": ("drums", "bass", "synth"),
    "trance": ("drums", "bass", "synth"), "salsa": ("percussion", "bass", "brass", "keyboard"),
    "latino": ("drums", "bass", "percussion", "brass"), "latin": ("drums", "bass", "percussion", "brass"),
    "funk": ("drums", "bass", "guitar", "keyboard"), "reggae": ("drums", "bass", "guitar", "keyboard"),
}


def validate_inference(engine, recipe: dict) -> dict:
    """Resolve the actual device, weights and applied controls before queuing."""
    # An audio-to-audio inference window can differ from both the source and the saved result.
    return engine.validate_music_profile({**recipe, "duration": None}, task=recipe["kind"])


def accompaniment_tracks(caption: str, explicit=None) -> list[str]:
    if explicit is not None:
        if (not isinstance(explicit, list) or not 1 <= len(explicit) <= len(INSTRUMENTS)
                or any(not isinstance(name, str) or name not in INSTRUMENTS for name in explicit)
                or len(set(explicit)) != len(explicit)):
            raise ValueError("Choose one or more supported accompaniment instruments without duplicates.")
        return explicit.copy()

    normalized = unicodedata.normalize("NFKD", caption.casefold().replace("ł", "l"))
    plain = "".join(char for char in normalized if not unicodedata.combining(char))
    words = re.findall(r"[a-z0-9]+|[.,;!?]", plain)
    related, selected, excluded = [], set(), set()
    negative = False
    for index, word in enumerate(words):
        if word in EXCLUDE and words[index + 1:index + 2] != ["only"]:
            negative = True
        elif word in TURN_POSITIVE or word in ".,;!?":
            negative = False
        elif name := INSTRUMENT_WORDS.get(word):
            (excluded if negative else selected).add(name)
        elif not negative and word in GENRE_TRACKS:
            related.extend(GENRE_TRACKS[word])
    names = selected or set(related or ("drums", "bass", "keyboard"))
    allowed = names - excluded
    if not allowed:
        allowed = next(({name} for name in INSTRUMENTS if name not in excluded), set())
    if not allowed:
        raise ValueError("The arrangement excludes every available instrument. Choose at least one instrument to add.")
    return [name for name in INSTRUMENTS if name in allowed]


def _request(recipe: dict, selected: dict) -> tuple[dict, str]:
    kind = recipe.get("kind")
    if kind not in TRANSFORMS:
        raise ValueError("Choose a supported audio creation mode.")
    caption = str(recipe.get("prompt") or "").strip()
    lyrics = str(recipe.get("lyrics") or "").strip()
    language = recipe.get("language") or "auto"
    instrumental = recipe.get("instrumental") is True
    seed = recipe.get("seed")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("A saved render seed is required for source-based generation.")
    complete = kind == "vocal2bgm" and recipe.get("accompaniment_mode") == "complete"
    steps = selected["steps"]
    duration = recipe.get("duration")
    if type(duration) not in (float, int) or not math.isfinite(duration) or not 0 < duration <= 600:
        raise ValueError("The prepared reference needs to be between zero and ten minutes long.")
    strength = recipe.get("strength", .85 if recipe.get("cover_mode") == "preserve" else STRENGTHS[kind])
    if type(strength) not in (float, int) or not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Choose a reference strength between 0 and 100%.")

    mode = "repaint" if kind == "repaint" else "complete" if complete else "cover"
    caption_without_extras = None
    if kind in {"cover", "mashup"} and recipe.get("cover_mode") == "preserve":
        mode = "cover-nofsq"
    if kind == "repaint":
        caption = caption or "Continue the original arrangement, energy and sound through the edited section."
    elif kind == "vocal2bgm":
        # Put musical descriptors first. The source is a timing guide, and a
        # mixed source is isolated before it reaches this request.
        caption = f"{caption.rstrip('. ')}. Instrumental accompaniment following the vocal guide's phrasing and rests."
        if not complete:
            caption += " No lead or backing vocals."
            instrumental = True
        if cues := str(recipe.get("timing_cues") or "").strip():
            caption += " Timing cues: " + cues
        if lyrics and not complete:
            caption_without_extras = caption
            sections = re.findall(r"\[([^\[\]\n]{1,48})\]", lyrics)
            if sections:
                caption += " Arrangement: " + ", ".join(sections)[:160] + "."
            else:
                caption += " Follow the phrasing of the recorded vocal."
    request = {
        "task_type": mode,
        "caption": caption,
        "lyrics": "[Instrumental]" if instrumental else lyrics,
        "vocal_language": "unknown" if instrumental else "" if language == "auto" else language,
        "synth_model": selected["checkpoint"],
        "seed": seed,
        "duration": duration,
        "inference_steps": steps,
        "guidance_scale": selected["guidance_scale"],
        "solver": selected["solver"],
        "output_format": "wav32",
        "lm_batch_size": 1,
        "synth_batch_size": 1,
    }
    if caption_without_extras is not None:
        request["caption_without_extras"] = caption_without_extras
    request.update(ace018.generation_controls(recipe, selected))
    if mode == "repaint":
        request.update(repaint_strength=strength, chunk_mask_mode="explicit")
    for field in ("bpm", "keyscale", "timesignature"):
        if recipe.get(field) is not None:
            request[field] = recipe[field]
    if mode == "repaint":
        start, end = recipe.get("start_time"), recipe.get("end_time")
        if (type(start) not in (int, float) or type(end) not in (int, float)
                or not (0 <= start < end <= duration + 1 / 48000)):
            raise ValueError("The edit needs a start and end within the prepared reference.")
        request.update(repainting_start=start, repainting_end=min(end, duration))
    elif mode == "complete":
        chosen = accompaniment_tracks(recipe.get("prompt") or "", recipe.get("accompaniment_tracks"))
        request["track"] = " | ".join(name.upper() for name in chosen)
    elif request.get("flow_edit_morph"):
        request["audio_cover_strength"] = 1.0
    else:
        # Source blend shortens the schedule before the model quantizes the
        # conditioned fraction. Keep at least one step for nonzero influence.
        request["requested_source_strength"] = strength
        _, _, request["audio_cover_strength"] = cover_schedule(
            steps, request["shift"], request.get("cover_noise_strength", 0), strength)
    method = "instrumental_guide" if kind == "vocal2bgm" and not complete else mode
    return request, method


def transform(engine, source: Path, target: Path, recipe: dict, work: Path, report, stop: Event) -> dict:
    """Accept the prepared stereo audio and produce a validated 48 kHz render."""
    _check_cancel(stop)
    selected = engine.validate_music_profile(recipe, task=recipe["kind"])
    request, method = _request(recipe, selected)
    source = source.resolve(strict=True)
    style = recipe.get("style_reference_audio")
    style = Path(style).resolve(strict=True) if style else None
    target = target.resolve()
    if target in (source, style):
        raise ValueError("Choose a separate output for the source-based render.")
    target.parent.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="conditioned-music-", dir=work) as scratch:
        folder = Path(scratch)
        spec = folder / "transform.json"
        spec.write_text(json.dumps(request, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        report("synthesis", 0, "Reading the prepared audio reference.")

        schedule = ace018.render(engine, selected, spec, folder / "transform0.wav", report, stop,
                                 source=source, reference=style) or {}
        _check_cancel(stop)
        with TemporaryDirectory(prefix="validating-music-", dir=target.parent) as pending:
            pcm = Path(pending) / "render.wav"
            _write_generated_music(spec.with_name(spec.stem + "0.wav"), pcm, stop, subtype="PCM_24")
            _check_cancel(stop)
            pcm.replace(target)
    engine._record_ace_workflow(selected, "complete" if method == "complete" else recipe["kind"])
    if not schedule and "audio_cover_strength" in request and not request.get("flow_edit_morph"):
        remaining, conditioned, _ = cover_schedule(request["inference_steps"], request["shift"],
                                                    request.get("cover_noise_strength", 0),
                                                    request["audio_cover_strength"])
        schedule.update(effective_steps=remaining, effective_source_strength=conditioned / remaining)
    return {**selected, "method": method, "seed": request["seed"], "runner_encoding": "FLOAT",
            **({"accompaniment_tracks": request["track"].casefold().split(" | ")} if "track" in request else {}),
            **schedule,
            "style_reference": "separate" if style is not None and style != source else "source" if style else "none"}
