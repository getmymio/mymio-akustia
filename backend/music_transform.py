"""Validation, conditioning and export for Akustia's audio-to-audio jobs."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
from math import inf, isfinite, log10, nextafter, pi, sqrt, tau
import re
import secrets

from .adapters import ROFORMER_MODEL, SEPARATION_ENGINE, _check_cancel, has_sung_words
from . import conditioning
from .mastering_flow import mastering_preset

RATE = 48000
# ACE-Step v0.1.8 encodes at 25 Hz and pads each latent batch to at least
# 128 frames in ConditioningTargetMixin._prepare_target_latents_and_wavs.
ACE_HOP = RATE // 25
ACE_MIN_SAMPLES = 128 * ACE_HOP
MAX_INPUT_SECONDS = 600
MAX_SECONDS = 180
MAX_ACCELERATED_SECONDS = 240
MAX_STYLE_REFERENCE_SECONDS = 36
MIN_SECONDS = 10
MIN_EDIT_SECONDS = .25
BLOCK = 65536
HEADROOM = 10 ** (-1 / 20)
PCM_DTYPES = {"PCM_16": "int16", "PCM_24": "int32"}
KINDS = frozenset({"mashup", "cover", "repaint", "vocal2bgm"})
KEY = re.compile(r"([A-Ga-g])([#b♯♭]?)[ ]+(major|minor)", re.IGNORECASE)
KEY_ROOTS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
ROOT_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
OPTIONAL_COMMON = conditioning.TUNING | {"prompt", "lyrics", "seed", "steps", "device", "bpm", "keyscale", "timesignature", "strength",
                   "guidance_scale", "music_profile", "solver"}
MORPH_CONTROLS = {"cover_noise_strength", "flow_edit_morph", "flow_edit_source_caption", "flow_edit_source_lyrics",
                  "flow_edit_n_min", "flow_edit_n_max", "flow_edit_n_avg"}
MODE_FIELDS = {
    "mashup": MORPH_CONTROLS | {"duration", "instrumental", "normalize_inputs", "auto_align", "cover_mode"},
    "cover": MORPH_CONTROLS | {"duration", "instrumental", "cover_mode"},
    "repaint": {"start_time", "end_time", "crossfade", "context"},
    "vocal2bgm": {"extract_vocals", "output_mode", "vocal_gain", "backing_gain", "timing_cues", "mastering",
                  "accompaniment_mode", "accompaniment_tracks", "backing_cleanup"},
}
STRENGTHS = {"mashup": .45, "cover": .45, "repaint": .75, "vocal2bgm": .25}


def _number(value, low, high, what, *, integer=False):
    if type(value) not in (int, float) or not low <= value <= high or not isfinite(value):
        raise ValueError(f"{what} must be between {low:g} and {high:g}.")
    if integer:
        if value != int(value):
            raise ValueError(f"{what} must be a whole number.")
        return int(value)
    return float(value)


def _optional_number(obj, name, low, high, what, *, integer=False):
    value = obj.get(name)
    return None if value is None else _number(value, low, high, what, integer=integer)


def _flag(obj, name, default):
    value = obj.get(name, default)
    if type(value) is not bool:
        raise ValueError("Select an on or off value for " + name.replace("_", " ") + ".")
    return value


def _text(obj, key, count):
    value = obj.get(key, "")
    if not isinstance(value, str) or len(value) > count or any(
        (ord(char) < 32 and char not in "\r\n\t") or 0xd800 <= ord(char) <= 0xdfff for char in value
    ):
        raise ValueError(f"Enter {key.replace('_', ' ')} using up to {count} text characters.")
    return value.strip()


def _key(value):
    if value in (None, ""):
        return None
    match = KEY.fullmatch(value.strip()) if isinstance(value, str) else None
    if not match:
        raise ValueError("Choose a musical key such as C major, F# minor or B♭ major.")
    note, accidental, scale = match.groups()
    return f"{note.upper()}{accidental.lower().replace('♯', '#').replace('♭', 'b')} {scale.lower()}"


def _signature(value):
    if value in (None, ""):
        return None
    return conditioning._metadata_value("time_signature", value).partition("/")[0]


def parse_transform(kind, sources, settings):
    """Return a normalized, JSON-safe recipe. A new seed is resolved once."""
    if not isinstance(kind, str) or kind not in KINDS:
        raise ValueError("Choose Mashup, Cover, Repaint or Vocal to backing.")
    tracks = conditioning.parse_references(kind, sources)
    if not isinstance(settings, dict):
        raise ValueError("Provide a set of render settings.")
    if set(settings) - OPTIONAL_COMMON - MODE_FIELDS[kind] - {"rights_confirmed", "conditioning"}:
        raise ValueError("The render contains an option that does not apply to this task.")
    prompt = _text(settings, "prompt", 1200)
    lyrics = _text(settings, "lyrics", 6000)
    if not prompt and not (kind == "repaint" and lyrics):
        raise ValueError("Enter the style, arrangement or changes you want to hear.")
    if lyrics and kind != "vocal2bgm" and not has_sung_words(lyrics):
        raise ValueError("Enter the words to sing, or leave lyrics blank.")
    device = settings.get("device", "auto")
    if not isinstance(device, str) or device not in {"auto", "cpu", "cuda"}:
        raise ValueError("Choose Auto, CPU or CUDA for music generation.")
    seed = _optional_number(settings, "seed", 0, 2147483647, "Seed", integer=True)
    result = {"kind": kind, "sources": tracks, "prompt": prompt, "lyrics": lyrics,
              "seed": secrets.randbelow(2147483648) if seed is None else seed, "device": device,
              "strength": _number(settings.get("strength", STRENGTHS[kind]), 0, 1, "Change strength"),
              "bpm": _optional_number(settings, "bpm", 30, 300, "Tempo", integer=True),
              "keyscale": _key(settings.get("keyscale")), "timesignature": _signature(settings.get("timesignature"))}
    result.update(conditioning.parse_options({"inference": {key: settings[key] for key in conditioning.INFERENCE
                                                             if key in settings}})["inference"])
    if kind in ("mashup", "cover"):
        result["duration"] = _optional_number(settings, "duration", MIN_SECONDS, MAX_ACCELERATED_SECONDS, "Length")
        result["instrumental"] = _flag(settings, "instrumental", False)
        if result["instrumental"] and lyrics:
            raise ValueError("Switch off instrumental mode to use new lyrics.")
        mode = settings.get("cover_mode", "restyle")
        if mode not in ("restyle", "preserve"):
            raise ValueError("Choose Restyle or Preserve structure.")
        result["cover_mode"] = mode
        if "strength" not in settings and mode == "preserve":
            result["strength"] = .85
        if _flag(settings, "flow_edit_morph", False):
            if _number(settings.get("cover_noise_strength", 0), 0, .99, "Source blend"):
                raise ValueError("Turn off source blend before using Flow Edit.")
            original = _text(settings, "flow_edit_source_caption", 1200)
            words = _text(settings, "flow_edit_source_lyrics", 6000)
            if not (original or words):
                raise ValueError("Describe the current audio or enter the original lyrics before reshaping it.")
            lo = _number(settings.get("flow_edit_n_min", 0), 0, 1, "Edit start")
            hi = _number(settings.get("flow_edit_n_max", 1), 0, 1, "Edit end")
            if hi <= lo:
                raise ValueError("The end of the edit must follow its start.")
            result.update(flow_edit_morph=True, flow_edit_source_caption=original, flow_edit_source_lyrics=words,
                          flow_edit_n_min=lo, flow_edit_n_max=hi,
                          flow_edit_n_avg=_number(settings.get("flow_edit_n_avg", 1), 1, 3, "Edit passes", integer=True))
        else:
            default_noise = .25 if mode == "preserve" else .12
            result["cover_noise_strength"] = _number(settings.get("cover_noise_strength", default_noise), 0, .99,
                                                      "Source blend")
    if kind == "mashup":
        result.update(normalize_inputs=_flag(settings, "normalize_inputs", True),
                      auto_align=_flag(settings, "auto_align", True))
    elif kind == "repaint":
        start = _number(settings.get("start_time"), 0, MAX_INPUT_SECONDS, "Edit start")
        end = _number(settings.get("end_time"), 0, MAX_INPUT_SECONDS, "Edit end")
        if not MIN_EDIT_SECONDS <= end - start + 1e-9 <= MAX_ACCELERATED_SECONDS + 1e-9:
            raise ValueError(f"Choose an edit between 0.25 and {MAX_ACCELERATED_SECONDS} seconds long.")
        result.update(start_time=start, end_time=end,
                      crossfade=_number(settings.get("crossfade", .06), 0, 1, "Crossfade"),
                      context=_number(settings.get("context", 8), .5, 30, "Context"))
    elif kind == "vocal2bgm":
        mode = settings.get("output_mode", "mix")
        if mode not in ("backing", "mix"):
            raise ValueError("Choose instrumental backing or a mix with vocals.")
        terms = _text(settings, "timing_cues", 1000)
        result.update(extract_vocals=_flag(settings, "extract_vocals", True), output_mode=mode, timing_cues=terms,
                      vocal_gain=_number(settings.get("vocal_gain", 0), -30, 12, "Vocal level"),
                      backing_gain=_number(settings.get("backing_gain", -6), -30, 12, "Backing level"))
        cleanup = settings.get("backing_cleanup", "auto")
        if cleanup not in ("auto", "on", "off"):
            raise ValueError("Choose Automatic, Always clean, or Keep the generated backing.")
        result["backing_cleanup"] = cleanup
        if "mastering" in settings:
            result["mastering"] = mastering_preset(settings["mastering"])
        if "accompaniment_mode" in settings:
            mode = settings["accompaniment_mode"]
            if mode not in ("guide", "complete"):
                raise ValueError("Choose Guide or Complete arrangement.")
            result["accompaniment_mode"] = mode
        if "accompaniment_tracks" in settings:
            from .music_transform_inference import accompaniment_tracks

            if result.get("accompaniment_mode") != "complete":
                raise ValueError("Choose Complete arrangement to select individual instruments.")
            result["accompaniment_tracks"] = accompaniment_tracks(prompt, settings["accompaniment_tracks"])
    return result


def _info(path):
    import soundfile as sf

    try:
        info = sf.info(path)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError("This audio could not be opened. Choose the source again.") from error
    if not info.channels or not info.frames or not info.samplerate:
        raise ValueError("The source audio is empty.")
    return info


def _clock(path):
    info = _info(path)
    return round(info.frames * RATE / info.samplerate)


def delivery_clocks(source, output, stop):
    """Measure the export clock and the rendered signal around a length trim."""
    import numpy as np
    import soundfile as sf

    source_seconds, output_seconds = _clock(source) / RATE, _clock(output) / RATE
    padded = max(0., round(output_seconds - source_seconds, 4))
    cropped = max(0., round(source_seconds - output_seconds, 4))
    details = {"inference_seconds": source_seconds, "output_seconds": output_seconds,
               "padded_seconds": padded, "cropped_seconds": cropped}
    with sf.SoundFile(output) as audio:
        end = audio.frames
        search = max(0, end - 30 * audio.samplerate)
        while end > search:
            _check_cancel(stop)
            start = max(search, end - audio.samplerate)
            audio.seek(start)
            block = audio.read(end - start, dtype="float32", always_2d=True)
            active = np.flatnonzero(np.any(np.abs(block) >= .002, axis=1))
            if len(active):
                details["last_signal_seconds"] = round((start + int(active[-1]) + 1) / audio.samplerate, 3)
                break
            end = start
    if cropped:
        with sf.SoundFile(source) as audio:
            trim = round(output_seconds * audio.samplerate)
            radius = audio.samplerate // 8
            start = max(0, trim - radius)
            audio.seek(start)
            sounds = [audio.read(frames, dtype="float32", always_2d=True)
                      for frames in (trim - start, min(radius, audio.frames - trim))]
            details["trim_in_active_audio"] = all(data.size and float(np.mean(data ** 2)) > 1e-5 for data in sounds)
    return details


def _canonical(info):
    return (info.samplerate == RATE and info.channels == 2 and info.subtype in PCM_DTYPES
            and info.format in {"WAV", "WAVEX"})


def _render_limit(recipe):
    return min(MAX_ACCELERATED_SECONDS, recipe.get("inference_max_seconds", MAX_SECONDS))


def _cover_clock(recipe, frames, source_bpm):
    locks = (recipe.get("conditioning_receipt") or {}).get("provenance", {})
    target_bpm = recipe.get("bpm")
    requested_length = recipe.get("duration")
    if requested_length is not None and not (
            source_bpm and target_bpm and locks.get("duration_seconds") == "reference"):
        output = round(requested_length * RATE)
    elif target_bpm and source_bpm:
        output = round(frames * source_bpm / target_bpm)
    else:
        output = frames
    if not output or not .5 <= frames / output <= 2.005:
        raise ValueError("Keep the cover between half and twice the original length, or use a shorter source.")
    maximum = _render_limit(recipe)
    if output > maximum * RATE:
        raise ValueError(f"Choose a cover length of {maximum} seconds or less for the selected rendering device.")
    return output


def _repaint_window(recipe, frames):
    start = round(recipe["start_time"] * RATE)
    end = round(recipe["end_time"] * RATE)
    if end > frames:
        raise ValueError("The edit end is past the end of the source recording.")
    maximum = _render_limit(recipe)
    if end - start > maximum * RATE:
        raise ValueError(f"Choose an edit no longer than {maximum} seconds for the selected rendering device.")
    margin = min(round(recipe["context"] * RATE), (maximum * RATE - (end - start)) // 2)
    return start, end, max(0, start - margin), min(frames, end + margin)


def validate_sources(recipe, paths):
    """Validate only the owned, resolved sources without starting a worker."""
    lengths = [end - start for start, end in conditioning.crops_and_lengths(recipe["sources"], paths)]
    kind = recipe["kind"]
    max_seconds = _render_limit(recipe)
    locked = (recipe.get("conditioning_receipt") or {}).get("provenance", {})
    if kind in {"repaint", "vocal2bgm"} and locked.get("duration_seconds") == "manual" and (
            abs(round(recipe["duration"] * RATE) - lengths[0]) > RATE // 100):
        raise conditioning.ConditioningError("metadata_conflict", "The output length must match the source crop for this workflow.")
    if kind == "repaint":
        _repaint_window(recipe, lengths[0])
    elif kind == "vocal2bgm" and lengths[0] > max_seconds * RATE:
        raise ValueError(f"Choose a vocal clip no longer than {max_seconds} seconds for the selected rendering device.")
    elif kind == "cover":
        receipt = recipe.get("conditioning_receipt") or {}
        original_bpm = recipe["sources"][0].get("bpm") or receipt.get("reference_metadata", {}).get("bpm")
        output = _cover_clock(recipe, lengths[0], original_bpm)
        if recipe["sources"][0].get("bpm") and locked.get("duration_seconds") == locked.get("bpm") == "manual" and (
                abs(original_bpm * lengths[0] / output - recipe["bpm"]) > 3):
            raise conditioning.ConditioningError("metadata_conflict", "The locked tempo and length do not agree with the reference crop. Unlock one of them.")
    elif kind == "mashup" and (recipe.get("duration") or 0) > max_seconds:
        raise ValueError(f"Choose a mashup length of {max_seconds} seconds or less for the selected rendering device.")
    return lengths


def _level(blocks, stop):
    import numpy as np

    peak = 0.0
    rms = []
    for block in blocks:
        _check_cancel(stop)
        if not np.isfinite(block).all():
            raise ValueError("The audio contains unreadable samples.")
        if not block.size:
            continue
        peak = max(peak, float(np.max(np.abs(block))))
        squared = np.mean(block * block, axis=0, dtype=np.float64)
        centered = float(np.mean(squared - np.mean(block, axis=0, dtype=np.float64) ** 2))
        rms.append(sqrt(max(0.0, centered)))
    sustained = float(np.percentile(rms, 75)) if rms else 0.0
    if peak < .0005 or not rms or max(rms) < .00008:
        raise ValueError("No usable audio was found. Choose a clear recording or adjust the reference levels.")
    return peak, sustained, max(rms)


def _levels(path, stop):
    import soundfile as sf

    with sf.SoundFile(path) as audio:
        return _level(audio.blocks(blocksize=BLOCK, dtype="float32", always_2d=True), stop)


def _shape(app, source, target, stop, *, frames=None, shift=0, tempo=1.0):
    """Prepare the 48 kHz stereo source clock using the existing local decoder."""
    info = _info(source)
    if frames in (None, info.frames) and shift == 0 and tempo == 1 and _canonical(info):
        return source
    if not shift and tempo == 1:
        app._wav(source, target, stop, frames, precision=24)
        return target
    # Couple both channels during pitch/time changes to keep stereo transients
    # together. Float prevents peaks from clipping before the one gain trim.
    pitch = 2 ** (shift / 12)
    floating = target.with_suffix(".float.wav")

    def render(filters):
        if frames is not None:
            filters.extend((f"apad=whole_len={frames}", f"atrim=end_sample={frames}"))
        app._media(["-protocol_whitelist", "file,pipe", "-i", source, "-map", "0:a:0", "-vn", "-sn", "-dn",
                    "-af", ",".join(filters), "-ac", "2", "-c:a", "pcm_f32le", "-t", str(MAX_INPUT_SECONDS + 1), floating],
                   stop, "The track could not be aligned. Try the original tempo and key.")

    initial = f"aresample={RATE}:osf=fltp"
    try:
        render([initial, f"rubberband=tempo={tempo:.10f}:pitch={pitch:.10f}:channels=together:formant=preserved"])
    except ValueError as exc:
        # Some portable FFmpeg builds omit librubberband.
        if "no such filter" not in getattr(exc, "diagnostic_tail", "").lower():
            raise
        adjusted = round(RATE * pitch)
        filters = [initial]
        if shift:
            filters.extend((f"asetrate={adjusted}", f"aresample={RATE}"))
        # Combining tempo and pitch avoids a second pass. atempo skips samples
        # above 2x, so split extreme transforms into equal supported stages.
        ratio = tempo * RATE / adjusted
        if not .5 <= ratio <= 2:
            filters.extend([f"atempo={sqrt(ratio):.10f}"] * 2)
        elif ratio != 1:
            filters.append(f"atempo={ratio:.10f}")
        render(filters)
    _peak_export(floating, target, frames or _clock(floating), stop)
    floating.unlink()
    return target


def _copy_frames(reader, writer, count, stop, *, gain=1.0):
    dtype = PCM_DTYPES.get(reader.subtype, "float64") if gain == 1 else "float64"
    while count:
        _check_cancel(stop)
        block = reader.read(min(count, BLOCK), dtype=dtype, always_2d=True)
        if not len(block):
            raise RuntimeError("An audio source ended before its expected position.")
        writer.write(block if gain == 1 else block * gain)
        count -= len(block)


def _write_slice(source, target, start, end, stop):
    import soundfile as sf

    with sf.SoundFile(source) as reader:
        subtype = reader.subtype if reader.subtype in PCM_DTYPES else "PCM_24"
        with sf.SoundFile(target, "w", RATE, 2, subtype=subtype) as writer:
            reader.seek(start)
            _copy_frames(reader, writer, end - start, stop)


def _peak_export(source, target, frames, stop, *, tolerance=0):
    """Match samples with small bounded padding, and attenuate only peak overruns."""
    import numpy as np
    import soundfile as sf

    with sf.SoundFile(source) as audio:
        if abs(audio.frames - frames) > tolerance or audio.samplerate != RATE or audio.channels != 2:
            raise RuntimeError("The rendered audio did not match the source timeline. Retry this render.")
        usable = min(frames, audio.frames)
        peak, _, _ = _level(audio.blocks(frames=usable, blocksize=BLOCK, dtype="float32", always_2d=True), stop)
        audio.seek(0)
        gain = min(1.0, HEADROOM / peak)
        with sf.SoundFile(target, "w", RATE, 2, subtype="PCM_24") as out:
            gap = frames - usable
            if gap > 0:
                fade = min(usable, RATE // 100)
                _copy_frames(audio, out, usable - fade, stop, gain=gain)
                tail = audio.read(fade, dtype="float64", always_2d=True)
                out.write(tail * np.linspace(gain, 0, fade, endpoint=True)[:, None])
                out.write(np.zeros((gap, 2), dtype=np.int16))
            else:
                _copy_frames(audio, out, usable, stop, gain=gain)


def _infer_tempo(novelty):
    import numpy as np

    novelty = novelty - np.mean(novelty)
    energy = float(novelty @ novelty)
    if energy <= 1e-8:
        return None
    relation = np.correlate(novelty, novelty, "full")[len(novelty) - 1:] / energy
    peaks = [index for index in range(33, 101) if relation[index] >= max(relation[index - 1], relation[index + 1], .32)]
    if not peaks:
        return None
    best = max(peaks, key=relation.__getitem__)
    if any(abs(index - best) > 3 and abs(index - best * 2) > 4 and abs(index * 2 - best) > 4
           and relation[index] > relation[best] - .08 for index in peaks):
        return None
    left, middle, right = relation[best - 1:best + 2]
    curvature = 2 * (left - 2 * middle + right)
    lag = best + ((left - right) / curvature if curvature else 0)
    return round(6000 / lag)


def _infer_key(chroma):
    import numpy as np

    if float(np.sum(chroma)) <= 1e-8 or not np.std(chroma):
        return None
    profile = (chroma - np.mean(chroma)) / np.linalg.norm(chroma - np.mean(chroma))
    templates = {
        "major": (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88),
        "minor": (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17),
    }
    scores = []
    for scale, weights in templates.items():
        centered = weights - np.mean(weights)
        centered /= np.linalg.norm(centered)
        scores.extend((float(profile @ np.roll(centered, note)), note, scale) for note in range(12))
    scores.sort(reverse=True)
    best, note, scale = scores[0]
    if best < .74 or best - scores[1][0] < .09:
        return None
    return f"{ROOT_NAMES[note]} {scale}"


def _metadata(source, stop, *, wants_tempo, wants_key, offset=0, window_seconds=36, beat_grid=None):
    """Estimate periodic rhythm and key from a bounded audio window."""
    import numpy as np
    import soundfile as sf

    if not (wants_tempo or wants_key):
        return None, None
    from scipy.signal import resample_poly

    with sf.SoundFile(source) as reader:
        frames = min(reader.frames - offset, window_seconds * RATE)
        if frames < 8 * RATE:
            return None, None
        reader.seek(offset)
        block = reader.read(frames, dtype="float32", always_2d=True)
        mono = block.mean(axis=1)
        # An out-of-phase stereo upload can disappear when summed to mono.
        powers = np.mean(block ** 2, axis=0)
        if np.mean(mono ** 2) < .05 * powers.max():
            mono = block[:, int(powers.argmax())]
        # Dropping three samples in four aliases cymbals and sibilants into
        # the range used for pitch and onset detection.
        audio = resample_poly(mono, 1, 4)
    hop, length = 120, 1024
    window = np.hanning(length)
    slices = np.lib.stride_tricks.sliding_window_view(audio, length)[::hop]
    hz = np.fft.rfftfreq(length, 1 / 12000)
    usable = (hz >= 90) & (hz <= 3600)
    selected = hz[usable]
    onsets = []
    chroma = np.zeros(12)
    prior = np.zeros(len(selected))
    for start in range(0, len(slices), 128):
        _check_cancel(stop)
        spectra = np.abs(np.fft.rfft(slices[start:start + 128] * window, axis=1))[:, usable]
        if wants_tempo:
            logged = np.log1p(spectra)
            rises = np.diff(logged, axis=0, prepend=prior[None, :])
            onsets.extend(np.maximum(0, rises).mean(axis=1))
            prior = logged[-1]
        if wants_key:
            # Refine peak frequencies within each FFT bin. At 110 Hz a single
            # 11.7 Hz bin spans almost two semitones.
            core = spectra[:, 1:-1]
            rows, bins = np.nonzero((core > spectra[:, :-2]) & (core >= spectra[:, 2:])
                                   & (core > .005 * core.max(axis=1, keepdims=True)))
            bins += 1
            peak = spectra[rows, bins]
            left, center, right = (np.log(np.maximum(spectra[rows, bins + i], 1e-12)) for i in (-1, 0, 1))
            delta = .5 * (right - left) / np.maximum(2 * center - left - right, 1e-9)
            notes = selected[bins] + delta.clip(-.5, .5) * hz[1]
            pitches = np.rint(69 + 12 * np.log2(notes / 440)).astype(int) % 12
            chroma += np.bincount(pitches, weights=peak, minlength=12)
    tempo = None
    if wants_tempo and len(onsets) >= 1200:
        envelope = np.asarray(onsets)[10:]
        left, right = (_infer_tempo(part) for part in np.array_split(envelope, 2))
        if left and right and abs(left - right) <= 3:
            tempo = round((left + right) / 2)
    if beat_grid and onsets:
        grid_bpm = beat_grid["bpm"]
        envelope = np.asarray(onsets)[10:]
        magnitude = float(envelope.sum())
        if magnitude > .001:
            phase = np.sum(envelope * np.exp(2j * np.pi * grid_bpm * (np.arange(10, len(onsets)) * .01) / 60))
            if abs(phase) / magnitude >= .16:
                beat_grid["phase"] = float(np.angle(phase))
                beat_grid["confidence"] = float(abs(phase) / magnitude)
    return tempo, _infer_key(chroma) if wants_key else None


def _track_metadata(source, requested, stop, *, infer=True):
    tempo, scale = requested.get("bpm"), requested.get("keyscale")
    if infer:
        estimated_bpm, estimated_key = _metadata(source, stop, wants_tempo=not tempo, wants_key=not scale)
        return tempo or estimated_bpm, scale or estimated_key
    return tempo, scale


def _primary_metadata(source, recipe, stop):
    extracted = (recipe.get("conditioning_receipt") or {}).get("reference_metadata", {})
    primary = recipe["sources"][0]
    hints = {"bpm": primary.get("bpm") or extracted.get("bpm"),
             "keyscale": primary.get("keyscale") or extracted.get("key_scale")}
    return _track_metadata(source, hints, stop)


def _semitones(source, target):
    if not source or not target:
        return 0

    def tonic(value):
        note, scale = value.split()
        root = KEY_ROOTS[note[0]] + note.count("#") - note.count("b")
        # A major key and its relative minor share the same pitch classes.
        return root + (3 if scale == "minor" else 0)

    return (tonic(target) - tonic(source) + 6) % 12 - 6


def _fractional_source_mix(tracks, target, frames, stop):
    import numpy as np
    import soundfile as sf

    with ExitStack() as opened:
        readers = [(opened.enter_context(sf.SoundFile(path)), offset, gain) for path, offset, gain in tracks]
        output = opened.enter_context(sf.SoundFile(target, "w", RATE, 2, subtype="FLOAT"))
        for start in range(0, frames, BLOCK):
            _check_cancel(stop)
            count = min(BLOCK, frames - start)
            blended = np.zeros((count, 2), dtype=np.float32)
            for track, offset, gain in readers:
                out_start = max(start, offset)
                out_end = min(start + count, track.frames + offset)
                if out_start < out_end:
                    track.seek(out_start - offset)
                    segment = track.read(out_end - out_start, dtype="float32", always_2d=True)
                    # Taper only interior joins. Entire vocal/backing stems
                    # stay sample aligned, with their original outer edges.
                    fade = min(RATE // 200, track.frames // 2)
                    if fade and offset > 0 and out_start < offset + fade:
                        n = min(out_end, offset + fade) - out_start
                        segment[:n] *= (np.arange(out_start - offset, out_start - offset + n) / fade)[:, None]
                    last = track.frames + offset
                    if fade and last < frames and out_end > last - fade:
                        n = out_end - max(out_start, last - fade)
                        segment[-n:] *= (np.arange(last - out_end + n - 1, last - out_end - 1, -1) / fade)[:, None]
                    blended[out_start - start:out_end - start] += segment * gain
            output.write(blended)


def _audio_digest(path, stop):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            _check_cancel(stop)
            digest.update(block)
    return digest.hexdigest()


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _read_checkpoint(path, sidecar, key, frames, stop):
    if not path.is_file() or not sidecar.is_file():
        return None
    try:
        if sidecar.stat().st_size > 16384:
            return None
        receipt = json.loads(sidecar.read_text(encoding="utf-8"))
        if not isinstance(receipt, dict) or receipt.get("fingerprint") != key:
            return None
        info = _info(path)
        expected = frames if frames is not None else receipt.get("frames")
        if (info.frames, info.samplerate, info.channels) != (expected, RATE, 2):
            return None
        if receipt.get("encoding", info.subtype) != info.subtype:
            return None
        if _audio_digest(path, stop) != receipt.get("output_sha256"):
            return None
        return receipt
    except InterruptedError:
        raise
    except (OSError, ValueError, RuntimeError):
        return None


def _save_checkpoint(app, artifact, destination, sidecar, work, stop, key, details=None):
    info = _info(artifact)
    receipt = {"fingerprint": key, "output_sha256": _audio_digest(artifact, stop),
               "frames": info.frames, "encoding": info.subtype}
    if details is not None:
        receipt["details"] = details
    temporary = work / sidecar.name
    temporary.write_text(json.dumps(receipt, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    app._preserve(artifact, destination)
    app._preserve(temporary, sidecar)


def _pad_ace_source(source, target, padding, stop):
    """Finish the last VAE frame without changing the user-facing guide."""
    import numpy as np
    import soundfile as sf

    with sf.SoundFile(source) as reader, sf.SoundFile(target, "w", RATE, 2, subtype=reader.subtype) as writer:
        _copy_frames(reader, writer, reader.frames, stop)
        writer.write(np.zeros((padding, 2), dtype="int16"))
    return target


def _ace_window_end(samples):
    samples += (-samples) % ACE_HOP
    # The upstream mask floors seconds * 48000 / 1920. A float just below
    # an exact boundary would exclude an entire 40 ms frame.
    seconds = samples / RATE
    return nextafter(seconds, inf) if seconds * RATE < samples else seconds


def _native(app, source, recipe, work, report, stop, recovery, start, end, *, clocks=None):
    """Resumable renders are bound to the exact source, conditioning and model."""
    source_info = _info(source)
    frames = round(source_info.frames * RATE / source_info.samplerate)
    official = recipe.get("ace_version") == "0.1.8"
    # The tiled encoder rounds the latent count, so a partial frame can
    # otherwise lose audio at the end of a cover, guide or final edit.
    padding = (-frames) % ACE_HOP if official else 0
    recipe = {**recipe, "duration": _ace_window_end(frames) if official else frames / RATE}
    metadata = {field: recipe[field] for field in ("bpm", "keyscale", "timesignature", "seed", "steps")
                if recipe.get(field) is not None}
    metadata["duration"] = frames / RATE
    if official:
        metadata["clocks"] = {"source_seconds": frames / RATE, "output_seconds": frames / RATE,
                              **(clocks or {}), "inference_seconds": (frames + padding) / RATE}
    formats = metadata["audio_formats"] = {"conditioned_source": source_info.subtype}
    style = recipe.get("style_reference_audio")
    if style:
        formats["style_reference"] = _info(style).subtype
    if recovery:
        from .music_transform_inference import _request

        if callable(getattr(app.engines, "validate_music_profile", None)):
            selected = app.engines.validate_music_profile(recipe, task=recipe["kind"])
            request, _ = _request(recipe, selected)
            identity = {name: selected.get(name) for name in (
                "device", "runner", "weights_sha256", "support_weights", "runner_assets",
            )}
        else:
            request = {name: recipe.get(name) for name in ("kind", "cover_mode", "accompaniment_mode", "prompt", "lyrics",
                       "seed", "steps", "guidance_scale", "solver", "music_profile", "device", "duration", "instrumental",
                       "bpm", "keyscale", "timesignature", "strength", "start_time", "end_time", "timing_cues",
                       "accompaniment_tracks", "language", *conditioning.TUNING, *MORPH_CONTROLS)}
            identity = None
        inputs = {"version": 1, "source": _audio_digest(source, stop), "request": request, "model": identity,
                  "style": _audio_digest(style, stop) if style else None}
        if recipe.get("ace_version"):
            inputs.update(ace_version=recipe["ace_version"], strength=recipe.get("strength"))
        key = _fingerprint(inputs)
        saved = recovery / "transform-generated.wav"
        sidecar = recovery / "transform-details.json"
        restored = _read_checkpoint(saved, sidecar, key, frames, stop)
        if restored is not None:
            details = restored.get("details")
            metadata.update(_native_receipt(details))
            if official and isinstance(details, dict) and isinstance(details.get("clocks"), dict):
                prior = details["clocks"]
                for name in ("inference_seconds", "cropped_seconds", "padded_seconds"):
                    if type(prior.get(name)) in (float, int) and 0 <= prior[name] <= MAX_INPUT_SECONDS:
                        metadata["clocks"][name] = prior[name]
            prior_formats = details.get("audio_formats") if isinstance(details, dict) else None
            if isinstance(prior_formats, dict):
                formats.update({stage: prior_formats[stage] for stage in ("renderer", "validated")
                                if prior_formats.get(stage) in ("FLOAT", "PCM_16", "PCM_24")})
            formats["checkpoint"] = _info(saved).subtype
            report("Generating music", end, "Using the saved performance.", checkpoint="generated", transform_details=metadata)
            return saved
    raw = work / "transform-native.wav"
    fixed = work / "transform-exact.wav"
    if padding:
        source = _pad_ace_source(source, work / "transform-aligned.wav", padding, stop)
    observed = app.engines.transform_music(source, raw, recipe, work, _meter(report, start, end), stop)
    metadata.update(_native_receipt(observed))
    _check_cancel(stop)
    if isinstance(observed, dict) and observed.get("runner_encoding") == "FLOAT":
        formats["renderer"] = "FLOAT"
    decoded = _info(raw)
    formats["validated"] = decoded.subtype
    # Accept the exact upstream minimum for short clips. Do not increase
    # the tolerance for any other unexpected length or truncated output.
    minimum_batch = official and frames < ACE_MIN_SAMPLES and decoded.frames == ACE_MIN_SAMPLES
    tolerance = ACE_MIN_SAMPLES - frames if minimum_batch else RATE // 5
    _peak_export(raw, fixed, frames, stop, tolerance=tolerance)
    if official:
        metadata["clocks"].update(inference_seconds=decoded.frames / RATE,
                                  cropped_seconds=max(0, decoded.frames - frames) / RATE,
                                  padded_seconds=max(0, frames - decoded.frames) / RATE)
    formats["checkpoint"] = _info(fixed).subtype
    if recovery:
        _save_checkpoint(app, fixed, saved, sidecar, work, stop, key, metadata)
    report("Generating music", end, "Generated performance is ready.",
           checkpoint="generated" if recovery else None, transform_details=metadata)
    return fixed


def _native_receipt(value):
    if not isinstance(value, dict):
        return {}
    result = {}
    if value.get("method") in ("cover", "cover-nofsq", "repaint", "complete", "instrumental_guide"):
        result["method"] = value["method"]
    if value.get("device") in ("cpu", "vulkan", "cuda"):
        result["device"] = value["device"]
    for key in ("profile", "solver", "requested_solver", "actual_device", "planner_device", "runner", "ace_version", "revision", "style_reference", "weights_sha256"):
        if isinstance(value.get(key), str) and len(value[key]) <= 100:
            result[key] = value[key]
    for key in ("steps", "effective_steps", "guidance_scale", "effective_guidance", "requested_guidance"):
        candidate = value.get(key)
        if type(candidate) in (int, float) and isfinite(candidate) and 0 < candidate <= 100:
            result[key] = candidate
    if type(value.get("effective_source_strength")) in (float, int) and 0 <= value["effective_source_strength"] <= 1:
        result["effective_source_strength"] = value["effective_source_strength"]
    if isinstance(value.get("controls"), dict):
        allowed = conditioning.TUNING | MORPH_CONTROLS | {"retake_seed"}
        result["controls"] = {key: item for key, item in value["controls"].items()
                              if key in allowed and not key.startswith("flow_edit_source_")}
    if isinstance(value.get("accompaniment_tracks"), list):
        from .music_transform_inference import accompaniment_tracks

        result["accompaniment_tracks"] = accompaniment_tracks("", value["accompaniment_tracks"])
    return result


def _meter(report, start, end):
    def progress(stage, percent, detail, **updates):
        adjusted = None if percent is None else round(start + (end - start) * min(100, max(0, percent)) / 100)
        report(stage, adjusted, detail, **updates)

    return progress


def _blend_guide(app, recipe, paths, work, guide, report, stop, *, reference_only=False, gain=1):
    source_options = recipe["sources"]
    limit = MAX_STYLE_REFERENCE_SECONDS if reference_only else _render_limit(recipe)
    minimum_references = 1 if reference_only else 2
    active = [(index, path, track) for index, (path, track) in enumerate(zip(paths, source_options)) if track["weight"]]
    sources = []
    hints = []
    for index, path, track in active:
        canonical = _shape(app, path, work / f"reference-{index}.wav", stop)
        sources.append((index, canonical, track))
        hints.append(_track_metadata(canonical, track, stop, infer=recipe["auto_align"]))
    bpm = recipe["bpm"] or next((tempo for tempo, _ in hints if tempo), None)
    key = recipe["keyscale"] or next((scale for _, scale in hints if scale), None)
    aligned = []
    first_beat = None
    details = {}
    for (index, path, track), (tempo, scale) in zip(sources, hints):
        ratio = bpm / tempo if bpm and tempo else 1
        if not .5 <= ratio <= 2:
            if recipe["bpm"] and track.get("bpm"):
                raise ValueError("A reference would need to move more than twice as fast or slow. Choose closer tempos.")
            ratio = 1
        offset = round(track.get("offset", 0) * RATE)
        nudge = 0
        required = min(MAX_INPUT_SECONDS * RATE, limit * RATE - offset)
        if required < RATE // 4:
            continue
        shift = _semitones(scale, key)
        actual = _clock(path)
        adjusted = _shape(app, path, work / f"aligned-{index}.wav", stop, shift=shift, tempo=ratio,
                          frames=min(required, round(actual / ratio)) if shift or ratio != 1 or actual > required else None)
        clock = _clock(adjusted)
        if clock + offset <= 0:
            continue
        source = adjusted
        if recipe["auto_align"] and bpm and not offset and clock >= 8 * RATE:
            # Matching BPM alone can leave two kicks a half-beat apart.
            # Keep explicit offsets untouched and avoid snapping rubato audio.
            grid = {"bpm": bpm}
            _metadata(source, stop, wants_tempo=True, wants_key=False, beat_grid=grid)
            if grid.get("confidence", 0) >= .35:
                if first_beat is None:
                    first_beat = grid["phase"]
                else:
                    phase = (first_beat - grid["phase"] + pi) % tau - pi
                    nudge = round(60 * RATE * phase / (tau * bpm))
                    if abs(nudge) < RATE // 100:
                        nudge = 0
                    offset += nudge
        if clock - max(0, -offset) < RATE // 4:
            continue
        _, typical, loudest = _levels(source, stop)
        if recipe["normalize_inputs"]:
            # Apply one bounded gain to active passages, not compression.
            usual = max(typical, loudest * .20)
            balance = max(.25, min(4.0, .10 / usual))
        else:
            balance = 1
        aligned.append((source, offset, balance, track["weight"]))
        details[source] = {"reference": index + 1, "source_bpm": tempo, "source_key": scale,
                           "tempo_ratio": round(ratio, 4), "pitch_semitones": shift,
                           "offset_seconds": offset / RATE, "beat_adjustment_ms": round(1000 * nudge / RATE, 2),
                           "weight": track["weight"]}
    if len(aligned) < minimum_references:
        raise conditioning.ConditioningError("reference_audio_missing", "Adjust the reference offsets so the required tracks can be heard.")
    # The duration reported by conditioning describes the first source.
    # It must not cut off longer references or a manually delayed entrance.
    locks = (recipe.get("conditioning_receipt") or {}).get("provenance", {})
    explicit_length = None if reference_only or locks.get("duration_seconds") == "reference" else recipe.get("duration")
    frames = round(explicit_length * RATE) if explicit_length else min(limit * RATE, max(
        RATE // 4 if reference_only else MIN_SECONDS * RATE, *(_clock(path) + offset for path, offset, _, _ in aligned)))
    active = [(path, offset, balance, weight) for path, offset, balance, weight in aligned
              if min(frames, _clock(path) + offset) - max(0, offset) >= RATE // 4]
    if len(active) < minimum_references:
        raise conditioning.ConditioningError("reference_audio_missing", "Adjust the reference offsets so the required tracks can be heard before the render ends.")
    total = sum(weight for _, _, _, weight in active)
    if reference_only and len(active) == 1:
        gain *= active[0][3]
    weights = [(path, offset, gain * balance * weight / total) for path, offset, balance, weight in active]
    blended = work / "reference-blend-float.wav"
    trace = [{**details[path], "applied_gain_db": round(20 * log10(max(level, 1e-6)), 2)}
             for path, _, level in weights]
    report("Aligning references", 18, "Blending weighted references on a shared audio timeline.",
           transform_details={"reference_alignment": trace})
    _fractional_source_mix(weights, blended, frames, stop)
    _peak_export(blended, guide, frames, stop)
    return bpm, key


def _mashup(app, recipe, paths, work, out, report, stop, recovery):
    guide = out / "mashup-guide.wav"
    bpm, key = _blend_guide(app, recipe, paths, work, guide, report, stop)
    generated = _native(app, guide, {**recipe, "bpm": bpm, "keyscale": key}, work, report, stop, recovery, 22, 92)
    app._export_music(generated, out / "mix.wav", stop, _clock(generated), lambda: None)
    return ["mix.wav", guide.name]


def _cover(app, recipe, source, length, work, out, report, stop, recovery):
    basis_bpm, basis_key = _primary_metadata(source, recipe, stop)
    target_bpm = recipe["bpm"]
    frames = _cover_clock(recipe, length, basis_bpm)
    ratio = length / frames
    clocks = {"source_seconds": length / RATE, "inference_seconds": frames / RATE, "output_seconds": frames / RATE}
    report("Preparing audio", 9, "The cover timeline is ready.", transform_details={"clocks": clocks})
    shift = _semitones(basis_key, recipe["keyscale"])
    guide = _shape(app, source, work / "cover-guide.wav", stop,
                   frames=frames if shift or ratio != 1 else None, tempo=ratio, shift=shift)
    locks = (recipe.get("conditioning_receipt") or {}).get("provenance", {})
    if not target_bpm or locks.get("bpm") == "reference":
        # A duration override has changed the tempo in the actual guide.
        # Conditioning on the pre-stretch estimate would contradict it.
        target_bpm = round(basis_bpm * ratio) if basis_bpm and 30 <= basis_bpm * ratio <= 300 else None
    generated = _native(app, guide, {**recipe, "bpm": target_bpm, "keyscale": recipe["keyscale"] or basis_key},
                        work, report, stop, recovery, 12, 92, clocks=clocks)
    app._export_music(generated, out / "mix.wav", stop, _clock(generated), lambda: None)
    return ["mix.wav"]


def _stitch(source, generated, target, start, end, context_from, strength, fade, stop):
    import numpy as np
    import soundfile as sf

    with sf.SoundFile(source) as original, sf.SoundFile(generated) as change:
        length = original.frames
        left = fade if start else 0
        right = fade if end < length else 0
        fades = min(fade, (end - start) // 2)
        curve = (1 - np.cos(np.linspace(0, np.pi, fades))) / 2
        subtype = original.subtype if original.subtype in PCM_DTYPES else "PCM_24"
        with sf.SoundFile(target, "w", RATE, 2, subtype=subtype) as output:
            _copy_frames(original, output, start, stop)
            change.seek(start - context_from)
            for offset in range(0, end - start, BLOCK):
                _check_cancel(stop)
                count = min(BLOCK, end - start - offset)
                base = original.read(count, dtype="float64", always_2d=True)
                modified = change.read(count, dtype="float64", always_2d=True)
                if len(base) != count or len(modified) != count:
                    raise RuntimeError("The repaired section did not cover the requested range.")
                profile = np.full(count, strength, dtype=np.float64)
                if left and offset < fades:
                    apply = min(count, fades - offset)
                    profile[:apply] *= curve[offset:offset + apply]
                if right and offset + count > end - start - fades:
                    curve_from = max(0, offset - (end - start - fades))
                    apply = min(count, offset + count - (end - start - fades))
                    profile[-apply:] *= curve[::-1][curve_from:curve_from + apply]
                output.write(base + (modified - base) * profile[:, None])
            _copy_frames(original, output, length - end, stop)


def _repaint(app, recipe, source, length, work, out, report, stop, recovery):
    start, end, before, after = _repaint_window(recipe, length)
    guide = work / "repaint-context.wav"
    original = out / "repaint-original.wav"
    final = out / "mix.wav"
    app._preserve(source, original)
    if recipe["strength"] == 0:
        app._preserve(source, final)
        return ["mix.wav", original.name]
    clocks = {"source_seconds": length / RATE, "inference_seconds": (after - before) / RATE,
              "output_seconds": length / RATE, "edit_start": start / RATE, "edit_end": end / RATE}
    report("Preparing audio", 9, "The edit window and its context are ready.", transform_details={"clocks": clocks})
    _write_slice(source, guide, before, after, stop)
    # The native mask floors both boundaries to 25 Hz. Include every frame
    # intersecting the selection, then stitch only the exact requested samples.
    mask_end = _ace_window_end(end - before) if recipe.get("ace_version") == "0.1.8" else (end - before) / RATE
    generated = _native(app, guide, {**recipe, "start_time": (start - before) / RATE, "end_time": mask_end},
                        work, report, stop, recovery, 12, 92, clocks=clocks)
    report("Stitching the edit", 94, "Blending the edit into the original at its boundaries.")
    # v0.1.8 controls edit strength during inference. Mixing the old take
    # into every sample afterwards leaves ghost lyrics in the replacement.
    # Its waveform ramps are outside the mask, so apply our own fades inside.
    wet = 1.0 if recipe.get("ace_version") == "0.1.8" else recipe["strength"]
    _stitch(source, generated, final, start, end, before, wet, round(recipe["crossfade"] * RATE), stop)
    return ["mix.wav", original.name]


def _separation_key(app, source, stop):
    resolve = getattr(app.engines, "stage_identity", None)
    identity = resolve(SEPARATION_ENGINE, {}) if resolve else ROFORMER_MODEL.sha256
    return _fingerprint({"version": 3, "source": _audio_digest(source, stop), "model": identity})


def _aligned_stem(app, stem, target, frames, stop):
    """Convert a separator result to the common clock without clipping float peaks."""
    info = _info(stem)
    if abs(_clock(stem) - frames) > RATE // 100:
        raise RuntimeError("The separated audio is out of sync with the song. Retry separation.")
    if _canonical(info) and info.frames == frames:
        _levels(stem, stop)
        return stem
    # The separator returns float vocals at 44.1 kHz. Resampling them
    # straight to fixed-point PCM clips any peaks above full scale.
    floating = stem
    if info.samplerate != RATE or info.channels != 2:
        floating = target.with_suffix(".float.wav")
        app._media(["-protocol_whitelist", "file,pipe", "-i", stem, "-map", "0:a:0", "-vn", "-sn", "-dn",
                    "-ar", str(RATE), "-ac", "2", "-c:a", "pcm_f32le", floating], stop,
                   "The separated audio could not be matched to the song.")
    _peak_export(floating, target, frames, stop, tolerance=RATE // 100)
    if floating != stem:
        floating.unlink()
    return target


def _mean_energy(path, stop):
    import numpy as np
    import soundfile as sf

    with sf.SoundFile(path) as audio:
        count = audio.frames * audio.channels
        energy = 0.0
        for block in audio.blocks(blocksize=BLOCK, dtype="float32", always_2d=True):
            _check_cancel(stop)
            energy += float(np.sum(np.square(block), dtype=np.float64))
    return energy / max(count, 1)


def _retained_guide(backing, guide, frames, stop):
    import numpy as np
    import soundfile as sf

    # A linear projection measures this exact guide's correlated waveform in the
    # backing. It is not a general detector for other generated voices.
    with sf.SoundFile(backing) as bed, sf.SoundFile(guide) as dry:
        gain = []
        for position in range(0, frames, 2 * RATE):
            _check_cancel(stop)
            a = bed.read(2 * RATE, dtype="float32", always_2d=True)
            b = dry.read(len(a), dtype="float32", always_2d=True)
            if len(a) != len(b):
                return None
            power = float(np.sum(b * b, dtype=np.float64))
            if power > len(b) * .00005:
                gain.append(abs(float(np.sum(a * b, dtype=np.float64))) / power)
        return round(20 * log10(max(1e-6, float(np.percentile(gain, 90)))), 1) if gain else None


def _accompaniment_quality(backing, frames, bpm, key, stop, *, guide=None, generated=None, removed=None):
    """Record measured properties without accepting/rejecting musical matches by estimates."""
    detected_bpm, detected_key = _metadata(backing, stop, wants_tempo=True, wants_key=True)
    tempo_error = min(abs(detected_bpm * factor - bpm) for factor in (.5, 1, 2)) if detected_bpm and bpm else None
    result = {"duration_matches": _clock(backing) == frames,
              "reference_bpm": bpm, "backing_bpm_estimate": detected_bpm,
              "tempo_difference_bpm": round(tempo_error, 1) if tempo_error is not None else None,
              "reference_key": key, "backing_key_estimate": detected_key}
    if guide:
        result["retained_guide_db"] = _retained_guide(backing, guide, frames, stop)
        if frames >= 18 * RATE:
            sections = result["sections"] = []
            width = 18 * RATE
            offsets = sorted({0, (frames - width) // 2, frames - width})
            for offset in offsets:
                dry_grid, music_grid = {"bpm": bpm} if bpm else None, {"bpm": bpm} if bpm else None
                kwargs = {"offset": offset, "window_seconds": 18, "wants_tempo": True, "wants_key": True}
                guide_bpm, guide_key = _metadata(guide, stop, beat_grid=dry_grid, **kwargs)
                backing_bpm, backing_key = _metadata(backing, stop, beat_grid=music_grid, **kwargs)
                section = {"start": round(offset / RATE, 2), "end": round((offset + width) / RATE, 2),
                           "guide_bpm": guide_bpm, "guide_key": guide_key,
                           "backing_bpm": backing_bpm, "backing_key": backing_key}
                if dry_grid and "phase" in dry_grid and "phase" in music_grid:
                    distance = (music_grid["phase"] - dry_grid["phase"] + pi) % tau - pi
                    section["beat_offset_ms"] = round(60000 * distance / (tau * bpm))
                sections.append(section)
    if generated and removed:
        before = max(1e-12, _mean_energy(generated, stop))
        vocal = max(1e-12, _mean_energy(removed, stop))
        ratio = log10(vocal / before) * 10
        if isfinite(ratio):
            result["removed_vocal_energy_db"] = round(ratio, 1)
    return result


def _accompaniment(app, recipe, source, length, work, out, report, stop, recovery, linked_vocal=None):
    saved = recovery / "transform-vocal.wav" if recovery else None
    vocal = source
    if linked_vocal and _clock(linked_vocal) == length:
        vocal = _aligned_stem(app, linked_vocal, work / "linked-vocal.wav", length, stop)
        report("Preparing the vocal guide", 29, "Reusing the aligned vocal from the selected render.")
    elif recipe["extract_vocals"]:
        if saved:
            vocal_sidecar = recovery / "transform-vocal.json"
            vocal_key = _separation_key(app, source, stop)
        if saved and _read_checkpoint(saved, vocal_sidecar, vocal_key, length, stop):
            vocal = saved
            report("Isolating the input vocal", 29, "Using the saved vocal guide.", checkpoint="separated")
        else:
            report("Isolating the input vocal", 8, "Removing the original accompaniment from the vocal guide.")
            isolated, _ = app.engines.separate(source, work / "input-stems", _meter(report, 8, 29), stop)
            report("Preparing the vocal guide", 29, "Matching the isolated voice to the original timeline.")
            vocal = _aligned_stem(app, isolated, work / "aligned-vocal.wav", length, stop)
            if saved:
                _save_checkpoint(app, vocal, saved, vocal_sidecar, work, stop, vocal_key)
                report("Isolating the input vocal", 29, "Vocal guide saved.", checkpoint="separated")
    # The full arrangement retains the beat and chord information. Only
    # the isolated vocal goes into the generator to avoid style leakage.
    bpm, key = _primary_metadata(source, recipe, stop)
    bpm, key = recipe["bpm"] or bpm, recipe["keyscale"] or key
    generated = _native(app, vocal, {**recipe, "bpm": bpm, "keyscale": key},
                        work, report, stop, recovery, 31, 71)
    backing = out / "backing.wav"
    clean_backing = recipe.get("backing_cleanup_applied", True)
    saved_backing = recovery / "transform-backing.wav" if recovery and clean_backing else None
    restored = None
    if saved_backing:
        backing_sidecar = recovery / "transform-backing.json"
        backing_key = _separation_key(app, generated, stop)
        restored = _read_checkpoint(saved_backing, backing_sidecar, backing_key, length, stop)
    if not clean_backing:
        report("Preparing the backing stem", 90, "Using the generated instrumental backing.")
        # _native has already validated peak, format and exact length.
        app._preserve(generated, backing)
        quality = _accompaniment_quality(backing, length, bpm, key, stop, guide=vocal)
        report("Extracting accompaniment", 93, "Accompaniment stem ready.",
               transform_details={"accompaniment_quality": quality})
    elif restored:
        app._preserve(saved_backing, backing)
        quality = restored.get("details") or {}
        if "retained_guide_db" not in quality:
            quality = _accompaniment_quality(backing, length, bpm, key, stop, guide=vocal)
        report("Extracting accompaniment", 93, "Using the saved backing stem.", checkpoint="backing",
               transform_details={"accompaniment_quality": quality})
    else:
        # Even with instrumental conditioning, some renders contain a synthesized
        # singer. Keep only the separated accompaniment before matching the clock.
        report("Extracting accompaniment", 72, "Separating the backing from any generated vocals.")
        removed_vocal, music = app.engines.separate(generated, work / "generated-stems", _meter(report, 72, 92), stop)
        report("Preparing the backing stem", 92, "Matching its length to the vocal and checking audio peaks.")
        normalized = _aligned_stem(app, music, backing, length, stop)
        if normalized != backing:
            _peak_export(normalized, backing, length, stop)
        quality = _accompaniment_quality(backing, length, bpm, key, stop, guide=vocal,
                                         generated=generated, removed=removed_vocal)
        if saved_backing:
            _save_checkpoint(app, backing, saved_backing, backing_sidecar, work, stop, backing_key, quality)
        report("Extracting accompaniment", 93, "Accompaniment stem ready.", checkpoint="backing" if saved_backing else None,
               transform_details={"accompaniment_quality": quality})
    if recipe["output_mode"] == "backing":
        return [backing.name]
    app._preserve(vocal, out / "vocals.wav")
    floating_mix = work / "transform-mix.wav"
    report("Mixing the soundtrack", 95, "Balancing the original voice and backing.")
    _fractional_source_mix([(vocal, 0, 10 ** (recipe["vocal_gain"] / 20)),
                            (backing, 0, 10 ** (recipe["backing_gain"] / 20))],
                           floating_mix, length, stop)
    _peak_export(floating_mix, out / "mix.wav", length, stop)
    return ["mix.wav", backing.name, "vocals.wav"]


def render_transform(app, recipe, paths, work, report, stop, *, recovery=None, linked_vocal=None):
    """Return relative published filenames; inputs and checkpoints remain immutable."""
    lengths = validate_sources(recipe, paths)
    _check_cancel(stop)
    out = work / "out"
    out.mkdir(parents=True, exist_ok=True)
    report("Preparing audio", 4, "Checking reference audio and its timeline.")
    kind = recipe["kind"]
    paths = conditioning.reference_paths(app, recipe["sources"], paths, work, stop)
    if kind == "mashup":
        return _mashup(app, recipe, paths, work, out, report, stop, recovery)
    recipe = {**recipe, "strength": recipe["strength"] * recipe["sources"][0]["weight"]}
    if len(paths) == 2 and recipe["sources"][1]["weight"]:
        style = _shape(app, paths[1], work / "style-reference.wav", stop)
        if _clock(style) > MAX_STYLE_REFERENCE_SECONDS * RATE:
            trimmed = work / "style-reference-crop.wav"
            _write_slice(style, trimmed, 0, MAX_STYLE_REFERENCE_SECONDS * RATE, stop)
            style = trimmed
        _levels(style, stop)
        recipe["style_reference_audio"] = style
    source = _shape(app, paths[0], work / "music-transform-source.wav", stop)
    _levels(source, stop)
    length = _clock(source)
    if abs(length - lengths[0]) > 1:
        raise RuntimeError("The source duration changed while preparing the audio.")
    if kind == "cover":
        return _cover(app, recipe, source, length, work, out, report, stop, recovery)
    if kind == "repaint":
        return _repaint(app, recipe, source, length, work, out, report, stop, recovery)
    return _accompaniment(app, recipe, source, length, work, out, report, stop, recovery, linked_vocal)


def render_style_reference(app, receipt, references, paths, work, report, stop, *, recovery=None, spec=None):
    """Generate from a weighted style guide using the runner's single source input."""
    out = work / "out"
    out.mkdir(parents=True, exist_ok=True)
    report("Preparing audio", 4, "Preparing the style references.")
    _check_cancel(stop)
    recipe = conditioning.apply({**(spec or {}), "kind": "music"}, receipt)
    recipe.update(sources=references, normalize_inputs=True, auto_align=True, pcm_subtype="PCM_24",
                  bpm=recipe.get("bpm"), keyscale=recipe.get("keyscale"))
    seconds = recipe.get("duration", 30)
    select = getattr(app.engines, "validate_music_profile", None)
    chosen = select(recipe) if select else {}
    limit = chosen.get("max_seconds", MAX_SECONDS)
    if not MIN_SECONDS <= seconds <= limit:
        raise conditioning.ConditioningError("metadata_invalid", f"Choose a generation length between 10 and {limit} seconds.")
    guide = out / "mashup-guide.wav"
    gain = recipe.get("strength", 1.0)
    if gain > 0:
        prepared = conditioning.reference_paths(app, references, paths, work, stop)
        bpm, key = _blend_guide(app, recipe, prepared, work, guide, report, stop, reference_only=True, gain=gain)
        recipe.update(bpm=bpm, keyscale=key, reference_audio=guide)
    target = work / "generated.wav"
    saved = recovery / target.name if recovery else None
    sidecar = recovery / "transform-details.json" if recovery else None
    fingerprint = getattr(app, "stage_fingerprint", None)
    identity = fingerprint("ace-step", recipe, *([guide] if guide.is_file() else [])) if recovery and fingerprint else None
    checkpoint = _read_checkpoint(saved, sidecar, identity, None, stop) if saved and identity else None
    details = {"duration": seconds, "seed": recipe["seed"], "steps": chosen.get("steps", recipe.get("steps", 8)),
               "guidance_scale": chosen.get("guidance_scale", recipe.get("guidance_scale", 1.0)),
               "method": "timbre_reference" if gain else "text"}
    if checkpoint:
        target = saved
        details.update(checkpoint.get("details") or {})
    else:
        options = ({"lyric_checkpoint": recovery / "lyrics-plan.json"}
                   if recovery and getattr(app.engines, "lyric_checkpoints", False) else {})
        render_details = app.engines.music({**recipe, "duration": seconds}, target, _meter(report, 20, 88),
                                           stop, **options)
        details.update(render_details or {})
    formats = details.setdefault("audio_formats", {})
    formats["checkpoint"] = _info(target).subtype
    native_seconds = _clock(target) / RATE
    details["clocks"] = {"inference_seconds": native_seconds, "output_seconds": seconds,
                         "padded_seconds": max(0., seconds - native_seconds)}
    if gain > 0:
        formats["style_reference"] = _info(guide).subtype
    if checkpoint:
        report("Generating music", 91, "Using the saved performance.", checkpoint="generated", transform_details=details)

    def finish():
        if saved and identity and not checkpoint:
            _save_checkpoint(app, target, saved, sidecar, work, stop, identity, details)
        report("Exporting", 94, "Preparing the WAV download.", checkpoint="generated" if saved else None,
               transform_details=details)

    mix = out / "mix.wav"
    app._export_music(target, mix, stop, round(seconds * RATE), finish)
    details["clocks"] = delivery_clocks(target, mix, stop)
    report("Exporting", 95, "WAV export checked.", transform_details=details)
    return ["mix.wav", guide.name] if guide.is_file() else ["mix.wav"]
