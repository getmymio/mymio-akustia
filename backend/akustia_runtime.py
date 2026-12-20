"""Private Akustia workspace, owned jobs, and sample-aligned audio export."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from contextlib import closing, nullcontext, suppress
from datetime import datetime, timedelta, timezone
import errno
from functools import lru_cache
import json
import logging
from math import isfinite, log10
import os
from hashlib import file_digest, sha256
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Event, Lock, Thread
import time
import unicodedata
from uuid import uuid4
import wave

from . import lyric_timing, pitch_shift, vocal_masks, vocal_split

from .adapters import (
    DEFAULT_RESTORATION, DEREVERB_ENGINE, ENHANCEMENT_ENGINE, Engines, RESTORATION_ENGINES,
    SEED_REFERENCE_MAX_SECONDS, SEPARATION_ENGINE, VOCAL_LANGUAGES, WorkerFailure,
    _checked_music, has_sung_words, worker_reason,
)
from .mastering_flow import ENGINE as MASTERING_ENGINE, PROMPTS as MASTERING_PROMPTS, mastering_preset
from .quick_video_reactive import PALETTES as VIDEO_PALETTES


logger = logging.getLogger(__name__)

STAGE_NOTICES = {
    "Vulkan could not start. Resuming on CPU.": "cpu_fallback",
    "Vulkan ran out of memory. Resuming on CPU.": "cpu_fallback",
    "Vulkan is unavailable. Retrying BS-RoFormer on CPU.": "cpu_fallback",
    "The Vulkan runner could not be installed. BS-RoFormer will use CPU.": "cpu_fallback",
    "Retrying stereo de-reverb on CPU.": "cpu_fallback",
    "Vulkan is unavailable. Vocal cleanup will use CPU.": "cpu_fallback",
    "Original audio was kept in sections without a usable restoration crossover.": "restoration_preserved",
}

RATE = 48000
PCM_SUBTYPES = ("PCM_16", "PCM_24")
WORKSPACE_PCM = "PCM_24"
WORKSPACE_CODEC = "pcm_s24le"
MAX_DURATION = 600
MAX_UPLOAD = 200 * 1024 * 1024
MAX_ACCENT_SOURCE_DURATION = 30
SPLIT_INPUTS = ("original-vocals.wav", "vocal-stage-input.wav", "vocal-stage-echo.wav", "vocal-stage-high-pass.wav",
                "vocal-stage-dereverb.wav", "vocal-stage-denoise.wav", "vocal-stage-low-pass.wav",
                "vocal-stage-restoration.wav")
LYRIC_MIX_STEMS = ("dry-vocals.wav", "vocals.wav", "original-vocals.wav", "vocal-stage-input.wav", "guide.wav")
CONVERTED_STEMS = ("dry-vocals.wav", "vocal-stage-converted.flac", "vocals.wav")
REMIX_STEMS = (*CONVERTED_STEMS, *reversed(SPLIT_INPUTS), "pitch-adjusted.wav")
MIX_RESULT_STEMS = frozenset(("mix.wav", "unmastered-mix.wav", "guide.wav", "repaint-original.wav"))
GUIDE_PROCESSING_PREVIEWS = ("vocal-stage-auto-gain.flac", "vocal-stage-gain-rider.flac", "vocal-stage-dynamics.flac")
LYRIC_STEMS = {*LYRIC_MIX_STEMS, *SPLIT_INPUTS, *GUIDE_PROCESSING_PREVIEWS,
               "pitch-adjusted.wav", "mix-pitched-vocals.wav", "vocal-stage-pre-swap-pitch.flac", "vocal-stage-converted.flac",
               *vocal_split.LABELS, *(f"replacement-{name}" for name in vocal_split.LABELS),
               *(f"{stage}-{Path(name).stem}.flac" for name in vocal_split.LABELS for stage in ("prepared", "pitched", "converted"))}
LYRIC_MIXES = frozenset(("mix.wav", "unmastered-mix.wav"))
VIDEO_AUDIO_SUFFIXES = (".mp3", ".wav", ".flac")
MIN_GENERATION_DURATION = 10
MAX_GENERATION_DURATION = 180
TRANSFORM_KINDS = frozenset(("mashup", "cover", "repaint", "vocal2bgm"))
ID = re.compile(r"[0-9a-f]{32}")
LABELS = {
    "pitch-adjusted.wav": "Pitch-adjusted vocals",
    **{f"replacement-{name}": f"Replacement {label.lower()}" for name, label in vocal_split.LABELS.items()},
    **{f"{stage}-{Path(name).stem}.flac": f"{title} · {label}" for
       stage, title in (("prepared", "Prepared"), ("pitched", "Pitch-adjusted"), ("converted", "Before finishing"))
       for name, label in vocal_split.LABELS.items()},
    **vocal_split.LABELS,
    vocal_masks.PASSTHROUGH: "Kept original vocals",
    "vocal-stage-input.wav": "Guide before processing",
    "vocal-stage-echo.wav": "After repeat-echo cleanup",
    "vocal-stage-high-pass.wav": "After 95 Hz high-pass",
    "vocal-stage-dereverb.wav": "After stereo de-reverb",
    "vocal-stage-denoise.wav": "After noise reduction",
    "vocal-stage-low-pass.wav": "After 17 kHz low-pass",
    "vocal-stage-restoration.wav": "After restoration",
    "vocal-stage-auto-gain.flac": "After loudness matching",
    "vocal-stage-gain-rider.flac": "After gain riding",
    "vocal-stage-dynamics.flac": "Ready for conversion",
    "vocal-stage-pre-swap-pitch.flac": "After pitch adjustment, before voice replacement",
    "vocal-stage-converted.flac": "Before finishing",
    "quick-video.mp4": "Quick Video",
    "lyrics-timing.json": "Lyric timings",
    "lyrics.lrc": "LRC lyrics",
    "lyric-timestamps.json": "Lyric timestamp JSON",
    "mix.wav": "Full mix",
    "unmastered-mix.wav": "Before AI mix polish",
    "unmastered-backing.wav": "Backing before AI mix polish",
    "mashup-guide.wav": "Blended reference",
    "repaint-original.wav": "Before the edit",
    "vocals.wav": "Vocals",
    "backing.wav": "Instrumental backing",
    "guide.wav": "Generated singing guide",
    "original-vocals.wav": "Original vocals",
    "dry-vocals.wav": "Dry vocals before mix effects",
    "mix-pitched-vocals.wav": "After mix pitch adjustment",
}
VOCAL_RESULT_STEMS = frozenset(
    (LYRIC_STEMS - {"guide.wav"}) | set(GUIDE_PROCESSING_PREVIEWS)
    | {"vocal-stage-pre-swap-pitch.flac", "vocal-stage-converted.flac"}
    | {f"{stage}-{Path(name).stem}.flac" for name in vocal_split.LABELS
       for stage in ("prepared", "pitched", "converted")}
)


def artifact_role(name):
    if name in {"mix.wav", "unmastered-mix.wav", "repaint-original.wav", "guide.wav"}:
        return "mix"
    if name in {"backing.wav", "unmastered-backing.wav", "mashup-guide.wav"}:
        return "backing" if name != "mashup-guide.wav" else "style-reference"
    if not name.endswith((".wav", ".flac", ".mp3")):
        return "video" if name.endswith(".mp4") else "lyrics"
    if name == "dry-vocals.wav":
        return "dry-vocal"
    if name.startswith("replacement-singer"):
        return "finished-singer-vocal"
    if name.startswith("converted-singer"):
        return "converted-singer-vocal"
    if name in vocal_split.LABELS:
        return "shared-vocal" if name == "singers-shared.wav" else "singer-vocal"
    if name == vocal_masks.PASSTHROUGH:
        return "protected-vocal"
    return "vocal" if name in VOCAL_RESULT_STEMS else "audio"


@lru_cache(maxsize=64)
def _waveform(path, mtime_ns, size):
    import soundfile as sf

    peaks = []
    with sf.SoundFile(path) as stream:
        if stream.frames <= 0 or stream.samplerate <= 0:
            raise ValueError("This audio has no waveform.")
        count = min(768, stream.frames)
        for index in range(count):
            frames = (index + 1) * stream.frames // count - index * stream.frames // count
            block = stream.read(frames, dtype="float32", always_2d=True)
            if not block.size:
                raise ValueError("This audio ended before its waveform could be read.")
            peaks.append([round(float(block.min()), 4), round(float(block.max()), 4)])
        return {"duration": stream.frames / stream.samplerate, "peaks": peaks}
ENGINE_NAMES = {
    MASTERING_ENGINE: "AI mix polish",
    pitch_shift.ENGINE: "Vocal pitch",
    vocal_split.ENGINE: "Singer analysis",
    "ace-step": "Music generation",
    "ace-step-base": "Standard music and accompaniment",
    "ace-step-xl-base": "Music generation quality and completion",
    "ace-step-xl-sft": "Music generation quality",
    SEPARATION_ENGINE: "Vocal separation",
    DEREVERB_ENGINE: "Stereo de-reverb",
    ENHANCEMENT_ENGINE: "Noise reduction",
    **RESTORATION_ENGINES,
    "seed-vc": "Voice swap",
    "seed-vc-accent": "Polish accent conversion",
}
DEVICES = frozenset({"auto", "cpu", "cuda", "vulkan"})
AUDIO_FORMATS = "aac,aiff,ape,asf,au,flac,m4a,matroska,mov,mp3,mp4,ogg,wav,wavpack,webm"
VOCAL_EQ = "highpass=f=72:p=2,equalizer=f=245:t=q:w=0.9:g=-1.1"
VOCAL_COMPRESSOR = "acompressor=threshold={threshold:.5f}:ratio=1.45:attack=18:release=120:makeup=1:knee=2.5:detection=rms"
VOCAL_DEFINITION = f"{VOCAL_EQ},{VOCAL_COMPRESSOR.format(threshold=.20)}"
VOCAL_PEAK_CONTROL = "alimiter=limit=0.90:attack=5:release=65:level=false:latency=true"
MIX_EQ = {
    "subtle": (VOCAL_EQ, 0, 1.45, 18, 120),
    "light": (VOCAL_EQ + ",equalizer=f=3200:t=q:w=0.8:g=1.1", -2, 2, 12, 135),
    "aggressive": ("highpass=f=80:p=2,equalizer=f=245:t=q:w=0.9:g=-2.8,"
                   "equalizer=f=3000:t=q:w=0.8:g=2.2", -5, 3.5, 7, 150),
}
# Tail duration, decay and impulse energy for the three reverb amounts.
MIX_REVERB = {
    "subtle": (.19, .041, .075),
    "light": (.33, .080, .12),
    "spacy": (.64, .175, .18),
}
VOCAL_PROCESSING_DEFAULTS = {
    "auto_gain": False, "auto_gain_mode": "manual", "auto_gain_lufs": -18.0,
    "gain_rider": False, "gain_rider_mode": None, "rider_target_dbfs": None, "rider_range_db": 4.0,
    "dynamics": True,
}


class Cancelled(Exception):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _check(stop: Event) -> None:
    if stop.is_set():
        raise Cancelled()


def _vocal_processing_settings(values: dict | None) -> dict:
    if values is not None and (not isinstance(values, dict) or values.keys() - VOCAL_PROCESSING_DEFAULTS.keys()):
        raise ValueError("Choose supported pre-swap vocal processing settings.")
    settings = {**VOCAL_PROCESSING_DEFAULTS, **(values or {})}
    for key in ("auto_gain", "gain_rider", "dynamics"):
        if type(settings[key]) is not bool:
            raise ValueError("Choose whether to enable each pre-swap vocal processing step.")
    if (settings["auto_gain_mode"] not in ("manual", "automatic")
            or settings["gain_rider_mode"] not in (None, "manual", "automatic")):
        raise ValueError("Choose Automatic or Manual for vocal level processing.")
    for key, low, high in (("auto_gain_lufs", -36, -12), ("rider_target_dbfs", -45, -9), ("rider_range_db", 3, 6)):
        value = settings[key]
        if key == "rider_target_dbfs" and value is None:
            continue
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError("Choose a vocal processing target and range within the displayed limits.")
    if settings["gain_rider"] and settings["gain_rider_mode"] == "manual" and settings["rider_target_dbfs"] is None:
        raise ValueError("Enter a target phrase level for the manual vocal rider.")
    return settings


def _automatic_gain_modes(settings: dict) -> dict[str, bool]:
    return {name: settings[name] and settings.get(f"{name}_mode") == "automatic"
            for name in ("auto_gain", "gain_rider")}


def _frames(path: Path) -> int:
    import soundfile as sf

    try:
        audio = sf.info(path)
    except (OSError, RuntimeError) as error:
        raise ValueError("The result is not a readable WAV file.") from error
    if audio.format not in ("WAV", "WAVEX") or (audio.samplerate, audio.channels) != (RATE, 2) or audio.subtype not in PCM_SUBTYPES:
        raise ValueError("Expected a 48 kHz stereo 16-bit or 24-bit PCM WAV.")
    count = audio.frames
    if count < RATE // 20:
        raise ValueError("The audio is too short to use.")
    if count > MAX_DURATION * RATE:
        raise ValueError("The audio exceeds the 10-minute workspace limit.")
    return count


@lru_cache(maxsize=96)
def _stems_reconstruct_mix(files, gains):
    """Check the actual mix against the two contributions, including stored fader gains."""
    import numpy as np
    import soundfile as sf

    factors = tuple(10 ** (gain / 20) for gain in gains)
    with (sf.SoundFile(files[0][0]) as mix, sf.SoundFile(files[1][0]) as vocal,
          sf.SoundFile(files[2][0]) as backing):
        tolerance = 4 / (32768 if "PCM_16" in (mix.subtype, vocal.subtype, backing.subtype) else 8388608)
        for block in mix.blocks(blocksize=65536, dtype="float32", always_2d=True):
            foreground = vocal.read(len(block), dtype="float32", always_2d=True) * factors[0]
            background = backing.read(len(block), dtype="float32", always_2d=True) * factors[1]
            # Reject contributions that would themselves clip in a PCM stem even if their sum fits.
            if max(np.max(abs(foreground)), np.max(abs(background))) >= 1:
                return False
            if np.max(abs(block - foreground - background)) > tolerance:
                return False
    return True


def _stable_echo(path: Path, stop: Event) -> tuple[int, float] | None:
    """Find consistent delayed copies in several different vocal passages."""
    import numpy as np
    from scipy import signal
    import soundfile as sf

    scan_rate = RATE // 6
    bandpass = signal.butter(2, (420, 3100), btype="bandpass", fs=scan_rate, output="sos")
    low, high = (int(scan_rate * seconds) for seconds in (.11, .55))
    passages = []
    with sf.SoundFile(path) as audio:
        # Sample the song for repeated evidence. Normalize each passage before
        # scoring so a loud chorus cannot dominate quieter verses.
        count = audio.frames
        for offset in np.linspace(0, max(0, count - 4 * RATE), min(12, max(1, count // (3 * RATE))), dtype=int):
            _check(stop)
            audio.seek(int(offset))
            stereo = audio.read(4 * RATE, dtype="float32", always_2d=True)
            voice = signal.resample_poly(stereo.mean(axis=1), 1, 6)
            if len(voice) <= high * 2:
                continue
            voice = signal.sosfilt(bandpass, voice)
            level = np.dot(voice, voice)
            if level < len(voice) * (40 / 32768) ** 2:
                continue
            correlation = signal.correlate(voice, voice, mode="full", method="fft")
            scores = correlation[len(voice) - 1 + low:len(voice) + high] / level
            peaks, _ = signal.find_peaks(scores, height=.16, prominence=.065)
            if len(peaks):
                peak = peaks[np.argmax(scores[peaks])]
                alternatives = peaks[np.abs(peaks - peak) >= round(.004 * scan_rate)]
                # A held musical note produces a series of similar peaks.
                # Require a distinguished echo lag before subtracting audio.
                if len(alternatives) and np.max(scores[alternatives]) >= .80 * scores[peak]:
                    continue
                passages.append((int(peak + low), float(scores[peak])))
    if len(passages) < 3:
        return None
    tolerance = max(1, round(.0015 * scan_rate))
    groups = [[(delay, score) for delay, score in passages if abs(delay - lag) <= tolerance] for lag, _ in passages]
    consistent = max(groups, key=len)
    if len(consistent) < max(3, (len(passages) + 1) // 2):
        return None
    delay, score = np.median(consistent, axis=0)
    return round(delay * 6), min(.27, float(score) * .75)


def _reduce_room_tail(stereo, fft):
    """Apply regularized weighted delayed prediction on the centered vocal."""
    import numpy as np
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    # Fit to the mid channel, but apply a linked reduction to both channels
    # to retain the vocal's stereo image and original phase.
    spectrum = fft.stft(stereo.T)
    center = spectrum.mean(axis=0)
    power = np.abs(center) ** 2
    # Do not learn the first 32 ms of a syllable as a reverberant copy.
    # The delayed basis models the more diffuse 32–80 ms region.
    delay, taps = 4, 7
    first = delay + taps - 1
    if center.shape[-1] <= 2 * first or float(power.max()) < 1e-8:
        return stereo
    target = center[:, first:]
    delayed = np.stack([center[:, first - lag: center.shape[-1] - lag] for lag in range(delay, delay + taps)], axis=-1)
    variance = uniform_filter1d(power, size=5, axis=-1)
    weights = 1. / np.maximum(variance[:, first:], power.max(axis=1, keepdims=True) * .001 + 1e-8)
    weighted = (delayed * weights[..., None]).conj().swapaxes(1, 2)
    covariance = weighted @ delayed
    diagonal = np.arange(taps)
    ridge = covariance.real[:, diagonal, diagonal].mean(axis=1) * .08 + 1e-4
    covariance[:, diagonal, diagonal] += ridge[:, None]
    fitted = np.linalg.solve(covariance, weighted @ target[..., None])
    residual = target - (delayed @ fitted)[..., 0]
    wet = np.abs(target)
    reduction = np.clip(np.abs(residual) / np.maximum(wet, 1e-5), .30, 1.)
    energy = power.sum(axis=0)
    recent = maximum_filter1d(energy, size=21, origin=10)
    relative = np.sqrt(energy[first:] / np.maximum(recent[first:], 1e-7))
    # Keep the current vocal performance and give the low-energy ringing
    # after a loud phrase a stronger reduction. Never boost frequency bins.
    strength = .26 + .48 * np.clip(1. - relative, 0., 1.)
    # The damped SC filter can still predict tonal material in bright held
    # vowels. Protect attacks and sustained direct sound with this blend.
    gain = 1. - strength * (1. - uniform_filter1d(reduction, size=3, axis=-1))
    spectrum[:, :, first:] *= gain[None, :, :]
    return fft.istft(spectrum, k1=len(stereo)).T


def _write_small_room(path: Path, size: str = "subtle") -> None:
    """Write a short, diffusely decaying stereo impulse response."""
    import numpy as np
    from scipy import signal

    duration, decay, energy = MIX_REVERB[size]
    time_seconds = np.arange(round(duration * RATE)) / RATE
    attack = np.clip((time_seconds - .009) / .006, 0., 1.)
    release = np.clip((duration - time_seconds) / .02, 0., 1.)
    envelope = attack * np.exp(-time_seconds / decay) * release
    rng = np.random.default_rng(6335)
    bandpass = signal.butter(2, (250, 5400), btype="bandpass", fs=RATE, output="sos")
    diffuse = signal.sosfilt(bandpass, rng.standard_normal((len(time_seconds), 2)), axis=0)
    diffuse *= envelope[:, None]
    # Use a low return, calibrated on the real vocal as well as a flat impulse.
    # The dry transient stays untouched because the response starts after it.
    diffuse *= energy / np.linalg.norm(diffuse, axis=0)
    with wave.open(str(path), "wb") as ir:
        ir.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
        ir.writeframes(np.rint(32767 * diffuse).astype("<i2").tobytes())


@lru_cache(maxsize=4)
def _room_gain_option(ffmpeg: str | None) -> str:
    if ffmpeg:
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
        with suppress(OSError, subprocess.SubprocessError):
            options = subprocess.run([ffmpeg, "-hide_banner", "-h", "filter=afir"], stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=8, check=True, **flags).stdout
            # Older system FFmpeg builds used gtype for the same control.
            if b"irnorm" not in options and b"gtype" in options:
                return "gtype=none"
    return "irnorm=-1"


def _singing_start(path: Path, guide: Path, length: int, stop: Event, *, evidence=None) -> int:
    """Find a sustained vocal entrance in the isolated 48 kHz stereo stem."""
    import numpy as np
    import soundfile as sf

    block_frames = RATE // 5
    levels = []
    with sf.SoundFile(path) as audio, sf.SoundFile(guide) as mix:
        available = audio.frames
        for block in audio.blocks(blocksize=block_frames, dtype="float32", always_2d=True):
            _check(stop)
            # Per-channel AC energy excludes offsets and keeps panned vocals.
            vocal_power = np.var(block, axis=0, dtype="float64").max()
            accompaniment = mix.read(len(block), dtype="float32", always_2d=True)
            mix_power = np.var(accompaniment, axis=0, dtype="float64").max() if len(accompaniment) else 0.
            # Exclude low-level backing bleed even in a loud passage.
            levels.append(vocal_power if vocal_power >= mix_power * .05 ** 2 else 0.)
    # Require activity across three 200 ms slices within one second to
    # ignore isolated clicks. Both floors discard quiet separation residue.
    threshold = max((128 / 32768) ** 2, max(levels, default=0.) / 100)
    active = [level >= threshold for level in levels]
    for index, heard in enumerate(active):
        if heard and sum(active[index:index + 5]) >= 3:
            before = RATE // 4
            start = min(max(0, available - length), max(0, index * block_frames - before))
            if evidence is not None:
                audible_frames = sum(max(0, min(start + length, (row + 1) * block_frames, available)
                                         - max(start, row * block_frames)) for row, voiced in enumerate(active) if voiced)
                evidence.update(start_frame=start, frames=length, source_frames=available, sample_rate=RATE,
                                duration=round(length / RATE, 3), start_seconds=round(start / RATE, 3),
                                voiced_seconds=round(audible_frames / RATE, 3), voiced_fraction=round(audible_frames / length, 3))
            return start
    raise ValueError("No clear singing was found in the generated guide. Add lyrics or describe a clear lead vocal, then try again.")


def _gain(spec: dict, key: str) -> float:
    try:
        value = float(spec.get(key, 0))
    except (TypeError, ValueError) as error:
        raise ValueError("Enter a gain between −30 dB and +12 dB.") from error
    if not isfinite(value) or not -30 <= value <= 12:
        raise ValueError("Enter a gain between −30 dB and +12 dB.")
    return value


def _mix_settings(spec):
    spec = spec or {}
    eq = spec.get("vocal_eq_compression", "subtle")
    reverb = spec.get("vocal_reverb", "subtle")
    if not isinstance(eq, str) or eq not in MIX_EQ:
        raise ValueError("Choose subtle, light or aggressive EQ and compression.")
    if not isinstance(reverb, str) or reverb not in MIX_REVERB:
        raise ValueError("Choose subtle, light or spacy reverb.")
    mastering = mastering_preset(spec.get("mastering", "off"))
    settings = {"vocal_gain_db": _gain(spec, "vocal_gain_db"),
            "backing_gain_db": _gain(spec, "backing_gain_db"),
            "vocal_eq_compression": eq,
            "vocal_reverb": reverb,
            "mix_pitch": pitch_shift.options({"semitones": spec.get("mix_pitch", 0)})["semitones"]}
    if "mastering" in spec:
        settings["mastering"] = mastering
    return settings


def _conversion_controls(spec):
    controls = {"conversion_steps": spec.get("conversion_steps", 30),
                "conversion_guidance": spec.get("conversion_guidance", .7)}
    steps, strength = controls.values()
    if type(steps) is not int or not 1 <= steps <= 100 or type(strength) not in (int, float) or not 0 <= strength <= 1:
        raise ValueError("Choose valid singing voice conversion settings.")
    return controls


def _copy_take(source: Path, target: Path) -> None:
    def identity(file):
        stat = os.fstat(file.fileno())
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

    try:
        with source.open("rb") as take, target.open("xb") as snapshot:
            before = identity(take)
            shutil.copyfileobj(take, snapshot)
            if before != identity(take):
                raise ValueError("The My Voices recording changed while this job was being prepared. Submit it again.")
    except FileNotFoundError as error:
        raise ValueError("The My Voices recording was removed. Choose another recording and submit again.") from error


class Runtime:
    """Only one model job can start at a time. Inputs remain inside the workspace."""

    linked_audio_results = True
    records_assignments = True
    vocal_gain_modes = True
    echo_cleanup_available = True
    singer_conversion_settings = True
    mix_remix_available = True
    accent_excerpt_available = True
    accent_source_limit = MAX_ACCENT_SOURCE_DURATION
    mastering_available = Path(__file__).with_name("mastering_sonic.py").is_file()
    pre_swap_pitch_available = True
    records_source_metadata = True
    quick_video_motion = True
    quick_video_reactive = True
    quick_video_palettes = tuple(VIDEO_PALETTES)
    lyric_video_available = True
    lrc_available = Path(__file__).with_name("lrc.py").is_file()
    lyric_recognizer = None
    youtube_loader = None
    youtube_upload_available = True
    conditioning_available = Path(__file__).with_name("conditioning.py").is_file()
    conditioning_preview_receipts = conditioning_available
    remix_available = all(Path(__file__).with_name(module).is_file()
                          for module in ("music_transform.py", "music_transform_inference.py"))

    def __init__(self, home: Path, ffmpeg: str | None):
        self.home = Path(home).resolve()
        self.ffmpeg = ffmpeg
        self.uploads_path = self.home / "uploads"
        self.artifacts_path = self.home / "artifacts"
        self.work = self.home / "work"
        self.recovery = self.home / "recovery"
        for directory in (self.uploads_path, self.artifacts_path, self.work, self.recovery):
            directory.mkdir(parents=True, exist_ok=True)
            if directory.resolve() != directory:
                raise RuntimeError("An Akustia workspace folder points outside the workspace.")
        self.engines = Engines(self.home, self.ffmpeg)
        self.database = self.home / "akustia.sqlite3"
        self.owner = uuid4().hex
        self._workspace_lock = self._lock_workspace()
        try:
            self._restore_workspace()
        except BaseException:
            self._workspace_lock.close()
            raise
        self.queue = asyncio.Queue()
        self.runner: asyncio.Task | None = None
        self.running_job: str | None = None
        self.stops: dict[str, Event] = {}
        self.retries: set[str] = set()
        self.restart_phases: dict[str, str] = {}
        self.user_cancelled: set[str] = set()
        self.closed = False
        self.lyric_transcripts: OrderedDict[tuple, dict] = OrderedDict()
        self.reference_metadata: OrderedDict[tuple, dict] = OrderedDict()
        self.reference_metadata_lock = Lock()
        self.youtube_download_lock = Lock()
        self.uploads_lock = Lock()
        self.foreground_busy = None
        self.available_host_memory = None

    def _lock_workspace(self):
        path = self.home / "workspace.lock"
        if path.is_symlink() or path.resolve() != path:
            raise ValueError("The workspace lock points outside Akustia.")
        handle = path.open("a+b")
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            handle.close()
            if error.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise WorkerFailure("Akustia is open in another Mymio process. Close that instance and try again.",
                                    "workspace_busy") from None
            raise
        return handle

    def _restore_workspace(self):
        external_jobs = self._external_jobs()
        self.interrupted = []
        with closing(self._db()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, created_at TEXT, state TEXT)")
            db.execute("CREATE INDEX IF NOT EXISTS jobs_recent ON jobs(created_at DESC, id DESC)")
            db.execute("""CREATE INDEX IF NOT EXISTS jobs_active ON jobs(created_at, id)
                WHERE json_extract(state, '$.status') IN ('queued', 'running', 'cancelling')""")
            db.execute("CREATE TABLE IF NOT EXISTS job_names (id TEXT PRIMARY KEY, name TEXT NOT NULL)")
            db.execute("""CREATE TABLE IF NOT EXISTS uploads (
                id TEXT PRIMARY KEY, name TEXT, created_at TEXT, frames INTEGER NOT NULL
            )""")
            if "last_used" not in {column[1] for column in db.execute("PRAGMA table_info(uploads)")}:
                db.execute("ALTER TABLE uploads ADD COLUMN last_used TEXT")
            db.execute("""CREATE TABLE IF NOT EXISTS upload_origins (
                upload_id TEXT PRIMARY KEY REFERENCES uploads(id), source_key TEXT NOT NULL, details TEXT NOT NULL
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS upload_origins_source ON upload_origins(source_key)")
            self._reconcile_upload_removals(db)
            for identifier, raw in db.execute("SELECT id, state FROM jobs"):
                state = json.loads(raw)
                if identifier in external_jobs:
                    continue
                if state["status"] in {"queued", "running", "cancelling"} or state.get("requeue_on_start"):
                    finished = self._read_result_receipt(identifier, state)
                    if finished:
                        db.execute("UPDATE jobs SET state=? WHERE id=?", (json.dumps(finished), identifier))
                        continue
                    cancelled = state.pop("cancel_requested", False) or state["status"] == "cancelling"
                    state.pop("worker_owner", None)
                    if cancelled:
                        state.update(status="cancelled", phase="Cancelled", progress=None, updated_at=_now(),
                                     message="The job was cancelled.")
                        state.pop("requeue_on_start", None)
                    elif state.get("retry_available"):
                        self.interrupted.append((state["created_at"], identifier, bool(state.get("resume_stage"))))
                        state["requeue_on_start"] = True
                    if not cancelled:
                        state.update(status="failed", phase="interrupted", progress=None, updated_at=_now(),
                                     message="Mymio closed before this job finished. Submit the job again.")
                    self._log_stage(state)
                    db.execute("UPDATE jobs SET state=? WHERE id=?", (json.dumps(state), identifier))
                if ID.fullmatch(identifier):
                    with suppress(OSError):
                        self._take_snapshot(identifier).unlink(missing_ok=True)

    def _external_jobs(self):
        markers = list(self.home.glob("workspace-recovery-worker*.json"))
        jobs = set()
        if not markers:
            return jobs
        try:
            import psutil
        except ImportError:
            return jobs
        for marker in markers:
            try:
                owner = json.loads(marker.read_text(encoding="utf8"))
                process = psutil.Process(owner["pid"])
                if process.is_running() and process.create_time() == owner["created"]:
                    jobs.update(identifier for identifier in owner["jobs"] if ID.fullmatch(identifier))
            except (OSError, ValueError, KeyError, TypeError, psutil.Error):
                continue
        return jobs

    def set_ffmpeg(self, ffmpeg: str | None) -> None:
        self.ffmpeg = ffmpeg
        self.engines.ffmpeg = ffmpeg

    def _db(self):
        return sqlite3.connect(self.database, timeout=10)

    def _persist(self, state: dict) -> None:
        state["updated_at"] = _now()
        with closing(self._db()) as db, db:
            db.execute("""INSERT INTO jobs(id, created_at, state) VALUES (?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET state=CASE
                  WHEN json_extract(jobs.state, '$.cancel_requested') = 1
                    AND json_extract(excluded.state, '$.status') IN ('queued', 'running')
                  THEN json_set(excluded.state, '$.cancel_requested', json('true'))
                  ELSE excluded.state END""",
                (state["id"], state["created_at"], json.dumps(state, ensure_ascii=False)))

    def _claim(self, state):
        state.update(status="running", phase="Starting", message="Preparing the audio workspace.",
                     started_at=_now(), updated_at=_now(), worker_owner=self.owner)
        self._log_stage(state)
        with closing(self._db()) as db, db:
            claimed = db.execute("""UPDATE jobs SET state=? WHERE id=?
                AND json_extract(state, '$.status')='queued'
                AND COALESCE(json_extract(state, '$.cancel_requested'), 0)=0""",
                (json.dumps(state, ensure_ascii=False), state["id"]))
            return claimed.rowcount == 1

    def _read_result_receipt(self, identifier, original):
        if not ID.fullmatch(identifier):
            return None
        folder = self.artifacts_path / identifier
        with suppress(OSError, TypeError, ValueError, KeyError, AttributeError):
            manifest = folder / ".render-receipt.json"
            if folder.resolve() != folder or manifest.is_symlink() or manifest.stat().st_size > 4 * 1024**2:
                return None
            receipt = json.loads(manifest.read_text(encoding="utf-8"))
            state, sizes = receipt["state"], receipt["sizes"]
            names = [entry["name"] for entry in state["artifacts"]]
            if (receipt["schema"] != 1 or state["status"] != "completed" or state["id"] != identifier
                    or state["created_at"] != original["created_at"] or state["kind"] != original["kind"]
                    or not names or len(names) != len(sizes)):
                return None
            for name in names:
                path = folder / name
                if (name not in LABELS or path.resolve().parent != folder or not path.is_file()
                        or not 0 < sizes[name] == path.stat().st_size):
                    return None
            return state
        return None

    def _write_result_receipt(self, stage, state):
        sizes = {entry["name"]: (stage / entry["name"]).stat().st_size for entry in state["artifacts"]}
        if any(size <= 0 for size in sizes.values()):
            raise ValueError("A finished result file is empty.")
        with (stage / ".render-receipt.json").open("w", encoding="utf-8") as destination:
            json.dump({"schema": 1, "state": state, "sizes": sizes}, destination, ensure_ascii=False, allow_nan=False)
            destination.flush()
            os.fsync(destination.fileno())

    def _job(self, identifier: str) -> dict:
        if not ID.fullmatch(identifier):
            raise FileNotFoundError("This job does not exist.")
        with closing(self._db()) as db:
            result = db.execute("""SELECT jobs.state, job_names.name FROM jobs
                LEFT JOIN job_names USING(id) WHERE jobs.id=?""", (identifier,)).fetchone()
        if result is None:
            raise FileNotFoundError("This job does not exist.")
        return self._named_job(result)

    @staticmethod
    def _named_job(row):
        state, name = row
        job = json.loads(state)
        if name is not None:
            job["version_name"] = name
        return job

    def jobs(self) -> list[dict]:
        return self.job_page()["jobs"]

    @staticmethod
    def _search_text(value):
        text = unicodedata.normalize("NFKD", value.casefold().replace("ł", "l"))
        return "".join(letter for letter in text if not unicodedata.combining(letter))

    def _render_search_fields(self, job, name):
        assignment = job.get("assignment") or {}
        details = job.get("render_details") or {}
        source = details.get("source") or assignment.get("source") or {}
        youtube = source.get("youtube") or {}
        refs = [item.get("reference") for item in details.get("voices") or ()]
        refs.extend(item.get("voice_reference") for item in assignment.get("assignments") or ())
        refs.append(assignment.get("voice_reference"))
        values = [
            name, job.get("version_name"), job.get("kind", "").replace("-", " "), source.get("file_name"),
            youtube.get("title") if isinstance(youtube, dict) else None, assignment.get("prompt"), source.get("prompt"),
            (assignment.get("replacement") or {}).get("file_name"),
            *[track.get("file_name") for track in source.get("tracks") or ()],
            *[ref.get(key) for ref in refs if ref for key in ("profile_name", "recording_label")],
        ]
        return self._search_text(" ".join(value for value in values if isinstance(value, str)))

    def job_page(self, before=None, query="") -> dict:
        pending = tuple(self.stops.copy())
        stopping = self.user_cancelled.copy()
        with closing(self._db()) as db:
            base = "SELECT jobs.state, job_names.name FROM jobs LEFT JOIN job_names USING(id)"
            filters, values = [], ()
            if before:
                cursor = db.execute("SELECT created_at FROM jobs WHERE id=?", (before,)).fetchone()
                if cursor is None:
                    raise FileNotFoundError("This render history page no longer exists.")
                filters.append("(jobs.created_at, jobs.id) < (?, ?)")
                values = (cursor[0], before)
            terms = self._search_text(query).split()
            if terms:
                def matches(state, name, root, root_name):
                    text = self._render_search_fields(json.loads(state), name)
                    if root:
                        text += " " + self._render_search_fields(json.loads(root), root_name)
                    return all(term in text for term in terms)

                db.create_function("render_matches", 4, matches)
                base += """ LEFT JOIN jobs AS root ON root.id=json_extract(jobs.state, '$.song_job_id')
                            LEFT JOIN job_names AS root_name ON root_name.id=root.id"""
                filters.extend(("json_extract(jobs.state, '$.kind') != 'setup'",
                                "render_matches(jobs.state, job_names.name, root.state, root_name.name)"))
            window = " WHERE " + " AND ".join(filters) if filters else ""
            recent = [self._named_job(row) for row in db.execute(
                base + window + " ORDER BY jobs.created_at DESC, jobs.id DESC LIMIT 101", values)]
            base = "SELECT jobs.state, job_names.name FROM jobs LEFT JOIN job_names USING(id)"
            active = {job["id"]: job for job in map(self._named_job, db.execute(
                base + " WHERE json_extract(jobs.state, '$.status') IN ('queued', 'running', 'cancelling')"))}
            page = {job["id"]: job for job in recent[:100]}
            matches_ids = list(page) if terms else None
            if not before and not terms:
                page.update(active)
            missing = {job["song_job_id"] for job in page.values() if job.get("song_job_id")} - page.keys()
            for identifier in sorted(missing):
                result = db.execute(base + " WHERE jobs.id=?", (identifier,)).fetchone()
                if result:
                    page[identifier] = self._named_job(result)
            for job in tuple(page.values()):
                visited = {job["id"]}
                while job["kind"] == "video" and (parent := job.get("parent_job_id")) and parent not in visited:
                    visited.add(parent)
                    if parent not in page:
                        result = db.execute(base + " WHERE jobs.id=?", (parent,)).fetchone()
                        if not result:
                            break
                        page[parent] = self._named_job(result)
                    job = page[parent]
        positions = {identifier: number for number, identifier in enumerate(
            (identifier for identifier in pending if identifier in active and
             active[identifier]["status"] == "queued" and identifier not in stopping), start=1)}
        for identifier, job in page.items():
            if identifier not in active or job["status"] not in ("queued", "running"):
                continue
            if identifier in stopping:
                job["status"] = "cancelling"
            job["can_cancel"] = identifier in pending and identifier not in stopping
            if identifier in positions:
                job["queue_position"] = positions[identifier]
        output = {"jobs": list(page.values()), "next_cursor": recent[99]["id"] if len(recent) > 100 else None,
                  "queue_positions_available": True}
        if matches_ids is not None:
            output["match_ids"] = matches_ids
        return output

    render_history_search = True

    @staticmethod
    def _video_song_title(job):
        assignment = job.get("assignment") or {}
        source = (job.get("render_details") or {}).get("source") or assignment.get("source") or {}
        youtube = source.get("youtube") or {}
        title = source.get("file_name") or (youtube.get("title") if isinstance(youtube, dict) else None)
        if not title:
            title = source.get("prompt") or source.get("lyrics") or assignment.get("prompt") or assignment.get("lyrics")
        return " ".join(title.split())[:120] if isinstance(title, str) else ""

    def video_sources(self, query="", before=None, *, purpose="video"):
        """Browse published audio by job so all stems of a version stay together."""
        import soundfile as sf

        if purpose not in {"video", "audio", "mix", "vocal"}:
            raise ValueError("Choose a supported audio source category.")
        page_size = 20
        wanted = query.casefold().split()
        selected = []
        checked_jobs = []
        with closing(self._db()) as db:
            params = ()
            boundary = ""
            if before:
                cursor = db.execute("SELECT created_at FROM jobs WHERE id=?", (before,)).fetchone()
                if cursor is None:
                    raise FileNotFoundError("This page of mixes is no longer available.")
                params = (cursor[0], before)
                boundary = "AND (mix.created_at, mix.id) < (?, ?)"
            rows = db.execute(f"""SELECT mix.state, names.name, root.state, root_names.name
                FROM jobs AS mix
                LEFT JOIN job_names AS names ON names.id = mix.id
                LEFT JOIN jobs AS root ON root.id = json_extract(mix.state, '$.song_job_id')
                LEFT JOIN job_names AS root_names ON root_names.id = root.id
                WHERE json_extract(mix.state, '$.status') = 'completed'
                AND (? != 'video' OR EXISTS (
                    SELECT 1 FROM json_each(mix.state, '$.artifacts') AS output
                    WHERE json_extract(output.value, '$.name') = 'mix.wav'
                    OR (json_extract(mix.state, '$.kind') = 'vocal2bgm'
                        AND json_extract(output.value, '$.name') = 'backing.wav')
                ))
                {boundary}
                ORDER BY mix.created_at DESC, mix.id DESC""", (purpose, *params))
            for state, name, root_state, root_name in rows:
                job = self._named_job((state, name))
                if not ID.fullmatch(job["id"]):
                    continue
                root = self._named_job((root_state, root_name)) if root_state is not None else job
                song = root.get("version_name") or self._video_song_title(root) or self._video_song_title(job)
                label = job.get("version_name") or song
                created = job["created_at"]
                names = [item["name"] for item in job["artifacts"]]
                if purpose == "video":
                    candidates = ("mix.wav",) if "mix.wav" in names else ("backing.wav",)
                elif purpose == "vocal":
                    candidates = (name for name in names if name in VOCAL_RESULT_STEMS)
                elif purpose == "mix":
                    candidates = (name for name in names if name in MIX_RESULT_STEMS)
                else:
                    candidates = (name for name in names if name in LABELS and Path(name).suffix in {".wav", ".flac"})
                entries = []
                for output_name in candidates:
                    asset_label = LABELS.get(output_name, output_name)
                    haystack = " ".join((label, song, self._video_song_title(job), str(created), asset_label)).casefold()
                    if any(word not in haystack for word in wanted):
                        continue
                    path = self.artifacts_path / job["id"] / output_name
                    if not path.is_file() or path.resolve().parent != self.artifacts_path / job["id"]:
                        continue
                    entry = {"jobId": job["id"], "name": output_name, "label": label, "createdAt": created}
                    if purpose != "video":
                        entry.update(jobKind=job["kind"], artifactLabel=asset_label)
                        if (output_name == "mix.wav" and {"vocals.wav", "backing.wav"} <= set(names)
                                and self._linked_mix_stems({"job_id": job["id"], "name": output_name}, path)):
                            entry["hasReusableStems"] = True
                    if output_name == "mix.wav" and "lyrics-timing.json" in names:
                        entry["hasTiming"] = (self.artifacts_path / job["id"] / "lyrics-timing.json").is_file()
                    entry["hasVocals"] = output_name in VOCAL_RESULT_STEMS or output_name in MIX_RESULT_STEMS and any(
                        name in LYRIC_MIX_STEMS and (self.artifacts_path / job["id"] / name).is_file() for name in names
                    )
                    if song and song != label:
                        entry["source"] = song
                    with suppress(OSError, RuntimeError):
                        entry["duration"] = sf.info(path).duration
                    entries.append(entry)
                if not entries:
                    continue
                if len(checked_jobs) == page_size:
                    return {"mixes": selected, "nextCursor": checked_jobs[-1]}
                checked_jobs.append(job["id"])
                selected.extend(entries)
        return {"mixes": selected, "nextCursor": None}

    def versions(self, identifier):
        job = self._job(identifier)
        root = job.get("song_job_id") or identifier
        with closing(self._db()) as db:
            rows = [self._named_job(row) for row in db.execute("""SELECT jobs.state, job_names.name FROM jobs
                LEFT JOIN job_names USING(id) WHERE jobs.id=? OR json_extract(jobs.state, '$.song_job_id')=?
                ORDER BY created_at, jobs.id""", (root, root))]
        history = {row["id"]: row for row in rows}
        for row in rows:
            if row["kind"] != "setup" and row.get("assignment") and "render_details" not in row:
                row["render_details"] = self._render_details(row, history=history)
        return rows

    @staticmethod
    def _version_name(value):
        name = " ".join(value.split())
        if len(name) > 80:
            raise ValueError("Use 80 characters or fewer for the version name.")
        return name

    def rename_version(self, identifier, name):
        job = self._job(identifier)
        if job["kind"] == "setup":
            raise ValueError("Only audio and video jobs can be named.")
        name = self._version_name(name)
        with closing(self._db()) as db, db:
            db.execute("""INSERT INTO job_names(id, name) VALUES (?, ?)
                ON CONFLICT(id) DO UPDATE SET name=excluded.name""", (identifier, name))
        return {"id": identifier, "version_name": name}

    def catalog(self) -> dict:
        with closing(self._db()) as db:
            uploads = [{"id": identifier, "name": name, "duration": frames / RATE, "created_at": created}
                       for identifier, name, created, frames in db.execute(
                           "SELECT id, name, created_at, frames FROM uploads ORDER BY created_at DESC")]
        return {"engines": [item for item in self.engines.catalog() if item["id"] in ENGINE_NAMES],
                "uploads": uploads, "ffmpeg": bool(self.ffmpeg),
                "min_duration": MIN_GENERATION_DURATION, "max_duration": MAX_GENERATION_DURATION,
                "max_accent_source_duration": MAX_ACCENT_SOURCE_DURATION,
                "max_voice_reference_duration": SEED_REFERENCE_MAX_SECONDS,
                "modes": ["music", "vocals", "replace"], "quick_video": True, "quick_video_motion": self.quick_video_motion,
                "quick_video_reactive": self.quick_video_reactive,
                "lyric_video_available": self.lyric_video_available, "lyric_isolation": True, "lyric_drafts": True,
                "linked_audio_results": self.linked_audio_results,
                "pcm16_download": bool(self.ffmpeg),
                "conditioning_preview_receipts": self.conditioning_preview_receipts,
                "conversion_settings": True,
                "mix_remix_available": self.mix_remix_available, "mastering_available": self.mastering_available,
                "vocal_gain_modes": self.vocal_gain_modes,
                "echo_cleanup_available": self.echo_cleanup_available,
                "singer_conversion_settings": self.singer_conversion_settings,
                "pre_swap_pitch_available": self.pre_swap_pitch_available, "remix_available": self.remix_available,
                "accompaniment_cleanup_options": self.remix_available}

    def _upload(self, identifier: str) -> Path:
        if not isinstance(identifier, str) or not ID.fullmatch(identifier):
            raise ValueError("Choose an uploaded audio file.")
        with self.uploads_lock, closing(self._db()) as db, db:
            row = db.execute("SELECT frames FROM uploads WHERE id=?", (identifier,)).fetchone()
            path = self.uploads_path / (identifier + ".wav")
            if not row or not path.is_file() or path.resolve().parent != self.uploads_path:
                raise FileNotFoundError("This uploaded audio is missing. Upload it again.")
            recent = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
            db.execute("UPDATE uploads SET last_used=? WHERE id=? AND COALESCE(last_used,created_at) < ?",
                       (_now(), identifier, recent))
        return path

    def _reconcile_upload_removals(self, db):
        pending = self.work / "pending-upload-deletions"
        if pending.resolve() != pending or not pending.is_dir():
            return
        for item in pending.glob("*.wav"):
            if not ID.fullmatch(item.stem) or item.resolve().parent != pending:
                continue
            target = self.uploads_path / item.name
            row = db.execute("SELECT 1 FROM uploads WHERE id=?", (item.stem,)).fetchone()
            if row and not target.exists():
                item.replace(target)
            elif not row:
                item.unlink()

    def _unused_uploads(self, db):
        cutoff = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
        candidates = {row[0] for row in db.execute(
            "SELECT id FROM uploads WHERE COALESCE(last_used,created_at) < ?", (cutoff,)) if ID.fullmatch(row[0])}
        if candidates:
            rows = db.execute("SELECT DISTINCT value FROM jobs, json_tree(jobs.state) WHERE type='text' AND length(value)=32")
            candidates.difference_update(row[0] for row in rows)
        if candidates:
            for folder in self.recovery.iterdir():
                recipe = folder / "recipe.json"
                if not ID.fullmatch(folder.name) or folder.resolve() != folder or not recipe.is_file() or recipe.is_symlink():
                    continue
                try:
                    if recipe.stat().st_size > 4 * 1024**2:
                        return []
                    candidates.difference_update(re.findall(r'"([a-f0-9]{32})"', recipe.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    return []
                if not candidates:
                    break
        files = []
        for identifier in sorted(candidates):
            path = self.uploads_path / (identifier + ".wav")
            if path.is_file() and path.resolve().parent == self.uploads_path and not path.is_symlink():
                files.append((identifier, path, path.stat().st_size))
        return files

    def workspace_storage(self, *, cleanup=False):
        with self.uploads_lock, closing(self._db()) as db, db:
            if cleanup:
                db.execute("BEGIN IMMEDIATE")
            files = self._unused_uploads(db)
            if cleanup and files:
                pending = self.work / "pending-upload-deletions"
                if pending.resolve() != pending:
                    raise ValueError("The Akustia cleanup folder is invalid.")
                pending.mkdir(exist_ok=True)
                try:
                    for identifier, path, _ in files:
                        path.replace(pending / path.name)
                        db.execute("DELETE FROM upload_origins WHERE upload_id=?", (identifier,))
                        db.execute("DELETE FROM uploads WHERE id=?", (identifier,))
                    db.commit()
                finally:
                    db.rollback()
                    self._reconcile_upload_removals(db)
            return {"unused_imports": 0 if cleanup else len(files),
                    "unused_bytes": 0 if cleanup else sum(item[2] for item in files),
                    "removed_imports": len(files) if cleanup else 0,
                    "removed_bytes": sum(item[2] for item in files) if cleanup else 0}

    def _retry_storage_files(self, folder):
        files = {"sources": [], "checkpoints": []}
        if folder.is_dir():
            for path in folder.iterdir():
                if path.is_symlink() or not path.is_file() or path.resolve().parent != folder:
                    continue
                if path.name == "downloaded.wav" or path.name.startswith(("reference-", "image-")):
                    category = "sources"
                elif path.suffix in {".wav", ".flac"} or path.name in {
                    "guide-levels.json", "singer-turns.json", "mix-levels.json", "generated-metadata.json",
                    "lyrics-plan.json", "transform-vocal.json", "transform-backing.json", "transform-details.json",
                } or path.name.endswith("-identity.json"):
                    category = "checkpoints"
                else:
                    continue
                try:
                    files[category].append((path, path.stat()))
                except FileNotFoundError:
                    continue
        return files

    @staticmethod
    def _retry_storage_size(files):
        links = {}
        reclaimable = 0
        for _, info in files:
            if info.st_nlink == 1:
                reclaimable += info.st_size
            elif info.st_ino:
                key = (info.st_dev, info.st_ino)
                count = links.get(key, 0) + 1
                links[key] = count
                if count == info.st_nlink:
                    reclaimable += info.st_size
        return {"count": len(files), "bytes": sum(info.st_size for _, info in files),
                "reclaimable_bytes": reclaimable}

    def retry_storage(self, identifier):
        state = self._job(identifier)
        if state["status"] != "completed" or state["kind"] == "setup":
            raise ValueError("Choose a finished render to review its saved files.")
        files = self._retry_storage_files(self._recovery_folder(identifier))
        busy = identifier in self.retries or any(row["status"] in {"queued", "running", "cancelling"}
                                                 for row in self.versions(identifier))
        return {**{category: self._retry_storage_size(paths) for category, paths in files.items()}, "busy": busy}

    def forget_retry_inputs(self, identifier, *, category="sources"):
        state = self._job(identifier)
        if state["status"] != "completed" or state["kind"] == "setup":
            raise ValueError("Choose a finished render to remove its private retry copies.")
        if identifier in self.retries or any(row["status"] in {"queued", "running", "cancelling"}
                                             for row in self.versions(identifier)):
            raise ValueError("Wait for this render's other versions to finish before removing its private retry copies.")
        folder = self._recovery_folder(identifier)
        files = self._retry_storage_files(folder)[category]
        size = self._retry_storage_size(files)
        if files:
            with TemporaryDirectory(prefix="clear-", dir=folder) as pending:
                moved = []
                try:
                    for path, _ in files:
                        path.replace(Path(pending) / path.name)
                        moved.append(path)
                    state.update(resume_stage=None, can_restart_stage=False, pre_swap_pitch_editable=False)
                    if category == "sources":
                        state.update(retry_available=False, retry_inputs_removed=True)
                    self._persist(state)
                except BaseException:
                    for path in moved:
                        (Path(pending) / path.name).replace(path)
                    raise
        return {"id": identifier, "removed": size["count"], "removed_bytes": size["reclaimable_bytes"]}

    def asset(self, job_id: str, name: str, *, dry=False) -> Path:
        job = self._job(job_id)
        if name not in LABELS:
            raise FileNotFoundError("This result does not exist.")
        if dry and name in ("mix.wav", "backing.wav"):
            original = "unmastered-" + name
            if any(part["name"] == original for part in job.get("artifacts", [])):
                name = original
        if job["status"] == "completed" and any(part["name"] == name for part in job["artifacts"]):
            folder = self.artifacts_path / job_id
        elif job.get("dry_result") == name:
            folder = self._recovery_folder(job_id) / "dry-result"
        else:
            raise FileNotFoundError("This result does not exist.")
        path = folder / name
        if not path.is_file() or path.resolve().parent != folder:
            raise FileNotFoundError("This result is missing from the workspace.")
        return path

    def _result_link(self, identifier, name, path=None):
        link = {"name": name, "label": LABELS[name], "role": artifact_role(name),
                "url": f"/api/akustia/jobs/{identifier}/assets/{name}"}
        if path is not None and path.suffix in (".wav", ".flac"):
            import soundfile as sf

            with suppress(OSError, RuntimeError):
                audio = sf.info(path)
                if audio.samplerate > 0:
                    link["audio_format"] = {"sample_rate": audio.samplerate, "channels": audio.channels,
                                            "encoding": audio.subtype, "frames": audio.frames}
        return link

    def export_pcm16(self, source, destination, stop):
        if source.suffix not in (".wav", ".flac"):
            raise ValueError("Choose a WAV or FLAC audio result for compatible download.")
        self._wav(source, destination, stop, precision=16)

    dry_waveform_available = True
    lyric_review_available = True

    def waveform(self, job_id, name, *, dry=False):
        path = self.asset(job_id, name, dry=dry)
        if path.suffix not in {".wav", ".flac"}:
            raise ValueError("This result has no audio waveform.")
        stat = path.stat()
        return _waveform(path, stat.st_mtime_ns, stat.st_size)

    def _lyric_audio(self, job_id, name, upload_id):
        from .lrc import LyricError

        if upload_id and not job_id:
            return self._upload(upload_id)
        if not job_id or upload_id or Path(name).suffix.lower() not in VIDEO_AUDIO_SUFFIXES:
            raise LyricError("invalid_lyric_source", "Choose one finished render or uploaded recording to time lyrics.")
        return self.asset(job_id, name)

    def _lyric_vocal(self, job_id, name, upload_id=None):
        from .lrc import LyricError

        source = self._lyric_audio(job_id, name, upload_id)
        duration = self._lyric_audio_duration(source)
        if upload_id or name in LYRIC_STEMS:
            return source, duration
        if name not in LYRIC_MIXES:
            raise LyricError("invalid_lyric_source", "Choose a full mix or isolated vocals to time lyrics.")
        for stem in LYRIC_MIX_STEMS:
            try:
                vocal = self.asset(job_id, stem)
                if abs(self._lyric_audio_duration(vocal) - duration) <= .05:
                    return vocal, duration
            except (FileNotFoundError, ValueError):
                continue
        return source, duration

    @staticmethod
    def _lyric_audio_duration(source):
        import soundfile as sf

        try:
            return lyric_timing._duration(sf.info(source).duration)
        except (OSError, RuntimeError) as error:
            raise ValueError("The selected audio cannot be read for lyric timing.") from error

    @staticmethod
    @lru_cache(maxsize=48)
    def _lyric_digest(source, size, modified, changed):
        with source.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()

    def _lyric_audio_identity(self, source):
        stat = source.stat()
        return self._lyric_digest(source, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def _lyric_cache(self):
        cache = self.work / "lyric-analysis-cache"
        cache.mkdir(exist_ok=True)
        if cache.resolve().parent != self.work or cache.is_symlink():
            raise ValueError("The lyric analysis cache is outside the audio workspace.")
        return cache

    @staticmethod
    def _trim_lyric_cache(cache):
        for suffix, keep, capacity in ((".wav", 3, 512 * 1024**2), (".json", 12, 32 * 1024**2)):
            with suppress(OSError):
                files = [(candidate, candidate.stat()) for candidate in cache.glob("*" + suffix)
                         if re.fullmatch(r"[a-f0-9]{64}\.(?:json|wav)", candidate.name)
                         and candidate.is_file() and not candidate.is_symlink()]
                files.sort(key=lambda item: item[1].st_mtime_ns, reverse=True)
                total = 0
                for index, (candidate, stat) in enumerate(files):
                    total += stat.st_size
                    if index >= keep or total > capacity:
                        candidate.unlink(missing_ok=True)

    @staticmethod
    def _lyric_crop(vocal, destination, start, end, stop):
        import soundfile as sf

        with sf.SoundFile(vocal) as source:
            begin = min(source.frames, round(start * source.samplerate))
            finish = min(source.frames, round(end * source.samplerate))
            if finish <= begin:
                raise ValueError("This part of the recording has no audio to time.")
            source.seek(begin)
            with sf.SoundFile(destination, mode="w", samplerate=source.samplerate, channels=source.channels,
                              subtype="PCM_16") as output:
                remaining = finish - begin
                while remaining:
                    _check(stop)
                    data = source.read(min(65_536, remaining), dtype="int16")
                    if not len(data):
                        raise ValueError("The vocal ended before the lyric timing interval.")
                    output.write(data)
                    remaining -= len(data)

    @staticmethod
    def import_lrc(text, duration):
        from .lrc import import_timeline

        return import_timeline(text, duration)

    @staticmethod
    def export_lrc(lines, duration, granularity, *, accept_estimates=False, unplaced_lines=0):
        from .lrc import export_timeline

        return export_timeline(lines, duration, granularity, accept_estimates=accept_estimates,
                               unplaced_lines=unplaced_lines)

    @staticmethod
    def _lyric_target(job):
        assignment = job.get("assignment") or {}
        if job["kind"] == "lyric-timing":
            return assignment.get("source_job"), assignment.get("target") or "mix.wav", assignment.get("upload_id")
        return job["id"], (job.get("lyric_export") or {}).get("target", "mix.wav"), None

    def _lyric_previous(self, identifier, target):
        from .lrc import LyricError

        try:
            job = self._job(identifier)
            if self._lyric_target(job) != target:
                raise ValueError
            return json.loads(self.asset(identifier, "lyrics-timing.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise LyricError("invalid_previous_timing", "Choose a completed lyric timing from this audio or the original repaint source.") from error

    def _latest_lyric_timing(self, target):
        with closing(self._db()) as db:
            recent = [row[0] for row in db.execute("""SELECT id FROM jobs
                WHERE json_extract(state, '$.status') = 'completed'
                  AND EXISTS (SELECT 1 FROM json_each(state, '$.artifacts') WHERE json_extract(value, '$.name') = 'lyrics-timing.json')
                  AND (id=? OR (json_extract(state, '$.kind') = 'lyric-timing'
                      AND json_extract(state, '$.assignment.source_job') IS ?
                      AND json_extract(state, '$.assignment.upload_id') IS ?
                      AND coalesce(json_extract(state, '$.assignment.target'), 'mix.wav') = ?))
                ORDER BY created_at DESC, id DESC""", (target[0], target[0], target[2], target[1]))]
        for identifier in recent:
            with suppress(ValueError):
                return identifier, self._lyric_previous(identifier, target)
        return None, None

    def _lyric_sources(self, target, duration):
        """Inherit from versions with the same vocal and sample clock."""
        yield target
        job_id, name, upload_id = target
        if not job_id or upload_id or name not in LYRIC_MIXES:
            return
        visited = {job_id}
        for _ in range(8):
            try:
                job = self._job(job_id)
                parent = job.get("parent_job_id")
                if job["kind"] not in {"mastering", "remix"} or not parent or parent in visited:
                    return
                path = self.asset(parent, "mix.wav")
                if abs(self._lyric_audio_duration(path) - duration) > 1 / RATE:
                    return
                if job["kind"] == "remix":
                    current, _ = self._lyric_vocal(job_id, name)
                    original, _ = self._lyric_vocal(parent, "mix.wav")
                    if self._lyric_audio_identity(current) != self._lyric_audio_identity(original):
                        return
            except (OSError, ValueError):
                return
            yield parent, "mix.wav", None
            visited.add(parent)
            job_id, name = parent, "mix.wav"

    def saved_lyric_timing(self, job_id, name, upload_id=None):
        duration = self._lyric_audio_duration(self._lyric_audio(job_id, name, upload_id))
        target = job_id, name, upload_id
        brief = {}
        for candidate in self._lyric_sources(target, duration):
            if candidate[0] and not brief.get("lyrics"):
                job = self._job(candidate[0])
                assignment = job.get("assignment") or {}
                if not assignment.get("instrumental"):
                    lyrics = assignment.get("lyrics") or (job.get("transform_details") or {}).get("generated_lyrics")
                    if isinstance(lyrics, str) and lyrics.strip():
                        brief = {"lyrics": lyrics[:12_000], "language": assignment.get("language") or "auto"}
            saved, draft = self._latest_lyric_timing(candidate)
            if draft and abs(draft["duration"] - duration) <= .001:
                return {"found": True, "saved": saved, "inherited": candidate != target, **brief, **draft}
        return {"found": False, **brief}

    def save_lyric_timing(self, job_id, name, upload_id, lines, style, granularity, language, accept_estimates=False,
                          *, unplaced=()):
        """Publish an immutable draft version without running a recognition job."""
        from . import lyric_overlay
        from .lrc import granularity_mode, publication_review, validate_unplaced

        if self.closed:
            raise RuntimeError("Akustia is closing. Reopen the workspace before saving.")
        granularity_mode(granularity)
        duration = self._lyric_audio_duration(self._lyric_audio(job_id, name, upload_id))
        draft = {**lyric_overlay.validate({"lines": lines, "style": style, "unplaced": unplaced},
                                          duration=duration, publish=False),
                 "duration": duration, "granularity": granularity, "language": language}
        if unplaced:
            remaining = validate_unplaced(unplaced, draft["lines"])
            draft.update(unplaced=remaining, unplaced_lines=len(remaining))
        if accept_estimates:
            draft["lines"] = [{**line, "needs_review": False} for line in draft["lines"]]
        draft["draft_only"] = bool(publication_review(draft))
        draft["publication"] = publication_review(draft) or "ready"
        latest, previous = self._latest_lyric_timing((job_id, name, upload_id))
        if previous == draft:
            return {"saved": latest, **draft}
        identifier = uuid4().hex
        output = self.artifacts_path / identifier
        try:
            with TemporaryDirectory(prefix="lyric-draft-", dir=self.work) as folder:
                work = Path(folder)
                (work / "out").mkdir()
                names = self._write_lyric_outputs(work, draft)
                (work / "out").replace(output)
            state = {"id": identifier, "kind": "lyric-timing", "status": "completed", "phase": "Complete", "progress": 100,
                     "message": "Your lyric timing draft is saved.", "created_at": _now(), "finished_at": _now(),
                     "artifacts": [self._result_link(identifier, filename) for filename in names],
                     "assignment": {"source_job": job_id, "target": name, "upload_id": upload_id,
                                    "source": self._upload_details(upload_id), "language": language,
                                    "granularity": granularity, "timing_method": "edited"}}
            if job_id:
                parent = self._job(job_id)
                state.update(parent_job_id=job_id, song_job_id=parent.get("song_job_id") or job_id)
            self._persist(state)
            return {"saved": identifier, **draft}
        except BaseException:
            if output.is_dir():
                shutil.rmtree(output)
            raise

    @staticmethod
    def _lyric_repaint_source(state):
        if not state or state.get("kind") != "repaint":
            return None, None
        assignment = state.get("assignment") or {}
        sources = assignment.get("sources", [])
        if len(sources) != 1 or assignment.get("start_time") is None or assignment.get("end_time") is None:
            return None, None
        original = sources[0]
        target = original.get("job_id"), original.get("name") or "mix.wav", original.get("upload_id")
        return target, {"start_time": assignment["start_time"], "end_time": assignment["end_time"]}

    def _lyric_partial(self, state, target, duration, previous_job, region):
        from .lrc import LyricError, partial_plan

        original, repaint_region = self._lyric_repaint_source(state)
        previous = None
        if previous_job:
            for candidate in self._lyric_sources(target, duration):
                with suppress(LyricError):
                    previous = self._lyric_previous(previous_job, candidate)
                    break
            if previous is None:
                previous = self._lyric_previous(previous_job, original or target)
        elif region or repaint_region:
            _, previous = self._latest_lyric_timing(original or target)
        if region and previous is None:
            raise LyricError("invalid_previous_timing", "Save a lyric timing for the original audio before updating a section.")
        if previous_job and not (region or repaint_region):
            raise LyricError("invalid_lyric_region", "Choose the part whose timing you want to update.")
        if previous is None:
            return None
        try:
            return partial_plan(previous, region or repaint_region, duration)
        except LyricError:
            if region or previous_job:
                raise
            return None

    def _align_lyric_audio(self, vocal, duration, lyrics, language, granularity, transcribe, model, work,
                           report, stop, *, plan=None):
        from .lrc import LyricError, is_instrumental_edit, merge_partial

        start, end = (plan["start"], plan["end"]) if plan else (0, duration)
        recognition = [] if is_instrumental_edit(lyrics, plan) else None
        cache = None
        cached = None
        if recognition is None:
            key = sha256(json.dumps((self._lyric_audio_identity(vocal), language, model, start, end, "lyric-asr-1"),
                                    ensure_ascii=False).encode("utf-8")).hexdigest()
            recognition = self.lyric_transcripts.get(key)
            with suppress(OSError, ValueError):
                cache = self._lyric_cache()
                cached = cache / (key + ".json")
                if recognition is None and not cached.is_symlink() and cached.stat().st_size < 4 * 1024**2:
                    stored = json.loads(cached.read_text(encoding="utf-8"))
                    if isinstance(stored, (dict, list)):
                        recognition = stored
                        cached.touch()
            if key in self.lyric_transcripts:
                self.lyric_transcripts.move_to_end(key)
        if recognition is None:
            report("Timing lyrics", 5, "Listening to the selected audio.")
            recognition_source = vocal
            if plan:
                recognition_source = work / "lyric-section.wav"
                self._lyric_crop(vocal, recognition_source, start, end, stop)
            try:
                recognition = transcribe(recognition_source, work, end - start, report, stop)
            except (OSError, ValueError, RuntimeError) as error:
                raise LyricError("lyric_recognizer_failed", str(error) or "Lyric detection could not run.") from error
            _check(stop)
            self.lyric_transcripts[key] = recognition
            if len(self.lyric_transcripts) > 8:
                self.lyric_transcripts.popitem(last=False)
            if cached is not None:
                with suppress(OSError, ValueError, TypeError):
                    encoded = json.dumps(recognition, ensure_ascii=False, allow_nan=False).encode("utf-8")
                    if len(encoded) < 4 * 1024**2:
                        pending = work / "lyric-recognition.pending"
                        pending.write_bytes(encoded)
                        pending.replace(cached)
                        self._trim_lyric_cache(cache)
        report("Timing lyrics", 95, "Matching the words to the supplied lyrics.")
        try:
            timings = (merge_partial(recognition, lyrics, duration, plan) if plan
                       else lyric_timing.align_lyrics(recognition, lyrics, duration))
        except ValueError as error:
            reason = "alignment_empty" if str(error).startswith("No timed vocals") else "invalid_lyric_timeline"
            raise LyricError(reason, str(error)) from error
        timings["language"] = timings.get("language") or language
        timings["granularity"] = granularity
        return timings

    def _write_lyric_outputs(self, work, timings):
        from .lrc import publication_review

        output = work / "out"
        decision = publication_review(timings)
        draft = {**timings, "draft_only": bool(decision), "publication": decision or "ready"}
        contents = {"lyrics-timing.json": json.dumps(draft, ensure_ascii=False, allow_nan=False)}
        if not decision:
            exported = self.export_lrc(timings["lines"], timings["duration"], timings["granularity"])
            contents["lyrics.lrc"] = exported["lrc"]
            contents["lyric-timestamps.json"] = json.dumps(exported["timestamps"], ensure_ascii=False, allow_nan=False)
        files = []
        try:
            for name, content in contents.items():
                files.append(output / name)
                files[-1].write_text(content, encoding="utf-8", newline="\n")
        except OSError:
            for item in files:
                item.unlink(missing_ok=True)
            raise
        return list(contents)

    def append_lyric_outputs(self, state, work, names, report, stop):
        """Optional post-render hook. Alignment problems preserve the generated audio."""
        from .lrc import LyricError, publication_review

        assignment = state.get("assignment") or {}
        granularity = assignment.get("lrc_granularity")
        if not granularity or granularity == "off":
            return names
        details = state.get("transform_details") or {}
        language = assignment.get("language") or "auto"
        if language == "auto" and details.get("vocal_language") in VOCAL_LANGUAGES:
            language = details["vocal_language"]
        lyrics = assignment.get("lyrics") or details.get("generated_lyrics") or ""
        try:
            if not self.lyric_recognizer:
                raise LyricError("lyric_recognizer_unavailable", "Set up local speech recognition to time lyrics.")
            try:
                transcribe, model = self.lyric_recognizer(language)
            except (OSError, ValueError, RuntimeError) as error:
                raise LyricError("lyric_recognizer_unavailable", str(error)) from error
            target = next((name for name in ("mix.wav", "vocals.wav", "guide.wav") if name in names), None)
            if not target:
                raise LyricError("invalid_lyric_source", "This render has no suitable vocal or mix for lyric timing.")
            folder = work / "out"
            duration = self._lyric_audio_duration(folder / target)
            vocal = folder / target
            for stem in LYRIC_MIX_STEMS:
                if stem in names and stem != target:
                    with suppress(ValueError):
                        if abs(self._lyric_audio_duration(folder / stem) - duration) <= .05:
                            vocal = folder / stem
                            break
            plan = self._lyric_partial(state, (state["id"], target, None), duration, None, None)

            def progress(stage, percent, detail):
                report(stage, None if percent is None else 96 + round(percent * .03), detail)

            align = self._align_lyric_audio(vocal, duration, lyrics, language, granularity, transcribe, model,
                                           work, progress, stop, plan=plan)
            files = self._write_lyric_outputs(work, align)
        except (OSError, ValueError, RuntimeError) as error:
            _check(stop)
            state["lyric_export"] = {"status": "unavailable", "code": getattr(error, "reason", "lyric_export_failed"),
                                     "message": str(error) if isinstance(error, LyricError) else
                                     "Audio is ready. The lyric files could not be saved."}
            report("Timing lyrics", 99, state["lyric_export"]["message"])
            return names
        code = publication_review(align)
        state["lyric_export"] = {"status": "review" if code else "ready", "granularity": granularity, "target": target,
                                 "code": code}
        return [*names, *files]

    async def submit_lyric_timing(self, job_id, name, lyrics, language, transcribe, model, *, granularity="line_level",
                                  previous_job=None, region=None, upload_id=None, isolate=False, retry_of=None):
        from .lrc import granularity_mode, is_instrumental_edit

        granularity_mode(granularity)
        lyric_timing.sectioned_lyrics(lyrics)
        vocal, duration = await asyncio.to_thread(self._lyric_vocal, job_id, name, upload_id)
        target = job_id, name, upload_id
        state = self._job(job_id) if job_id else None
        plan = await asyncio.to_thread(self._lyric_partial, state, target, duration, previous_job, region)
        needs_isolation = (isolate and (upload_id or name in LYRIC_MIXES and vocal.name == name)
                           and not is_instrumental_edit(lyrics, plan))
        if needs_isolation and not any(engine["id"] == SEPARATION_ENGINE and engine["ready"]
                                       for engine in self.engines.catalog()):
            raise ValueError("Set up vocal separation in Audio setup before isolating a vocal for lyric timing.")

        def prepare(work, report, stop):
            recognition_source = vocal
            if needs_isolation:
                cache = cached = None
                with suppress(OSError, ValueError):
                    identity = self.stage_fingerprint(SEPARATION_ENGINE, {}, vocal)
                    if identity:
                        cache = self._lyric_cache()
                        candidate = cache / (identity + ".wav")
                        if not candidate.is_symlink():
                            cached = candidate
                            if abs(self._lyric_audio_duration(cached) - duration) <= 1 / RATE:
                                recognition_source = cached
                                cached.touch()
                if recognition_source == vocal:
                    report("Separating vocals", None, "Isolating the singing for lyric timing.")
                    normalized = work / "lyric-input.wav"
                    self._wav(vocal, normalized, stop)
                    recognition_source, _ = self.engines.separate(normalized, work / "lyric-stems", report, stop)
                    if cached is not None:
                        with suppress(OSError, ValueError):
                            self._preserve(recognition_source, cached)
                            self._trim_lyric_cache(cache)
            timings = self._align_lyric_audio(recognition_source, duration, lyrics, language, granularity, transcribe, model, work,
                                             report, stop, plan=plan)
            return self._write_lyric_outputs(work, timings)

        identifier = uuid4().hex
        recipe = {"kind": "lyric-timing", "source_job": job_id, "target": name, "upload_id": upload_id,
                  "language": language, "granularity": granularity, "lyrics": lyrics,
                  "previous_job": previous_job, "region": region, "isolate": bool(isolate)}
        folder = self._save_recovery(identifier, recipe, {})
        try:
            return self._enqueue("lyric-timing", prepare, identifier=identifier,
                                 parent_job_id=retry_of or job_id, retry_of=retry_of,
                                 assignment={**recipe, "stem": vocal.name, "source": self._upload_details(upload_id)})
        except BaseException:
            shutil.rmtree(folder)
            raise

    def lyric_timing_status(self, identifier):
        job = self._job(identifier)
        if job["kind"] != "lyric-timing":
            raise FileNotFoundError("This lyric timing draft does not exist.")
        result = {key: job[key] for key in ("id", "status", "phase", "progress", "message", "failure", "artifacts")
                  if key in job}
        if job["status"] == "completed":
            artifact = self.asset(identifier, "lyrics-timing.json")
            result.update(json.loads(artifact.read_text(encoding="utf-8")))
        return result

    def _preview(self, source, destination, frames, stop):
        self._media(["-i", source, "-map", "0:a:0", "-af",
                     f"aresample=48000,apad=whole_len={frames},atrim=end_sample={frames}",
                     "-ac", "2", "-sample_fmt", "s32", "-bits_per_raw_sample", "24",
                     "-c:a", "flac", "-compression_level", "2", destination],
                    stop, "A vocal stage could not be saved for comparison.")

    def _media(self, arguments: list, stop: Event, on_error: str, *, capture=False, timeout=180, cwd=None,
               progress=None) -> str | None:
        _check(stop)
        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.")
        with TemporaryFile() as diagnostics:
            update = ["-nostats", "-progress", "pipe:1"] if progress else []
            command = [self.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "info" if capture else "error",
                       *update, "-y", *map(str, arguments)]
            flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.PIPE if progress else subprocess.DEVNULL,
                                       stderr=diagnostics, cwd=cwd, **flags)
            latest = 0
            reported = 0
            reader = None

            def read_progress():
                nonlocal latest
                for line in process.stdout:
                    key, _, value = line.partition(b"=")
                    if key == b"frame" and value.strip().isdigit():
                        latest = max(latest, int(value))

            if progress:
                reader = Thread(target=read_progress, name="akustia-media-progress", daemon=True)
                reader.start()
            started = time.monotonic()
            try:
                while process.poll() is None:
                    if stop.wait(.1):
                        raise Cancelled()
                    if time.monotonic() - started > timeout:
                        raise WorkerFailure("Processing took too long. Try a shorter clip.", "timeout")
                    if progress and reported != latest:
                        reported = latest
                        progress(reported)
                _check(stop)
                if process.returncode:
                    diagnostics.seek(0, os.SEEK_END)
                    diagnostics.seek(max(0, diagnostics.tell() - 12000))
                    tail = diagnostics.read().decode("utf-8", errors="replace")
                    error = ValueError(on_error)
                    error.diagnostic_tail = tail
                    error.returncode = process.returncode
                    error.reason = worker_reason(tail)
                    raise error
                if capture:
                    diagnostics.seek(0)
                    return diagnostics.read().decode("utf-8", errors="replace")
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                if reader is not None:
                    reader.join(2)
                    process.stdout.close()

    def _wav(self, source: Path, target: Path, stop: Event, length: int | None = None, *, start_sample=0,
             fade_end=False, fade_end_at=None, fade_length=RATE // 20, precision=24) -> int:
        codec = {16: "pcm_s16le", 24: WORKSPACE_CODEC}[precision]
        filters = ["aresample=48000:osf=s16:dither_method=triangular" if precision == 16 else "aresample=48000"]
        if start_sample:
            filters.extend([f"atrim=start_sample={start_sample}", "asetpts=PTS-STARTPTS",
                            f"afade=t=in:nb_samples={RATE // 20}"])
        if length is not None:
            filters.extend([f"apad=whole_len={length}", f"atrim=end_sample={length}"])
            if fade_end:
                end = length if fade_end_at is None else min(length, fade_end_at)
                fade = min(end, fade_length)
                filters.append(f"afade=t=out:start_sample={end - fade}:nb_samples={fade}")
        self._media([
            "-protocol_whitelist", "file,pipe", "-format_whitelist", AUDIO_FORMATS,
            "-i", source, "-map", "0:a:0", "-vn", "-sn", "-dn",
            "-af", ",".join(filters), "-ac", "2", "-c:a", codec, "-t", str(MAX_DURATION + 1), target,
        ], stop, "The audio could not be decoded. Choose a valid audio file.")
        count = _frames(target)
        if length is not None and count != length:
            raise ValueError("The replacement did not match the song length.")
        return count

    def _export_music(self, source: Path, target: Path, stop: Event, length: int, on_ready) -> None:
        import soundfile as sf

        try:
            audio = sf.info(source)
            available = round(audio.frames * RATE / audio.samplerate)
        except (OSError, RuntimeError, ZeroDivisionError) as error:
            raise RuntimeError("ACE-Step returned an unreadable music track. Try rendering again.") from error
        _check(stop)
        # Token and decoder windows can land a fraction of a second short.
        # A substantially incomplete render should never become a padded success.
        if available < length - RATE:
            raise RuntimeError("The music engine stopped before the requested length. Try a shorter length or a different seed.")
        cropped = available > length
        if cropped:
            # A source with a delayed intro can contain music entirely outside a short preview.
            _checked_music(source, stop, frame_limit=round(length * audio.samplerate / RATE))
        on_ready()
        if (available == length and audio.format in ("WAV", "WAVEX")
                and (audio.samplerate, audio.channels) == (RATE, 2) and audio.subtype in PCM_SUBTYPES):
            self._preserve(source, target)
            return
        fade_length = RATE // 4 if cropped else RATE // 20
        self._wav(source, target, stop, length, fade_end=available != length, fade_end_at=available,
                  fade_length=fade_length, precision=16 if audio.subtype == "PCM_16" else 24)

    def import_upload(self, temp_path: Path, filename: str, *, stop=None, source_key=None, origin=None) -> dict:
        import soundfile as sf

        path = Path(temp_path)
        if not path.is_file() or path.stat().st_size > MAX_UPLOAD:
            raise ValueError("Choose an audio file up to 200 MB and 10 minutes long.")
        identifier = uuid4().hex
        # Use the display name only. IDs, not client filenames, select storage paths.
        name = str(filename)
        if origin is None:
            name = name.replace("\\", "/").strip("/").rsplit("/", 1)[-1]
        name = "".join(char for char in name if char.isprintable()).strip()[:140] or "Audio"
        created = _now()
        if origin is None:
            origin = {"kind": "upload"}
        with suppress(RuntimeError):
            source = sf.info(path)
            origin = {**origin, "source_audio_format": {
                "encoding": source.subtype, "sample_rate": source.samplerate,
                "channels": source.channels, "frames": source.frames,
            }}
        with TemporaryDirectory(dir=self.work, prefix="upload-") as scratch:
            stamped = Path(scratch) / "upload.wav"
            try:
                count = _frames(path)
            except ValueError:
                count = self._wav(path, stamped, stop if stop is not None else Event())
            else:
                shutil.copyfile(path, stamped)
            if stop is not None:
                _check(stop)
            output = sf.info(stamped)
            origin = {**origin, "audio_format": {"encoding": output.subtype, "sample_rate": output.samplerate,
                                                 "channels": output.channels, "frames": count}}
            dest = self.uploads_path / (identifier + ".wav")
            stamped.replace(dest)
            try:
                with closing(self._db()) as db, db:
                    db.execute("INSERT INTO uploads(id,name,created_at,frames) VALUES (?, ?, ?, ?)",
                               (identifier, name, created, count))
                    origin = {**origin, "title": name, "duration": count / RATE}
                    db.execute("INSERT INTO upload_origins VALUES (?, ?, ?)",
                               (identifier, source_key or identifier, json.dumps(origin, ensure_ascii=False, allow_nan=False)))
            except BaseException:
                dest.unlink(missing_ok=True)
                raise
        info = {"id": identifier, "name": name, "duration": count / RATE, "created_at": created}
        if origin.get("kind") != "upload":
            info["origin"] = {key: value for key, value in origin.items()
                              if key not in {"audio_format", "source_audio_format"}}
        info["audio_format"] = origin["audio_format"]
        return info

    def import_youtube_upload(self, selection, load, stop):
        """Acquire a verified YouTube excerpt once and reuse its owned audio across tools."""
        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.")
        source_key = json.dumps(selection, sort_keys=True, separators=(",", ":"), allow_nan=False)
        locked = False
        try:
            while not locked:
                _check(stop)
                locked = self.youtube_download_lock.acquire(timeout=.25)
            _check(stop)
            with closing(self._db()) as db:
                recent = db.execute("""SELECT uploads.id, uploads.name, uploads.created_at, uploads.frames, origins.details
                    FROM upload_origins AS origins JOIN uploads ON uploads.id = origins.upload_id
                    WHERE origins.source_key=? ORDER BY uploads.created_at DESC LIMIT 3""", (source_key,)).fetchall()
            for identifier, name, created, frames, details in recent:
                with suppress(FileNotFoundError):
                    self.uploaded_audio(identifier)
                    origin = json.loads(details)
                    return {"id": identifier, "name": name, "created_at": created,
                            "duration": frames / RATE, "audio_format": origin.get("audio_format"),
                            "origin": {key: value for key, value in origin.items()
                                       if key not in {"audio_format", "source_audio_format"}}}
            with TemporaryDirectory(dir=self.work, prefix="youtube-upload-") as temporary:
                audio, metadata = load(Path(temporary), stop)
                _check(stop)
                origin = {"kind": "youtube", "url": selection["url"],
                          **self._render_fields(metadata, ("start", "end", "video_duration"))}
                return self.import_upload(audio, metadata.get("title") or "YouTube audio", stop=stop,
                                          source_key=source_key, origin=origin)
        except Cancelled as error:
            raise InterruptedError("YouTube import cancelled.") from error
        finally:
            if locked:
                self.youtube_download_lock.release()

    def submit_youtube_upload(self, selection, loader, *, retry_of=None):
        def import_source(work, report, stop):
            result = self.import_youtube_upload(selection, lambda folder, cancel: loader(folder, report, cancel), stop)
            report("Saving imported audio", 99, "The YouTube excerpt has been saved.", imported_audio=result)
            return []

        self._check_capacity()
        identifier = uuid4().hex
        folder = self._save_recovery(identifier, {"kind": "audio-import", "youtube": selection}, {})
        try:
            return self._enqueue("audio-import", import_source, identifier=identifier, parent_job_id=retry_of,
                                 retry_of=retry_of, assignment={"source": {"youtube": selection}})
        except BaseException:
            shutil.rmtree(folder)
            raise

    def youtube_upload_status(self, identifier):
        state = self._job(identifier)
        if state["kind"] != "audio-import":
            raise FileNotFoundError("This YouTube import does not exist.")
        return {key: state[key] for key in ("id", "status", "phase", "progress", "message", "failure", "imported_audio")
                if key in state}

    def uploaded_audio(self, identifier):
        return self._upload(identifier)

    def _check_capacity(self) -> None:
        if self.closed:
            raise RuntimeError("Akustia is closing. Reopen the workspace to submit another job.")
        if len(self.stops) >= 8:
            raise RuntimeError("Up to eight Akustia jobs can wait or run at once.")
        if shutil.disk_usage(self.work).free < 512 * 1024**2:
            raise RuntimeError("Free at least 512 MB on the Akustia workspace drive before queuing audio.")

    def _render_budget(self, state):
        """Check viable scratch space for the render's selected audio and stages."""
        kind = state["kind"]
        if kind in {"setup", "lyric-timing", "video", "audio-import"}:
            return
        assignment = state.get("assignment") or {}
        sources = assignment.get("sources") or []
        values = [assignment.get("duration"), (assignment.get("source") or {}).get("duration"),
                  *(source.get("duration") for source in sources if isinstance(source, dict))]
        seconds = min(MAX_DURATION, max((value for value in values if type(value) in (int, float)), default=0))
        stages = assignment.get("vocal_stages") or {}
        singer_slots = len(assignment.get("assignments") or ())
        if kind == "split":
            singer_slots = (assignment.get("singer_split") or {}).get("singers") or 12
        # Frame storage includes normalized input, generated/source stems, previews,
        # output and a float processing buffer. The base reserve includes temp files.
        copies = 3 + sum(bool(enabled) for enabled in stages.values()) + 3 * singer_slots
        minimum = 512 * 1024**2 + max(0, round(seconds * RATE * 2 * 4 * copies))
        available = shutil.disk_usage(self.work).free
        if available < minimum:
            required = (minimum + 1024**2 - 1) // 1024**2
            raise WorkerFailure(f"Free about {required} MB in the Akustia workspace before running this render.", "disk_space")
        state["resources"] = {"scratch_budget_bytes": minimum, "available_disk_bytes": available}
        if self.available_host_memory:
            memory = self.available_host_memory()
            if memory is not None:
                state["resources"]["available_memory_bytes"] = memory
                pitch = kind == "pitch" or bool(assignment.get("pre_swap_pitch")) or bool(singer_slots)
                full_buffers = max(8 if pitch else 0, 7 if stages.get("denoise") or stages.get("restore") else 0)
                ram_budget = 512 * 1024**2 + round(seconds * RATE * 2 * 4 * full_buffers)
                state["resources"]["memory_budget_bytes"] = ram_budget
                if memory < ram_budget:
                    required = (ram_budget + 1024**2 - 1) // 1024**2
                    raise WorkerFailure(f"This render needs about {required} MB of available RAM. Close an unused app and retry.",
                                        "memory")

    def _take_snapshot(self, identifier: str) -> Path:
        return self.work / (identifier + "-reference.wav")

    def _recovery_folder(self, identifier):
        if not ID.fullmatch(identifier):
            raise FileNotFoundError("This job does not exist.")
        folder = self.recovery / identifier
        if folder.resolve() != folder:
            raise ValueError("The saved processing files could not be opened.")
        return folder

    @staticmethod
    def _preserve(source, target):
        """Publish a complete immutable file, even if a copy is interrupted."""
        pending = target.with_suffix(target.suffix + ".pending")
        try:
            try:
                os.link(source, pending)
            except OSError:
                shutil.copyfile(source, pending)
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)

    def _save_recovery(self, identifier, recipe, references, previous=None):
        folder = self._recovery_folder(identifier)
        folder.mkdir()
        try:
            for name, reference in references.items():
                _copy_take(reference, folder / f"reference-{name}")
            if previous:
                for path in previous.iterdir():
                    if (path.suffix in (".wav", ".flac") and not path.name.startswith("reference-")) or path.name in (
                            "guide-levels.json", "singer-turns.json", "mix-levels.json", "transform-details.json",
                            "lyrics-plan.json", "generated-metadata.json", "transform-vocal.json", "transform-backing.json"
                    ) or path.name.endswith("-identity.json"):
                        self._preserve(path, folder / path.name)
            self._write_recipe(folder, recipe)
        except BaseException:
            shutil.rmtree(folder)
            raise
        return folder

    @staticmethod
    def _write_recipe(folder, recipe):
        pending = folder / "recipe.pending"
        pending.write_text(json.dumps(recipe, ensure_ascii=False), encoding="utf-8")
        pending.replace(folder / "recipe.json")

    def stage_fingerprint(self, engine, spec, *inputs):
        resolver = getattr(self.engines, "stage_identity", None)
        inputs_digest = []
        for source in inputs:
            with source.open("rb") as stream:
                inputs_digest.append(file_digest(stream, "sha256").hexdigest())
        record = {"engine": resolver(engine, spec) if resolver else {"engine": engine},
                  "inputs": inputs_digest, "schema": 2}
        if engine == "ace-step":
            record["conditioning"] = {key: spec.get(key) for key in (
                "prompt", "lyrics", "language", "duration", "seed", "bpm", "keyscale", "timesignature",
                "instrumental", "strength", "style_references", "pcm_subtype",
            )}
        else:
            record["settings"] = spec
        if engine.startswith(("guide-", "mix-", "singer-")):
            ffmpeg = Path(shutil.which(self.ffmpeg) or self.ffmpeg) if self.ffmpeg else None
            if ffmpeg and ffmpeg.is_file():
                stat = ffmpeg.stat()
                record["ffmpeg"] = (stat.st_size, stat.st_mtime_ns)
        return sha256(json.dumps(record, sort_keys=True, default=str).encode()).hexdigest()

    @staticmethod
    def _stage_output_identity(path):
        with path.open("rb") as stream:
            result = {"sha256": file_digest(stream, "sha256").hexdigest()}
        if path.suffix in (".wav", ".flac"):
            import soundfile as sf

            info = sf.info(path)
            result.update(frames=info.frames, sample_rate=info.samplerate, channels=info.channels,
                          encoding=info.subtype)
        return result

    def _matches_stage(self, recovery, name, identity, *outputs):
        with suppress(OSError, ValueError, RuntimeError):
            recorded = json.loads((recovery / f"{name}-identity.json").read_text("utf-8"))
            if outputs:
                if not isinstance(recorded, dict) or recorded.get("input") != identity:
                    return False
                return recorded.get("outputs") == [self._stage_output_identity(path) for path in outputs]
            return recorded == identity
        return False

    def _record_stage(self, recovery, name, identity, *outputs):
        if identity is not None:
            target = recovery / f"{name}-identity.json"
            pending = target.with_suffix(".pending")
            record = {"input": identity, "outputs": [self._stage_output_identity(path) for path in outputs]} if outputs else identity
            pending.write_text(json.dumps(record), encoding="utf-8")
            pending.replace(target)

    def _upload_details(self, identifier):
        if not identifier:
            return None
        with closing(self._db()) as db:
            row = db.execute("""SELECT uploads.name, uploads.frames, upload_origins.details FROM uploads
                LEFT JOIN upload_origins ON upload_origins.upload_id=uploads.id WHERE uploads.id=?""",
                             (identifier,)).fetchone()
        if not row:
            return {"upload_id": identifier}
        result = {"upload_id": identifier, "file_name": row[0], "duration": row[1] / RATE}
        if row[2]:
            origin = json.loads(row[2])
            for key in ("source_audio_format", "audio_format"):
                if key in origin:
                    result[key] = origin.pop(key)
            if origin.get("kind") != "upload":
                result["origin"] = origin
        return result

    def _immutable_audio_result(self, selection, *, vocal=False, fallback=None):
        import soundfile as sf

        if not isinstance(selection, dict) or set(selection) != {"job_id", "name"}:
            raise ValueError("Choose an audio result from a finished render.")
        identifier, name = selection["job_id"], selection["name"]
        if (not isinstance(identifier, str) or not ID.fullmatch(identifier)
                or not isinstance(name, str) or name not in LABELS or Path(name).suffix not in {".wav", ".flac"}):
            raise ValueError("Choose an audio result from a finished render.")
        if vocal and name not in VOCAL_RESULT_STEMS:
            raise ValueError("Choose an isolated vocal stem for this step.")
        previous = fallback if fallback and fallback.is_file() else None
        job = None
        if previous:
            with suppress(FileNotFoundError):
                job = self._job(identifier)
        else:
            job = self._job(identifier)
            if job["status"] != "completed":
                raise ValueError("Wait for this render to finish before reusing its audio.")
        path = previous or self.asset(identifier, name)
        try:
            info = sf.info(path)
        except (OSError, RuntimeError) as error:
            raise ValueError("The selected render audio could not be opened.") from error
        if not .05 <= info.duration <= MAX_DURATION or not 1 <= info.channels <= 8:
            raise ValueError("Choose a readable audio result between 0.05 seconds and 10 minutes.")
        title = (job.get("version_name") or self._video_song_title(job)) if job else None
        return path, {**selection, "file_name": title or LABELS[name], "duration": round(info.duration, 4),
                      "role": artifact_role(name)}

    @staticmethod
    def _linked_snapshot(folder, role, selection):
        if folder is None or not isinstance(selection, dict) or not isinstance(selection.get("name"), str):
            return None
        return folder / ("reference-" + role + Path(selection["name"]).suffix.casefold())

    def _normalize_linked_audio(self, source, target, stop):
        try:
            _frames(source)
        except ValueError:
            self._wav(source, target, stop)
            return target
        return source

    def _linked_mix_stems(self, selection, source, previous=None):
        if not selection or selection["name"] != "mix.wav":
            return None
        if previous:
            saved = previous / "reference-isolated.wav", previous / "reference-backing.wav"
            if all(path.is_file() for path in saved):
                identity = self.stage_fingerprint("linked-mix-stems", {}, source)
                if self._matches_stage(previous, "reference-linked-mix-stems", identity, *saved):
                    return (*saved, (0., 0.))
        with suppress(OSError, ValueError, RuntimeError):
            parent = self._job(selection["job_id"])
            if (parent.get("mastering_result") or {}).get("status") == "completed":
                return None
            vocals = self.asset(parent["id"], "vocals.wav")
            backing = self.asset(parent["id"], "backing.wav")
            if not _frames(vocals) == _frames(source) == _frames(backing):
                return None
            files = []
            for path in (source, vocals, backing):
                stat = path.stat()
                files.append((path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
            mix = parent.get("mix_settings") or {}
            gains = _gain(mix, "vocal_gain_db"), _gain(mix, "backing_gain_db")
            if _stems_reconstruct_mix(tuple(files), gains):
                return vocals, backing, gains
            # Accompaniment applies its gains to the published stems themselves.
            if any(gains) and _stems_reconstruct_mix(tuple(files), (0., 0.)):
                return vocals, backing, (0., 0.)
        return None

    def _copy_linked_stem(self, source, destination, gain):
        if not gain:
            self._preserve(source, destination)
            return
        import soundfile as sf

        with (sf.SoundFile(source) as recording,
              sf.SoundFile(destination, mode="w", samplerate=RATE, channels=2, subtype=WORKSPACE_PCM) as output):
            for block in recording.blocks(blocksize=65536, dtype="float32", always_2d=True):
                output.write(block * 10 ** (gain / 20))

    def _save_linked_stems(self, folder, stems, mix):
        if stems is None:
            return None
        saved = folder / "reference-isolated.wav", folder / "reference-backing.wav"
        for source, destination, gain in zip(stems[:2], saved, stems[2]):
            self._copy_linked_stem(source, destination, gain)
        identity = self.stage_fingerprint("linked-mix-stems", {}, mix)
        self._record_stage(folder, "reference-linked-mix-stems", identity, *saved)
        return saved

    def _assignment(self, recipe):
        """Job history includes settings and selected identities, never local paths or media."""
        kind = recipe["kind"]
        spec = recipe.get("spec", {})
        excluded = {"kind", "profile_id", "reference_id", "source_id", "replacement_id", "source_result", "replacement_result"}
        if kind == "split":
            excluded.update(spec.keys() - {"singer_split", "vocal_stages", "vocal_restoration", "rights_confirmed",
                                            "prepare_only"})
        if kind in ("music", "vocals", "replace") and spec.get("voice") != "profile":
            excluded.update(("vocal_stages", "vocal_restoration", "vocal_processing"))
        if kind == "replace" or spec.get("source_id") or spec.get("source_result"):
            excluded.update(("prompt", "lyrics", "duration", "instrumental", "seed"))
        assignment = {key: value for key, value in spec.items() if key not in excluded}
        if recipe.get("source"):
            assignment["source"] = recipe["source"]
        if voice := self._render_voice(recipe.get("voice_details")):
            assignment["voice_reference"] = voice
        if recipe.get("replacement"):
            assignment["replacement"] = recipe["replacement"]
        if recipe.get("youtube"):
            assignment["source"] = {"youtube": {**recipe["youtube"], **(recipe.get("youtube_metadata") or {})}}
        if recipe.get("split"):
            assignment["source_job"] = recipe["split"]
        if source := spec.get("source_result"):
            assignment.update(source_job=source["job_id"], stem=source["name"])
        if kind == "split-replace":
            assignment["assignments"] = [
                {"stem": name, "voice_reference": self._render_voice((recipe.get("voices") or {}).get(name)),
                 "pitch": recipe["pitches"].get(name), "pitch_job_id": recipe["pitch_sources"].get(name),
                 "pitch_only": name in recipe.get("pitch_only", ())}
                for name in recipe["tracks"]
            ]
            assignment["vocal_processing"] = recipe.get("processing", VOCAL_PROCESSING_DEFAULTS)
            assignment.update(recipe.get("conversion") or {})
            assignment["rights_confirmed"] = True
            assignment["kept_stems"] = recipe.get("kept_stems", [])
            if recipe.get("base_version_id"):
                assignment["base_version_id"] = recipe["base_version_id"]
                assignment["reused_stems"] = recipe.get("reused_stems", [])
        for key in ("source_job", "stem", "settings", "stage", "options", "restoration", "device", "video_options",
                    "provenance", "mix_settings", "mask_tracks"):
            if recipe.get(key) is not None:
                assignment[key] = recipe[key]
        return assignment

    @staticmethod
    def _render_fields(metadata, names):
        return {name: metadata[name] for name in names if metadata.get(name) is not None}

    def _render_voice(self, metadata):
        if not isinstance(metadata, dict):
            return None
        voice = self._render_fields(metadata, ("profile_id", "profile_name", "recording_id", "recording_label",
                                              "language", "duration", "emotion", "speech_type"))
        if isinstance(origin := metadata.get("origin"), dict):
            details = self._render_fields(origin, ("kind", "start", "end"))
            url = origin.get("url")
            if isinstance(url, str) and url.startswith(("https://", "http://")):
                details["url"] = url
            if details:
                voice["origin"] = details
        return voice or None

    def _render_upload(self, metadata):
        return self._render_fields(metadata or {}, ("upload_id", "job_id", "name", "file_name", "duration"))

    def _render_source(self, job, assignment):
        metadata = assignment.get("source") or {}
        origin = metadata.get("origin") or {}
        youtube_source = metadata.get("youtube") or (origin if origin.get("kind") == "youtube" else None)
        if isinstance(youtube_source, dict):
            youtube = self._render_fields(youtube_source,
                                          ("url", "title", "start", "end", "duration", "video_duration"))
            return {"type": "youtube", "youtube": youtube}
        if upload := self._render_upload(metadata):
            return {"type": "render" if upload.get("job_id") else "file", **upload}
        if job["kind"] == "music" or (job["kind"] == "vocals" and (assignment.get("prompt") or assignment.get("lyrics"))):
            source = {"type": "generated", **self._render_fields(assignment, (
                "prompt", "lyrics", "language", "seed", "duration", "instrumental",
            ))}
            if assignment.get("style_references"):
                source["tracks"] = assignment["style_references"]
            return source
        return None

    @staticmethod
    def _describe_input(details, stem):
        voices = details.get("voices", [])
        processing = dict(details.get("processing", {}))
        if stem in (*SPLIT_INPUTS, "guide.wav", "backing.wav"):
            voices = [] if stem == "backing.wav" else [{"mode": "original"}]
            for key in ("accent_conversion", "pre_swap_pitch", "vocal_processing", "singer_split", "pitch",
                        "pitch_reference", "device"):
                processing.pop(key, None)
            if stem in SPLIT_INPUTS:
                steps = ("echo", "high_pass", "dereverb", "denoise", "low_pass", "restore")
                reached = set(steps[:max(0, SPLIT_INPUTS.index(stem) - 1)])
                if "vocal_stages" in processing:
                    processing["vocal_stages"] = {step: enabled and step in reached
                                                  for step, enabled in processing["vocal_stages"].items()}
            else:
                processing.pop("vocal_stages", None)
            if not processing.get("vocal_stages", {}).get("restore"):
                processing.pop("vocal_restoration", None)
        elif stem and (track := stem.removeprefix("replacement-")) in vocal_split.LABELS:
            voices = ([voice for voice in voices if voice.get("stem") == track] if stem != track
                      else [{"stem": track, "mode": "original"}])
        if stem not in (None, "mix.wav", "vocals.wav", "quick-video.mp4"):
            processing.pop("mix_settings", None)
        return voices, processing

    def _render_details(self, job, seen=frozenset(), history=None):
        if job.get("render_details") is not None:
            return job["render_details"]
        if job["id"] in seen:
            return {}
        seen = seen | {job["id"]}

        def earlier(identifier):
            if identifier and identifier not in seen:
                with suppress(FileNotFoundError):
                    prior = (history or {}).get(identifier) or self._job(identifier)
                    return prior, self._render_details(prior, seen, history)
            return {}, {}

        kind = job["kind"]
        assignment = job.get("assignment") or {}
        if kind in TRANSFORM_KINDS:
            sources = assignment.get("sources", [])
            source = {"type": "audio_transform", "tracks": sources,
                      **self._render_fields(assignment, ("file_name", "prompt", "lyrics", "seed", "duration"))}
            processing = {key: value for key, value in assignment.items()
                          if key not in ("sources", "file_name", "prompt", "lyrics", "seed", "duration") and value is not None}
            voices = [{"mode": "original"}] if kind == "vocal2bgm" and assignment.get("output_mode") == "mix" else []
            details = {"source": source, "voices": voices, "processing": processing}
            if sources and kind != "mashup" and sources[0].get("job_id"):
                details["input"] = {"job_id": sources[0]["job_id"], "stem": sources[0]["name"]}
            return details
        source_id = assignment.get("source_job") or job.get("parent_job_id")
        prior, previous = earlier(source_id)
        stem = assignment.get("stem")
        voices, processing = self._describe_input(previous, stem)
        for key in ("rerun_from", "recovery_action", "resume_stage", "restart_stage"):
            processing.pop(key, None)
        source = (None if kind == "pitch" else self._render_source(job, assignment)) or previous.get("source")
        if source is None and job.get("song_job_id") != source_id:
            _, root = earlier(job.get("song_job_id"))
            source = root.get("source")
        replacement = self._render_upload(assignment.get("replacement"))
        if not replacement and stem not in (*SPLIT_INPUTS, "guide.wav", "backing.wav"):
            replacement = previous.get("replacement")
        processing.update(self._render_fields(assignment, ("vocal_stages", "vocal_processing", "singer_split",
                                                           "pre_swap_pitch", "accent_conversion", "mix_settings",
                                                           "vocal_restoration", "device", "video_options")))
        processing.update(self._render_fields(job, ("vocal_stages", "vocal_processing", "singer_split",
                                                    "pre_swap_pitch", "mix_settings", "vocal_restoration",
                                                    "rerun_from", "recovery_action", "resume_stage", "restart_stage")))
        if processing.get("vocal_stages", {}).get("restore") is False:
            processing.pop("vocal_restoration", None)
        if kind in ("music", "vocals", "replace"):
            voices = []
            if voice := self._render_voice(assignment.get("voice_reference")):
                voices.append({"mode": "replaced", "reference": voice})
            elif assignment.get("voice") == "profile":
                voices.append({"mode": "replaced"})
            elif kind != "replace" and not assignment.get("instrumental"):
                voices.append({"mode": "designed"})
        elif kind == "pitch":
            processing["pitch"] = assignment.get("settings", {})
            if reference_file := self._render_upload(assignment.get("source")):
                processing["pitch_reference"] = reference_file
            if voice := self._render_voice(assignment.get("voice_reference")):
                voices = [*voices, {"mode": "reference", "reference": voice}]
        elif kind == "remix":
            voices = [{**voice, "mode": "reused"} if voice["mode"] == "replaced" else voice for voice in voices]
        elif kind == "split-replace":
            _, base = earlier(assignment.get("base_version_id"))
            base_voices = {voice.get("stem"): voice for voice in base.get("voices", [])}
            voices = [{"stem": track, "mode": "original"} for track in assignment.get("kept_stems", [])]
            voices.extend({**base_voices.get(track, {}), "stem": track, "mode": "reused"}
                          for track in assignment.get("reused_stems", []))
            for choice in assignment.get("assignments", []):
                voice = {"stem": choice["stem"], "mode": "replaced",
                         "processing": self._render_fields(assignment, ("vocal_processing", "device"))}
                if reference := self._render_voice(choice.get("voice_reference")):
                    voice["reference"] = reference
                voice.update(self._render_fields(choice, ("pitch", "pitch_job_id")))
                if pitch_job_id := choice.get("pitch_job_id"):
                    _, pitch_details = earlier(pitch_job_id)
                    if settings := pitch_details.get("processing", {}).get("pitch"):
                        voice["pitch"] = settings
                voices.append(voice)
            voices.sort(key=lambda voice: voice["stem"])
        snapshot = {"voices": voices, "processing": processing}
        if source:
            snapshot["source"] = source
        if source_id:
            snapshot["input"] = {"job_id": source_id, **self._render_fields(prior, ("version_name", "created_at"))}
            if stem:
                snapshot["input"]["stem"] = stem
        if replacement:
            snapshot["replacement"] = replacement
        return snapshot

    @staticmethod
    def _checkpoint_rank(name):
        if name.endswith("-identity.json"):
            name = name.removesuffix("-identity.json") + ".wav"
        if name == "downloaded.wav":
            return 0
        if name == "lyrics-plan.json":
            return 0.5
        if name in ("generated.wav", "generated-metadata.json", "transform-vocal.json", "transform-backing.json",
                    "transform-details.json"):
            return 1
        if name in {"source-vocals.wav", "source-backing.wav", "original-vocals.wav", "backing.wav"}:
            return 2
        if name == "vocal-stage-echo.wav":
            return 3
        stages = ("high-pass", "dereverb", "denoise", "low-pass", "restoration")
        for index, stage in enumerate(stages, start=3):
            if name == f"vocal-stage-{stage}.wav":
                return index
        if name.startswith("adjusted-") or name == "guide-pitched.wav":
            return 9
        if name.startswith(("part-", "raw-", "converted")) or name == "singer-turns.json":
            return 10
        if name == "mix-pitched-vocals.wav":
            return 11
        if name.startswith("replacement-") or name in ("mix-finished-vocals.wav", "mix-levels.json"):
            return 12
        return 8

    @staticmethod
    def _restart_cutoff(stage):
        return {
            "downloading youtube audio": 0, "getting audio from youtube": 0,
            "generating music": 1, "synthesis": 1, "arrangement": 0.5,
            "separating vocals": 2, "separation": 2,
            "checking repeat echo": 3,
            "high-pass filter": 3, "removing stereo reverb": 4, "reducing vocal noise": 5,
            "low-pass filter": 6, "restoring guide": 7, "restoration": 7,
            "preparing guide dynamics": 8, "measuring guide vocal": 8, "guide ready": 8,
            "matching pitch": 9, "shifting guide pitch": 9, "conversion": 10, "converting the vocal": 10,
            "applying polish accent": 10, "finding singers": 10,
            "shifting mix pitch": 11, "finishing the vocal": 12, "exporting singer tracks": 12,
            "mixing": 13, "polishing the mix": 13, "exporting": 13, "exporting stems": 13,
        }.get(stage.casefold())

    def _restart_candidates(self, folder, cutoff):
        finished = {item.name.removeprefix("replacement-") for item in folder.glob("replacement-*.wav")}
        for path in folder.iterdir():
            if (path.name.startswith("reference-") or not path.is_file()
                    or (path.suffix not in (".wav", ".flac") and path.name not in
                        ("guide-levels.json", "singer-turns.json", "mix-levels.json", "generated-metadata.json",
                         "lyrics-plan.json", "transform-vocal.json", "transform-backing.json", "transform-details.json")
                     and not path.name.endswith("-identity.json"))):
                continue
            rank = self._checkpoint_rank(path.name)
            if rank < cutoff or (cutoff >= 8 and any(path.name.endswith(stem) for stem in finished)):
                yield path, rank

    def _can_restart_stage(self, job, folder):
        phase = job.get("failed_stage")
        if not phase or job.get("status") != "failed" or not (folder / "recipe.json").is_file():
            return False
        if job["kind"] not in {"music", "vocals", "replace", "split", "split-replace", "remix"}:
            return False
        cutoff = self._restart_cutoff(phase)
        return cutoff is not None and any(
            rank > 0 and (path.suffix in {".wav", ".flac"} or path.name == "lyrics-plan.json")
            for path, rank in self._restart_candidates(folder, cutoff))

    def _restart_files(self, folder, target, stage):
        cutoff = self._restart_cutoff(stage)
        if cutoff is None:
            return None
        saved = []
        for path, rank in self._restart_candidates(folder, cutoff):
            self._preserve(path, target / path.name)
            if rank < cutoff:
                saved.append(rank)
        labels = ("downloaded", "generated", "separated", "high_pass", "dereverb", "denoise",
                  "low_pass", "restore", "prepared", "pitched", "converted", "mix_pitch", "finished")
        if not saved:
            return None
        latest = max(saved)
        return "lyrics" if latest == 0.5 else labels[latest]

    @staticmethod
    def _restore_music_steps(settings, conditioning=None, receipt=None):
        """Old Fast jobs saved the slider value even when the renderer limited it to eight."""
        layers = [settings, (conditioning or {}).get("inference"), (receipt or {}).get("inference")]
        profile = next((layer["music_profile"] for layer in reversed(layers)
                        if layer and layer.get("music_profile")), None)
        if profile == "compact":
            for layer in layers:
                if layer and type(layer.get("steps")) is int and 8 < layer["steps"] <= 20:
                    layer["steps"] = 8

    async def recover_job(self, identifier, resume, source_factory=None, *, restart_stage=False):
        job = self._job(identifier)
        if job.get("retry_inputs_removed"):
            raise ValueError("This render's private retry copies were removed. Start a new render from its available audio.")
        polish = job.get("mastering_result") or {}
        if (resume or restart_stage) and job.get("dry_result") and polish.get("preset") and job["status"] in {
            "failed", "cancelled"
        }:
            return await self.submit_mastering(identifier, polish["preset"])
        if job["status"] not in ("failed", "cancelled", "completed") or (resume and job["status"] == "completed"):
            raise ValueError("Choose a finished or stopped job to try again.")
        if identifier in self.retries or any(
                row.get("parent_job_id") == identifier and row["status"] in ("queued", "running")
                for row in self.versions(identifier)):
            raise ValueError("A retry or resume is already running for this job.")
        folder = self._recovery_folder(identifier)
        if not (folder / "recipe.json").is_file():
            raise ValueError("This older job did not save its inputs. Start it again from the available results.")
        saved_checkpoint = job.get("resume_stage")
        if (restart_stage and job["status"] == "failed" and job["kind"] in TRANSFORM_KINDS
                and saved_checkpoint == "generated" and (folder / "transform-generated.wav").is_file()):
            # An older browser tab can still request this alias for resume.
            resume, restart_stage = True, False
        if resume and not saved_checkpoint:
            raise ValueError("This job has no saved processing step. Use Retry from start.")
        phase = job.get("failed_stage") if restart_stage and job["status"] == "failed" else None
        if restart_stage and not self._can_restart_stage(job, folder):
            raise ValueError("This job has no earlier processing to reuse for a stage restart. Use Retry from start.")
        recipe = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))
        self.retries.add(identifier)
        subset = None
        try:
            if recipe["kind"] == "audio-import" and self.youtube_loader:
                return self.submit_youtube_upload(recipe["youtube"], self.youtube_loader(recipe["youtube"]), retry_of=identifier)
            previous = folder if resume else None
            checkpoint = saved_checkpoint if resume else None
            if recipe["kind"] == "music-transform":
                self._restore_music_steps(recipe["settings"], recipe.get("conditioning"), recipe.get("conditioning_receipt"))
                return await self.submit_transform(recipe["operation"], recipe["sources"], recipe["settings"],
                                                   version_name=job.get("version_name", ""), retry_of=identifier,
                                                   resume_from=previous, resume_stage=checkpoint,
                                                   conditioning=recipe.get("conditioning"),
                                                   lrc_granularity=recipe.get("lrc_granularity"))
            if phase:
                self.restart_phases[identifier] = phase
                subset = TemporaryDirectory(prefix="restart-stage-", dir=self.recovery)
                previous = Path(subset.name)
                checkpoint = self._restart_files(folder, previous, phase)
            if recipe["kind"] == "split-replace":
                takes = {name: None if name in recipe.get("pitch_only", ()) else folder / f"reference-{name}"
                         for name in recipe["tracks"]}
                return await self.submit_singer_replacement(
                    recipe["split"], takes, recipe["pitches"], recipe["pitch_sources"],
                    retry_of=identifier, resume_from=previous,
                    resume_stage=checkpoint,
                    voice_details=recipe.get("voices"), processing_device=recipe.get("device"),
                    processing_settings=recipe.get("processing"),
                    base_version_id=recipe.get("base_version_id"),
                    mix_settings=recipe.get("mix_settings"),
                    conversion=recipe.get("conversion"),
                )
            if recipe["kind"] == "vocal-masks":
                return await self.submit_vocal_masks(recipe["source_job"], recipe["masks"],
                                                     version_name=job.get("version_name", ""), retry_of=identifier)
            if recipe["kind"] == "remix":
                return await self.submit_remix(recipe["source_job"], recipe["mix_settings"], recipe["stem"],
                                               version_name=job.get("version_name", ""),
                                               retry_of=identifier, resume_from=previous, resume_stage=checkpoint)
            if recipe["kind"] == "mastering":
                return await self.submit_mastering(recipe["source_job"], recipe["mastering"],
                                                   version_name=job.get("version_name", ""), retry_of=identifier,
                                                   stem=recipe.get("stem"))
            saved_source = None
            source_loader = None
            if recipe.get("downloaded"):
                candidate = folder / "downloaded.wav"
                if candidate.is_file() and not (phase and phase.casefold() in
                                                ("downloading youtube audio", "getting audio from youtube")):
                    saved_source = candidate
                elif recipe.get("youtube") and source_factory:
                    source_loader = source_factory(recipe["youtube"])
                else:
                    raise ValueError("The downloaded audio is missing. Start the job again with the original source.")
            if recipe["kind"] in ("music", "vocals", "replace"):
                if recipe["kind"] in ("music", "vocals"):
                    saved_spec = recipe["spec"]
                    self._restore_music_steps(saved_spec, saved_spec.get("conditioning"),
                                              saved_spec.get("conditioning_receipt"))
                take = folder / "reference-guide.wav" if recipe["reference"] else None
                return await self.submit(recipe["spec"], take, reference_language=recipe["reference_language"],
                                         retry_of=identifier, resume_from=previous,
                                         resume_stage=checkpoint,
                                         saved_source=saved_source, source_loader=source_loader,
                                         youtube_details=recipe.get("youtube"), youtube_metadata=recipe.get("youtube_metadata"),
                                         voice_details=recipe.get("voice_details"),
                                         retake_from=recipe.get("retake_from"), version_name=job.get("version_name", ""))
            if recipe["kind"] == "split":
                return self._submit_split(recipe["spec"], retry_of=identifier,
                                          resume_from=previous,
                                          resume_stage=checkpoint,
                                          saved_source=saved_source, source_loader=source_loader,
                                          youtube_details=recipe.get("youtube"), youtube_metadata=recipe.get("youtube_metadata"))
            if recipe["kind"] == "split-rerun":
                return await self.rerun_split(recipe["split"], recipe["stage"], recipe["options"], recipe["restoration"],
                                              retry_of=identifier, resume_from=previous,
                                              resume_stage=checkpoint)
            if recipe["kind"] == "pitch":
                take = folder / "reference-guide.wav" if recipe["reference"] else None
                return await self.submit_pitch(recipe["source_job"], recipe["stem"], recipe["settings"], take,
                                               retry_of=identifier, voice_details=recipe.get("voice_details"),
                                               reference_info=recipe.get("source"))
            if recipe["kind"] == "setup":
                return await self.setup(recipe["engine"], recipe["device"], retry_of=identifier)
            if recipe["kind"] == "lyric-timing":
                if not self.lyric_recognizer:
                    raise ValueError("Set up local speech recognition before retrying lyric timing.")
                transcribe, model = await asyncio.to_thread(self.lyric_recognizer, recipe["language"])
                return await self.submit_lyric_timing(
                    recipe["source_job"], recipe["target"], recipe["lyrics"], recipe["language"], transcribe, model,
                    granularity=recipe["granularity"], previous_job=recipe["previous_job"], region=recipe["region"],
                    upload_id=recipe["upload_id"], isolate=recipe["isolate"], retry_of=identifier)
            if recipe["kind"] == "video":
                from . import quick_video

                options = recipe["video_options"]
                images = [(folder / f"image-{index:02}.jpg").read_bytes() for index in range(options["image_count"])]
                animation = {key: options[key] for key in quick_video.DEFAULTS if key in options}
                return await self.submit_video(images, options["mode"], options["position"], options["transition"],
                                               recipe["upload_id"], recipe["source_job"], recipe["stem"],
                                               retry_of=identifier, image_names=options.get("image_names"),
                                               version_name=job.get("version_name") or "",
                                               lyrics=recipe.get("lyrics"),
                                               crop=options.get("crop"),
                                               trim=options.get("trim"),
                                               lyric_marker=(folder / "image-lyric-marker.bin").read_bytes()
                                               if options.get("custom_lyric_marker") else None, **animation)
            if recipe["kind"] == "video-crop":
                return await self.submit_video_crop(
                    recipe["source_job"], recipe["video_options"]["crop"],
                    retry_of=identifier, snapshot=folder / "reference-video.mp4", version_name=job.get("version_name") or "")
            if recipe["kind"] == "video-trim":
                return await self.submit_video_trim(
                    recipe["source_job"], recipe["video_options"]["trim"],
                    retry_of=identifier, snapshot=folder / "reference-video.mp4", version_name=job.get("version_name") or "")
            if recipe["kind"] == "video-edit":
                options = recipe["video_options"]
                return await self.submit_video_edit(
                    recipe["source_job"], crop=options.get("crop"), trim=options.get("trim"),
                    retry_of=identifier, snapshot=folder / "reference-video.mp4", version_name=job.get("version_name") or "")
            raise ValueError("This job does not have a saved retry recipe.")
        finally:
            if subset is not None:
                subset.cleanup()
            self.restart_phases.pop(identifier, None)
            self.retries.discard(identifier)

    async def recover_interrupted(self, source_factory):
        """Requeue jobs interrupted by shutdown in their original order."""
        waiting, self.interrupted = self.interrupted, []
        for _, identifier, resume in sorted(waiting):
            try:
                await self.recover_job(identifier, resume, source_factory)
            except (OSError, ValueError, RuntimeError) as error:
                logger.warning("Akustia could not requeue interrupted job %s: %s", identifier, error)
            state = self._job(identifier)
            if state.pop("requeue_on_start", None):
                self._persist(state)

    def _enqueue(self, kind: str, run, *, engine: str | None = None, identifier: str | None = None,
                 vocal_restoration: str | None = None, vocal_processing: dict | None = None,
                 vocal_stages: dict | None = None, singer_split: dict | None = None,
                 parent_job_id: str | None = None, pitch_origin: dict | None = None,
                 rerun_from: str | None = None, version_name: str = "", retry_of: str | None = None,
                 resume_stage: str | None = None, assignment: dict | None = None,
                 mix_settings: dict | None = None, pre_swap_pitch: float | None = None) -> dict:
        self._check_capacity()
        identifier = identifier or uuid4().hex
        state = {"id": identifier, "kind": kind, "status": "queued", "phase": "Queued",
                 "message": "Waiting for the audio worker.", "progress": None, "artifacts": [],
                 "created_at": _now()}
        self._log_stage(state)
        if parent_job_id is not None:
            parent = self._job(parent_job_id)
            state.update(parent_job_id=parent_job_id, song_job_id=parent.get("song_job_id") or parent_job_id)
        if pitch_origin is not None:
            state["pitch_origin"] = pitch_origin
        if rerun_from is not None:
            state["rerun_from"] = rerun_from
        if assignment is not None:
            state["assignment"] = assignment
        if mix_settings is not None:
            state["mix_settings"] = mix_settings
        if pre_swap_pitch is not None:
            state.update(pre_swap_pitch=pre_swap_pitch, pre_swap_pitch_editable=True)
        if retry_of:
            state["recovery_action"] = "resume" if resume_stage else "retry"
            if retry_of in self.restart_phases:
                state.update(recovery_action="stage", restart_stage=self.restart_phases[retry_of])
        if (self._recovery_folder(identifier) / "recipe.json").is_file():
            state["retry_available"] = True
        if resume_stage:
            state["resume_stage"] = resume_stage
        if version_name:
            state["version_name"] = self._version_name(version_name)
        if engine is not None:
            state["engine"] = engine
        if vocal_restoration is not None:
            state["vocal_restoration"] = vocal_restoration
        if vocal_processing is not None:
            state["vocal_processing"] = vocal_processing
        if vocal_stages is not None:
            state["vocal_stages"] = vocal_stages
        if singer_split is not None:
            state["singer_split"] = singer_split
        if assignment is not None and kind != "setup":
            state["render_details"] = self._render_details(state)
        self._render_budget(state)
        self._persist(state)
        stop = self.stops[identifier] = Event()
        self.queue.put_nowait((state, run, stop))
        if self.runner is None or self.runner.done():
            self.runner = asyncio.create_task(self._dispatch())
        return dict(state)

    def _transform_inputs(self, sources, path_overrides=()):
        import soundfile as sf

        paths, labels = [], []
        for index, source in enumerate(sources):
            origin = None
            override = path_overrides[index] if index < len(path_overrides) else None
            if source.get("upload_id"):
                info = self._upload_details(source["upload_id"])
                name = info.get("file_name", "Uploaded audio")
                origin = info.get("origin")
                path = override or self._upload(source["upload_id"])
            else:
                job = self._job(source["job_id"]) if not override else None
                name = (job.get("version_name") or self._video_song_title(job) if job else None) or LABELS.get(source["name"], "Audio result")
                path = override or self.asset(source["job_id"], source["name"])
            try:
                audio = sf.info(str(path))
            except (OSError, RuntimeError) as error:
                raise ValueError("A selected track could not be decoded. Import it again as WAV or FLAC.") from error
            if audio.frames < 1 or audio.samplerate < 1 or not 1 <= audio.channels <= 8:
                raise ValueError("Choose a readable mono or multichannel audio recording.")
            paths.append(path)
            label = {**source, "file_name": name, "duration": round(audio.duration, 4)}
            if origin:
                label["origin"] = origin
            labels.append(label)
        return paths, labels

    def _resolve_conditioning(self, workflow, prompt, lyrics, options, references, paths, defaults, rewrite_result):
        from . import conditioning

        fields = conditioning.MUSICAL - (options.get("musical") or {}).keys()
        if workflow == "cover":
            fields |= {"bpm", "key_scale"}
        extracted = {}
        if references:
            def asset_signature(path):
                stat = path.stat()
                return str(path.resolve()), stat.st_size, stat.st_mtime_ns

            key = (json.dumps(references, sort_keys=True), tuple(map(asset_signature, paths)), frozenset(fields))
            with self.reference_metadata_lock:
                cached = self.reference_metadata.get(key)
                if cached is not None:
                    self.reference_metadata.move_to_end(key)
            if cached is None:
                with TemporaryDirectory(prefix="reference-metadata-", dir=self.work) as temporary:
                    cached = conditioning.extract_primary(self, references, paths, Path(temporary), Event(), fields=fields)
                with self.reference_metadata_lock:
                    self.reference_metadata[key] = cached
                    if len(self.reference_metadata) > 16:
                        self.reference_metadata.popitem(last=False)
            extracted = dict(cached)
            if workflow in {"music", "vocals", "cover", "mashup"} and not (
                    MIN_GENERATION_DURATION <= extracted.get("duration_seconds", 0) <= 240):
                extracted.pop("duration_seconds", None)
        return conditioning.prepare(workflow, prompt, lyrics, options, extracted=extracted, defaults=defaults,
                                    rewrite_result=rewrite_result)

    def _transform_defaults(self, workflow, settings, options):
        from . import ace018

        if workflow != "vocal2bgm" or "accompaniment_mode" in settings:
            return settings
        inference = (options or {}).get("inference") or {}
        profile = inference.get("music_profile") or settings.get("music_profile")
        if not profile and hasattr(self.engines, "runtime"):
            profile = ace018.preferred_profile(self.engines, device=settings.get("device"))
        mode = "complete" if profile in {"base", "xl-base"} else "guide"
        return {**settings, "accompaniment_mode": mode}

    @staticmethod
    def _transform_conditioning_options(recipe, settings, options):
        from . import conditioning, music_transform

        for field, name in {"bpm": "bpm", "key_scale": "keyscale", "time_signature": "timesignature",
                            "duration_seconds": "duration"}.items():
            if settings.get(name) is not None:
                options["musical"].setdefault(field, settings[name])
        for key in sorted(conditioning.INFERENCE - {"strengths"}):
            if key in recipe and key in settings:
                options["inference"].setdefault(key, recipe[key])
        defaults = {"instrumental": recipe.get("instrumental", False),
                    "accompaniment_mode": recipe.get("accompaniment_mode"), "device": recipe.get("device", "auto")}
        context = {key: recipe[key] for key in ("strength", "start_time", "end_time", "crossfade", "context",
                    "cover_mode", "accompaniment_tracks", "normalize_inputs", "auto_align", "extract_vocals",
                    "backing_cleanup", "timing_cues", *sorted(music_transform.MORPH_CONTROLS))
                   if key in recipe}
        return defaults, context

    def _conditioning_key(self, workflow, prompt, lyrics, options, references, paths, defaults, context):
        from . import conditioning

        selection = getattr(self.engines, "validate_music_profile", None)
        resolved = None
        if selection:
            with suppress(OSError, RuntimeError, ValueError):
                resolved = selection({**options["inference"], "device": defaults.get("device", "auto"),
                                      "accompaniment_mode": defaults.get("accompaniment_mode")}, task=workflow)
        return conditioning.preparation_key(workflow, prompt, lyrics, options, references, paths, defaults,
                                            context, resolved)

    def _approved_conditioning(self, identifier, workflow, prompt, lyrics, options, references, paths, defaults, context):
        from .conditioning import ConditioningError

        key = self._conditioning_key(workflow, prompt, lyrics, options, references, paths, defaults, context)
        with self.reference_metadata_lock:
            entry = getattr(self, "_conditioning_previews", {}).get(identifier)
        if entry and entry[0] > time.monotonic() and entry[1] == key:
            return entry[2]
        raise ConditioningError("conditioning_preview_changed", "Preview these settings again. The earlier approval expired or the inputs changed.")

    def preview_conditioning(self, workflow, prompt, lyrics, options, *, rewrite_result=None, defaults=None,
                             settings=None, remember=False, check_setup=False):
        from . import conditioning

        options = conditioning.parse_options(options)
        references = conditioning.parse_references(workflow, options.get("references", []))
        paths, _ = self._transform_inputs(references)
        defaults = {"duration_seconds": 30, "language": options["musical"].get("language", "auto"),
                    "instrumental": False, "device": "auto",
                    **(defaults or {})} if workflow in {"music", "vocals"} else (defaults or {})
        context = {}
        recipe = None
        if settings is not None:
            from . import music_transform

            settings = {**settings, "prompt": prompt, "lyrics": lyrics}
            settings = self._transform_defaults(workflow, settings, options)
            recipe = music_transform.parse_transform(workflow, references, settings)
            defaults, context = self._transform_conditioning_options(recipe, settings, options)
        receipt = self._resolve_conditioning(workflow, prompt, lyrics, options, references, paths, defaults, rewrite_result)
        if recipe is not None:
            resolved_recipe = conditioning.apply(recipe, receipt)
            resolved_recipe["inference_max_seconds"] = music_transform.MAX_ACCELERATED_SECONDS
            if selection := getattr(self.engines, "validate_music_profile", None):
                if check_setup:
                    profile = selection({**resolved_recipe, "duration": None}, task=workflow)
                    resolved_recipe["inference_max_seconds"] = profile["max_seconds"]
                else:
                    with suppress(OSError, RuntimeError):
                        profile = selection({**resolved_recipe, "duration": None}, task=workflow)
                        resolved_recipe["inference_max_seconds"] = profile["max_seconds"]
            music_transform.validate_sources(resolved_recipe, paths)
            if defaults.get("accompaniment_mode") == "complete":
                from .music_transform_inference import accompaniment_tracks

                selected_tracks = recipe.get("accompaniment_tracks")
                receipt["accompaniment_tracks"] = accompaniment_tracks(receipt["caption"], selected_tracks)
                receipt["accompaniment_tracks_source"] = "selected" if selected_tracks else "automatic"
        if not remember:
            return receipt
        key = self._conditioning_key(workflow, prompt, lyrics, options, references, paths, defaults, context)
        identifier = uuid4().hex
        with self.reference_metadata_lock:
            if not hasattr(self, "_conditioning_previews"):
                self._conditioning_previews = OrderedDict()
            self._conditioning_previews[identifier] = (time.monotonic() + 900, key, receipt)
            if len(self._conditioning_previews) > 24:
                self._conditioning_previews.popitem(last=False)
        return {**receipt, "preview_id": identifier}

    async def submit_transform(self, operation, sources, settings, *, version_name="", retry_of=None,
                               resume_from=None, resume_stage=None, conditioning=None, rewrite_result=None,
                               lrc_granularity=None):
        from . import music_transform

        self._check_capacity()
        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.")
        settings = self._transform_defaults(operation, settings, conditioning)
        recipe = music_transform.parse_transform(operation, sources, settings)
        self._require_mastering(recipe)
        saved = self._recovery_folder(retry_of) if retry_of else None
        snapshots = [saved / f"reference-track-{index:02}{Path(row.get('name') or 'upload.wav').suffix}"
                     for index, row in enumerate(sources)] if saved else []
        overrides = [path if path.is_file() else None for path in snapshots]
        paths, labels = await asyncio.to_thread(self._transform_inputs, recipe["sources"], overrides)
        previous_recipe = {}
        if saved:
            previous_recipe = json.loads((saved / "recipe.json").read_text(encoding="utf-8"))
            labels = previous_recipe.get("labels", labels)
        receipt = previous_recipe.get("conditioning_receipt")
        if receipt:
            self._restore_music_steps(settings, conditioning, receipt)
        if conditioning is not None or receipt is not None:
            from . import conditioning as controls

            options = controls.parse_options({key: value for key, value in (conditioning or {}).items() if key != "approved_preview"})
            references = controls.parse_references(operation, sources)
            defaults, context = self._transform_conditioning_options(recipe, settings, options)
            if receipt is None:
                raw_prompt, raw_lyrics = settings.get("prompt", ""), settings.get("lyrics", "")
                if approved := (conditioning or {}).get("approved_preview"):
                    receipt = await asyncio.to_thread(self._approved_conditioning, approved, operation, raw_prompt,
                                                      raw_lyrics, options, references, paths, defaults, context)
                else:
                    receipt = await asyncio.to_thread(self._resolve_conditioning, operation, raw_prompt,
                                                      raw_lyrics, options, references, paths, defaults, rewrite_result)
            recipe = controls.apply(recipe, receipt)
        if operation == "vocal2bgm" and recipe.get("accompaniment_mode") == "complete":
            from .music_transform_inference import accompaniment_tracks

            selected_tracks = recipe.get("accompaniment_tracks")
            recipe["accompaniment_tracks_source"] = "selected" if selected_tracks else "automatic"
            recipe["accompaniment_tracks"] = accompaniment_tracks(recipe["prompt"], selected_tracks)
        if lrc_granularity:
            if lrc_granularity not in ("line_level", "word_level") or recipe.get("instrumental") or operation == "vocal2bgm":
                raise ValueError("Choose a sung render to export synchronized lyrics.")
            recipe["lrc_granularity"] = lrc_granularity
        music_engine = "ace-step"
        music_profile = None
        if hasattr(self.engines, "validate_music_profile"):
            from .music_transform_inference import validate_inference

            selected = await asyncio.to_thread(validate_inference, self.engines, recipe)
            recipe["inference_max_seconds"] = selected["max_seconds"]
            music_profile = selected["profile"]
            if selected.get("ace_version"):
                recipe.update(ace_version=selected["ace_version"], music_profile=music_profile)
                settings = {**settings, "music_profile": music_profile}
            if selected["profile"] in ("base", "xl-base", "xl-sft"):
                music_engine += "-" + selected["profile"]
        await asyncio.to_thread(music_transform.validate_sources, recipe, paths)
        requires_isolation = operation == "vocal2bgm" and recipe["extract_vocals"]
        original_vocal = None
        vocal_gain = 0.
        if requires_isolation:
            primary = recipe["sources"][0]
            if saved is not None:
                saved_vocal = saved / "reference-transform-vocal.wav"
                if saved_vocal.is_file() and not saved_vocal.is_symlink():
                    original_vocal = saved_vocal
            if (original_vocal is None and primary.get("job_id") and primary.get("name") == "mix.wav"
                    and not primary.get("start_time") and not primary.get("end_time")):
                stems = await asyncio.to_thread(self._linked_mix_stems, primary, paths[0])
                if stems:
                    original_vocal, vocal_gain = stems[0], stems[2][0]
        ready = {engine["id"] for engine in self.engines.catalog() if engine["ready"]}
        cleanup_backing = False
        if operation == "vocal2bgm":
            if recipe.get("accompaniment_mode") == "complete":
                cleanup_backing = True
            elif "backing_cleanup_applied" in previous_recipe:
                cleanup_backing = previous_recipe["backing_cleanup_applied"]
            else:
                choice = recipe["backing_cleanup"]
                cleanup_backing = choice == "on" or (choice == "auto" and SEPARATION_ENGINE in ready)
            recipe["backing_cleanup_applied"] = cleanup_backing
        needs_separator = cleanup_backing or (requires_isolation and original_vocal is None)
        required = (music_engine, SEPARATION_ENGINE) if needs_separator else (music_engine,)
        missing = [ENGINE_NAMES[engine] for engine in required if engine not in ready]
        if missing:
            raise ValueError("Set up " + ", ".join(missing) + " before starting this job.")
        identifier = uuid4().hex
        recovery_recipe = {"kind": "music-transform", "operation": operation, "sources": sources,
                           "settings": {**settings, "seed": recipe["seed"]}, "labels": labels,
                           "conditioning": ({key: value for key, value in conditioning.items() if key != "approved_preview"}
                                            if conditioning is not None else None), "conditioning_receipt": receipt,
                           "lrc_granularity": lrc_granularity}
        if operation == "vocal2bgm":
            recovery_recipe["backing_cleanup_applied"] = cleanup_backing
        recovery = self._save_recovery(identifier, recovery_recipe, {}, resume_from)
        try:
            snapshots = [recovery / f"reference-track-{index:02}.{path.suffix.lstrip('.')}" for index, path in enumerate(paths)]
            for path, copy in zip(paths, snapshots):
                self._preserve(path, copy)
            linked_vocal = None
            if original_vocal is not None:
                linked_vocal = recovery / "reference-transform-vocal.wav"
                self._copy_linked_stem(original_vocal, linked_vocal, vocal_gain)
            assignment = {key: value for key, value in recipe.items() if key not in ("sources", "kind")}
            if conditioning is not None:
                assignment["conditioning"] = conditioning
            assignment.update(sources=labels, file_name=labels[0]["file_name"] if len(labels) == 1 else None)
            parent = sources[0].get("job_id") if operation != "mashup" else None

            def render(work, report, stop):
                options = {"linked_vocal": linked_vocal} if linked_vocal else {}
                names = music_transform.render_transform(self, recipe, snapshots, work, report, stop, recovery=recovery, **options)
                return self._polish_mix(work, names, recipe, report, stop)

            return self._enqueue(operation, render, identifier=identifier, version_name=version_name,
                                 parent_job_id=retry_of or parent, retry_of=retry_of, resume_stage=resume_stage,
                                 assignment=assignment)
        except BaseException:
            shutil.rmtree(recovery)
            raise

    async def setup(self, engine: str, device: str = "auto", *, retry_of=None) -> dict:
        if engine not in ENGINE_NAMES:
            raise ValueError("Choose an available model.")
        if device not in DEVICES:
            raise ValueError("Choose a supported device for the model.")
        if any(item.get("engine") == engine and item["id"] in self.stops for item in self.jobs()):
            raise RuntimeError("This model already has a setup job.")

        def install(work, report, stop):
            self.engines.setup(engine, device, report, stop)
            return []

        job_id = uuid4().hex
        recipe = {"kind": "setup", "engine": engine, "device": device}
        folder = self._save_recovery(job_id, recipe, {})
        try:
            return self._enqueue("setup", install, engine=engine, identifier=job_id, parent_job_id=retry_of,
                                 retry_of=retry_of, assignment=self._assignment(recipe))
        except BaseException:
            shutil.rmtree(folder)
            raise

    quick_video_timeline_available = True
    quick_video_crop = True
    quick_video_trim = True
    quick_video_edit = True
    vocal_masks = True

    @staticmethod
    def video_timeline(duration, image_count, mode, transition):
        from .quick_video import timeline

        return timeline(duration, image_count, mode, transition)

    def _check_video_capacity(self, duration, images):
        reserve = 512 * 1024**2 + round(duration * 1.5 * 1024**2) + sum(map(len, images))
        if shutil.disk_usage(self.work).free < reserve:
            raise ValueError(f"Free at least {(reserve + 1024**2 - 1) // 1024**2} MB for this video render.")

    async def submit_video(self, images, mode, position, transition, upload_id, job_id, name, *, retry_of=None,
                           image_names=None, motion="none", motion_speed="normal", bounce_size=20,
                           background="#161616", aspect="landscape", version_name="", lyrics=None, lyric_marker=None,
                           audio_motion_strength=45, visualizer="none", visualizer_palette="ice",
                           visualizer_position="lower", background_only=False, crop=None, trim=None):
        from . import lyric_overlay, quick_video

        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.")
        animation = {"motion": motion, "motion_speed": motion_speed, "bounce_size": bounce_size,
                     "background": background, "aspect": aspect, "audio_motion_strength": audio_motion_strength,
                     "visualizer": visualizer, "visualizer_palette": visualizer_palette,
                     "visualizer_position": visualizer_position, "background_only": background_only}
        crop = quick_video.normalize_crop(crop)
        if crop:
            animation["crop"] = crop
        quick_video.validate(mode, position, transition, images, **animation)
        if upload_id and not (job_id or name):
            source = self._upload(upload_id)
        elif not upload_id and job_id and name and Path(name).suffix.lower() in VIDEO_AUDIO_SUFFIXES:
            source = self.asset(job_id, name)
        else:
            raise ValueError("Choose an MP3, WAV or FLAC track for your video.")

        duration = await asyncio.to_thread(self._lyric_audio_duration, source)
        trim = quick_video.normalize_trim(trim, duration)
        if trim:
            animation["trim"] = trim
        timeline = self.video_timeline(duration, len(images), mode, transition)
        self._check_video_capacity(duration, images)
        if lyrics is not None or lyric_marker is not None:
            lyrics = lyric_overlay.validate(lyrics, lyric_marker, duration=duration)
            animation.update(lyrics=lyrics, lyric_marker=lyric_marker)

        def export(work, report, stop):
            self._check_video_capacity(duration, images)
            report("Preparing video", 5, "Preparing the audio and images.")
            guide = work / "track.wav"
            frames = self._wav(source, guide, stop)
            return quick_video.render(self._media, guide, frames / RATE, images,
                                      mode, position, transition, work, stop, report=report,
                                      verify=quick_video._verify_video, **animation)

        identifier = uuid4().hex
        video_options = {"mode": mode, "position": position, "transition": transition,
                         "image_count": len(images), "image_names": image_names, "timeline": timeline,
                         **{key: animation[key] for key in quick_video.DEFAULTS}}
        if crop:
            video_options["crop"] = crop
        if trim:
            video_options["trim"] = trim
        if lyrics is not None:
            video_options.update(lyric_lines=len(lyrics["lines"]), lyric_effect=lyrics["style"]["effect"],
                                 lyric_timing_digest=sha256(json.dumps(lyrics, sort_keys=True, ensure_ascii=False)
                                                            .encode("utf-8")).hexdigest(),
                                 custom_lyric_marker=lyric_marker is not None)
        recipe = {"kind": "video", "source": self._upload_details(upload_id), "upload_id": upload_id,
                  "source_job": job_id, "stem": name,
                  "lyrics": lyrics, "video_options": video_options}
        folder = self._save_recovery(identifier, recipe, {})
        try:
            for index, image in enumerate(images):
                (folder / f"image-{index:02}.jpg").write_bytes(image)
            if lyric_marker is not None:
                (folder / "image-lyric-marker.bin").write_bytes(lyric_marker)
            return self._enqueue("video", export, identifier=identifier, parent_job_id=retry_of or job_id,
                                 retry_of=retry_of, version_name=version_name, assignment=self._assignment(recipe))
        except BaseException:
            shutil.rmtree(folder)
            raise

    async def submit_video_crop(self, job_id, crop, *, version_name="", retry_of=None, snapshot=None):
        from . import quick_video

        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.")
        crop = quick_video.normalize_crop(crop)
        if crop is None:
            raise ValueError("Make the crop smaller than the full frame before saving a cropped copy.")
        return await self._submit_video_edit(job_id, "crop", crop, quick_video.render_crop,
                                             version_name=version_name, retry_of=retry_of, snapshot=snapshot)

    async def submit_video_trim(self, job_id, trim, *, version_name="", retry_of=None, snapshot=None):
        from . import quick_video

        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.")
        return await self._submit_video_edit(job_id, "trim", trim, quick_video.render_trim,
                                             version_name=version_name, retry_of=retry_of, snapshot=snapshot)

    async def submit_video_edit(self, job_id, *, crop=None, trim=None, version_name="", retry_of=None, snapshot=None):
        from . import quick_video

        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.")
        settings = {}
        if crop := quick_video.normalize_crop(crop):
            settings["crop"] = crop
        if trim is not None:
            settings["trim"] = trim
        if not settings:
            raise ValueError("Change the frame or time range before saving an edited copy.")
        return await self._submit_video_edit(job_id, "edit", settings, quick_video.render_edit,
                                             version_name=version_name, retry_of=retry_of, snapshot=snapshot)

    async def _submit_video_edit(self, job_id, edit, settings, render, *, version_name, retry_of, snapshot):
        from . import quick_video

        parent = self._job(job_id)
        if parent["kind"] != "video" or parent["status"] != "completed":
            raise ValueError(f"Choose a finished Quick Video to {edit}.")
        if snapshot is not None:
            if not snapshot.is_file() or snapshot.is_symlink() or snapshot.resolve() != snapshot:
                raise FileNotFoundError(f"The saved video for this {edit} is missing.")
            source = snapshot
        else:
            source = self.asset(job_id, "quick-video.mp4")
        if edit == "trim" or edit == "edit" and "trim" in settings:
            info = await asyncio.to_thread(quick_video.inspect_video, self._media, source, Event())
            trim = quick_video.normalize_trim(settings if edit == "trim" else settings["trim"], info["duration"])
            if trim is None and (edit == "trim" or "crop" not in settings):
                raise ValueError("Choose a shorter timeframe before saving a trimmed copy.")
            if edit == "trim":
                settings = trim
            elif trim is None:
                settings.pop("trim")
            else:
                settings["trim"] = trim
        self._check_capacity()
        reserve = 512 * 1024**2 + 2 * source.stat().st_size

        def check_space():
            if shutil.disk_usage(self.work).free < reserve:
                required_mb = (reserve + 1024**2 - 1) // 1024**2
                description = {"crop": "cropped", "trim": "trimmed", "edit": "edited"}[edit]
                raise ValueError(f"Free at least {required_mb} MB to save the {description} video.")

        check_space()
        identifier = uuid4().hex
        video_options = settings if edit == "edit" else {edit: settings}
        recipe = {"kind": f"video-{edit}", "source_job": job_id, "stem": "quick-video.mp4",
                  "video_options": {**video_options, f"{edit}_only": True}}
        folder = self._save_recovery(identifier, recipe, {})
        retained = folder / "reference-video.mp4"

        def export(work, report, stop):
            check_space()
            return render(self._media, retained, settings, work, stop, report=report)

        try:
            copy = asyncio.create_task(asyncio.to_thread(self._preserve, source, retained))
            try:
                await asyncio.shield(copy)
            except asyncio.CancelledError:
                with suppress(OSError):
                    await copy
                raise
            return self._enqueue("video", export, identifier=identifier, parent_job_id=retry_of or job_id,
                                 retry_of=retry_of, version_name=version_name, assignment=self._assignment(recipe))
        except BaseException:
            shutil.rmtree(folder)
            raise

    def _load_source(self, loader, work, report, stop):
        acquired = loader(work / "youtube", report, stop)
        metadata = {}
        if isinstance(acquired, tuple):
            acquired, metadata = acquired
            metadata = self._render_fields(metadata, ("title", "start", "end", "video_duration"))
        track = work / "youtube-track.wav"
        frames = self._wav(acquired, track, stop)
        return track, {**metadata, "duration": frames / RATE}

    @staticmethod
    def _preparation_settings(spec):
        restoration = spec.get("vocal_restoration", DEFAULT_RESTORATION)
        if not isinstance(restoration, str) or restoration not in RESTORATION_ENGINES:
            raise ValueError("Choose Fast, Balanced, or Slow vocal restoration.")
        stages = {"echo": False, "high_pass": True, "dereverb": True, "denoise": True, "low_pass": True, "restore": True}
        overrides = spec.get("vocal_stages", {})
        if (not isinstance(overrides, dict) or not overrides.keys() <= stages.keys()
                or any(type(value) is not bool for value in overrides.values())):
            raise ValueError("Choose which vocal preparation steps to enable.")
        effective = {**stages, **overrides}
        if not effective["echo"]:
            effective.pop("echo")
        return effective, restoration

    @staticmethod
    def _preparation_engines(stages, restoration, cached=()):
        return [engine for key, engine, asset in (
            ("dereverb", DEREVERB_ENGINE, "vocal-stage-dereverb.wav"),
            ("denoise", ENHANCEMENT_ENGINE, "vocal-stage-denoise.wav"),
            ("restore", restoration, "vocal-stage-restoration.wav"),
        ) if stages[key] and asset not in cached]

    def _prepare_stages(self, source, out, frames, stages, restoration, start, end, report, stop, assets, recovery=None,
                        borrowed=None):
        order = (
            ("echo", "echo", "Checking for a repeated vocal echo."),
            ("high_pass", "high-pass", "Applying the 95 Hz high-pass."),
            ("dereverb", "dereverb", "Removing stereo reverb."),
            ("denoise", "denoise", "Reducing vocal noise."),
            ("low_pass", "low-pass", "Applying the 17 kHz low-pass."),
            ("restore", "restoration", "Restoring the vocal before conversion."),
        )
        enabled = [step for step in order if stages.get(step[0])]
        for index, (key, name, message) in enumerate(enabled):
            first = start + index * (end - start) / len(enabled)
            last = start + (index + 1) * (end - start) / len(enabled)
            phase = {"echo": "Checking repeat echo", "low_pass": "Low-pass filter", "high_pass": "High-pass filter",
                     "dereverb": "Removing stereo reverb", "denoise": "Reducing vocal noise",
                     "restore": "Restoring guide"}[key]
            report(phase, round(first), message)
            target = out / f"vocal-stage-{name}.wav"

            def progress(_stage, percent, detail):
                value = None if percent is None else round(first + (last - first) * percent / 100)
                report(phase, value, detail)

            saved = recovery / target.name if recovery else None
            model = {"restore": restoration, "dereverb": DEREVERB_ENGINE, "denoise": ENHANCEMENT_ENGINE}.get(key, key)
            identity = self.stage_fingerprint(model, {"frames": frames}, source) if recovery else None
            reusable = saved and self._matches_stage(recovery, target.stem, identity, saved)
            if reusable:
                self._preserve(saved, target)
            elif borrowed and target.name in borrowed:
                self._preserve(borrowed[target.name], target)
            elif key in ("echo", "high_pass", "low_pass"):
                details = self.prepare_conversion_vocal(source, target, stop, reduce_room_tail=False,
                                                         detect_echo=key == "echo", high_pass=key == "high_pass",
                                                         low_pass=key == "low_pass")
                if key == "echo":
                    report(phase, round(last), "Reduced a stable repeat echo." if details["echo_delay_ms"] is not None
                           else "No stable repeat echo was found. The input was kept.")
            elif key == "restore":
                self.engines.restore_vocal(restoration, source, target, progress, stop)
            elif key == "dereverb":
                self.engines.dereverb_vocal(source, target, progress, stop)
            else:
                self.engines.enhance_vocal(source, target, progress, stop)
            if _frames(target) != frames:
                raise ValueError("A vocal preparation step changed the track length.")
            if saved and not reusable:
                self._preserve(target, saved)
                self._record_stage(recovery, target.stem, identity, saved)
                report(phase, round(last), message, checkpoint=key)
            source = target
            assets.append(target.name)
        return source

    def _submit_split(self, spec, source_loader=None, *, retry_of=None, resume_from=None,
                      resume_stage=None, saved_source=None, youtube_details=None, youtube_metadata=None):
        options = vocal_split.settings(spec.get("singer_split", {}))
        prepare_only = spec.get("prepare_only") is True
        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.")
        if spec.get("rights_confirmed") is not True:
            raise ValueError("Confirm that you have permission to use the selected recording or voice.")
        selection = spec.get("source_result")
        previous = self._recovery_folder(retry_of) if retry_of else None
        source_details = self._upload_details(spec.get("source_id"))
        linked = None
        if selection:
            if source_loader or saved_source or spec.get("source_id"):
                raise ValueError("Choose one original audio source.")
            source, source_details = self._immutable_audio_result(
                selection, fallback=self._linked_snapshot(previous, "source", selection))
            if not options["isolated"]:
                linked = self._linked_mix_stems(selection, source, previous)
        else:
            source = None if source_loader else saved_source or self._upload(spec.get("source_id"))
        stages, restoration = self._preparation_settings(spec)
        required = set() if prepare_only else {vocal_split.ENGINE}
        if not options["isolated"] and not linked:
            required.add(SEPARATION_ENGINE)
        ready = {item["id"] for item in self.engines.catalog() if item["ready"]}
        required.update(self._preparation_engines(stages, restoration))
        if required - ready:
            raise ValueError("Set up the required audio tools before starting this job.")

        job_id = uuid4().hex
        effective = {**spec, "singer_split": options, "vocal_stages": stages}
        if stages["restore"]:
            effective["vocal_restoration"] = restoration
        else:
            effective.pop("vocal_restoration", None)
        recipe = {"kind": "split", "spec": effective, "downloaded": bool(source_loader or saved_source),
                  "source": source_details, "youtube": youtube_details,
                  "youtube_metadata": youtube_metadata}
        recovery = None
        if not source_loader or youtube_details:
            recovery = self._save_recovery(job_id, recipe, {}, resume_from)
            try:
                if saved_source is not None and not (recovery / "downloaded.wav").is_file():
                    self._preserve(saved_source, recovery / "downloaded.wav")
                if selection:
                    snapshot = self._linked_snapshot(recovery, "source", selection)
                    self._preserve(source, snapshot)
                    source = snapshot
                    linked = self._save_linked_stems(recovery, linked, source)
            except BaseException:
                shutil.rmtree(recovery)
                raise

        def run(work, report, stop):
            out = work / "out"
            current_recovery = recovery
            track = source
            if selection:
                track = self._normalize_linked_audio(track, work / "linked-source.wav", stop)
            if source_loader:
                track, observed = self._load_source(source_loader, work, report, stop)
                current_recovery = recovery or self._save_recovery(job_id, recipe, {})
                self._preserve(track, current_recovery / "downloaded.wav")
                recipe["youtube_metadata"] = observed
                self._write_recipe(current_recovery, recipe)
                report("Getting audio from YouTube", None, "Downloaded audio saved.", checkpoint="downloaded",
                       source_metadata=observed)
            frames = _frames(track)
            stems = []
            if options["isolated"]:
                vocals = track
            else:
                report("Separating vocals", 5, "Isolating the vocals and instrumental.")
                def separate_progress(stage, percent, detail):
                    report(stage, None if percent is None else round(8 + percent * 0.26), detail)
                vocals = out / "original-vocals.wav"
                backing_path = out / "backing.wav"
                prior_vocal = current_recovery / vocals.name
                prior_backing = current_recovery / backing_path.name
                identity = self.stage_fingerprint(SEPARATION_ENGINE, {}, track)
                if linked:
                    self._preserve(linked[0], vocals)
                    self._preserve(linked[1], backing_path)
                    report("Separating vocals", 30, "Reusing the vocal and backing from the selected render.")
                elif self._matches_stage(current_recovery, prior_vocal.stem, identity, prior_vocal, prior_backing):
                    self._preserve(prior_vocal, vocals)
                    self._preserve(prior_backing, backing_path)
                else:
                    raw, backing = self.engines.separate(track, work / "stems", separate_progress, stop)
                    self._wav(raw, vocals, stop, frames)
                    self._wav(backing, backing_path, stop, frames)
                    self._preserve(vocals, prior_vocal)
                    self._preserve(backing_path, prior_backing)
                    self._record_stage(current_recovery, prior_vocal.stem, identity, prior_vocal, prior_backing)
                    report("Separating vocals", None, "Separated stems saved.", checkpoint="separated")
                stems.extend(("original-vocals.wav", "backing.wav"))
            if options["isolated"]:
                preview = out / "vocal-stage-input.wav"
                shutil.copyfile(vocals, preview)
                stems.append(preview.name)
            prepared = self._prepare_stages(vocals, out, frames, stages, restoration, 35, 60, report, stop, stems, current_recovery)
            if prepare_only:
                stem = "singer-01.wav"
                self._preserve(prepared, out / stem)
                (out / "singer-layout.json").write_text(json.dumps({stem: [[0, frames]]}), encoding="utf8")
                report("Preparing vocal track", 95, "The vocal track is ready to listen to and edit.")
                return [stem, *stems]
            return [*self._split_vocal(prepared, work, options, report, stop, current_recovery, analysis_source=vocals), *stems]

        try:
            return self._enqueue("split", run, singer_split=options, vocal_stages=stages, identifier=job_id,
                                 parent_job_id=retry_of or (selection or {}).get("job_id"), retry_of=retry_of,
                                 resume_stage=resume_stage,
                                 vocal_restoration=restoration if stages["restore"] else None, assignment=self._assignment(recipe))
        except BaseException:
            if recovery:
                shutil.rmtree(recovery)
            raise

    def _split_vocal(self, vocals, work, options, report, stop, recovery, *, analysis_source=None):
        out = work / "out"
        analysis_source = analysis_source or vocals
        report("Finding singers", 61, "Identifying singers in the original vocal before cleanup.")
        def split_progress(stage, percent, detail):
            report(stage, None if percent is None else 61 + round(percent * .24), detail)
        saved = recovery / "singer-turns.json"
        identity = self.stage_fingerprint(vocal_split.ENGINE, options, analysis_source)
        if self._matches_stage(recovery, saved.stem, identity, saved):
            turns = json.loads(saved.read_text(encoding="utf8"))
        else:
            mono = work / "singer-input.wav"
            self._media(["-i", analysis_source, "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", mono], stop,
                         "Could not prepare the vocal track for analysis.")
            turns = self.engines.analyze_singers(mono, work / "turns.json", options, split_progress, stop)
            pending = work / saved.name
            pending.write_text(json.dumps(turns), encoding="utf8")
            pending.replace(saved)
            self._record_stage(recovery, saved.stem, identity, saved)
            report("Finding singers", 85, "Singer analysis saved.", checkpoint="analysis")
        report("Exporting singer tracks", 88, "Preparing synchronized WAV tracks.")
        analysis = {}
        outputs = vocal_split.write_stems(vocals, out, turns, options, stop,
                                         layout=out / "singer-layout.json", analysis=analysis)
        report("Exporting singer tracks", 97, "Singer routing and review notes are ready.", singer_analysis=analysis)
        return outputs


    def _singer_layout(self, identifier):
        path = self.artifacts_path / identifier / "singer-layout.json"
        if path.is_file() and path.resolve().parent == path.parent:
            return json.loads(path.read_text(encoding="utf8"))
        return {}

    def _sum_vocals(self, tracks, target, frames, stop, *, ceiling=0.990):
        if not tracks:
            import soundfile as sf
            import numpy as np

            silence = np.zeros((8192, 2), dtype=np.int32)
            with sf.SoundFile(target, "w", RATE, 2, format="WAV", subtype="PCM_24") as output:
                for start in range(0, frames, len(silence)):
                    _check(stop)
                    output.write(silence[:min(frames - start, len(silence))])
        elif len(tracks) == 1:
            self._preserve(tracks[0], target)
        else:
            inputs = [argument for track in tracks for argument in ("-i", track)]
            self._media([*inputs, "-filter_complex",
                         f"amix=inputs={len(tracks)}:normalize=0,alimiter=limit={ceiling}:level=false:latency=true",
                         "-c:a", WORKSPACE_CODEC, target], stop, "The vocal tracks could not be mixed.")
        if _frames(target) != frames:
            raise ValueError("The finished vocal did not match the song timing.")

    def _restore_mask_boundaries(self, work, dry, frames, layout, protected, stop):
        out = work / "out"
        regions = []
        for start, end in sorted(span for spans in layout.values() for span in spans):
            if regions and start <= regions[-1][1]:
                regions[-1][1] = max(regions[-1][1], end)
            else:
                regions.append([start, end])
        finished = out / "vocals.wav"
        gated = work / "masked-vocal-effects.wav"
        vocal_split.keep_turns(finished, dry, gated, regions, stop)
        if protected is None:
            gated.replace(finished)
        else:
            combined = work / "masked-vocals.wav"
            self._sum_vocals([gated, protected], combined, frames, stop, ceiling=0.999)
            combined.replace(finished)
            self._preserve(protected, out / vocal_masks.PASSTHROUGH)
        (out / "singer-layout.json").write_text(json.dumps(layout), encoding="utf8")

    async def submit_vocal_masks(self, identifier, masks, version_name="", *, retry_of=None):
        job = self._job(identifier)
        if job["kind"] != "split" or job["status"] != "completed":
            raise ValueError("Open a completed prepared track or singer split to edit vocal masks.")
        available = {item["name"] for item in job["artifacts"]}
        originals = {name: self.asset(identifier, name) for name in vocal_split.LABELS if name in available}
        if not originals:
            raise ValueError("Open the earlier version with editable vocal tracks.")
        prior = job.get("assignment") or {}
        layout = self._singer_layout(identifier)
        frames = _frames(next(iter(originals.values())))
        plan = vocal_masks.plan_masks(masks, originals, frames, RATE, labels=prior.get("mask_tracks"))
        protected = self.asset(identifier, vocal_masks.PASSTHROUGH) if vocal_masks.PASSTHROUGH in available else None
        raw = next((self.asset(identifier, name) for name in ("original-vocals.wav", "vocal-stage-input.wav")
                    if name in available), None) if not prior.get("vocal_masks") else None
        backing = self.asset(identifier, "backing.wav") if "backing.wav" in available else None
        self._check_capacity()
        job_id = uuid4().hex
        recipe = {"kind": "vocal-masks", "source_job": identifier, "masks": masks}
        recovery = self._save_recovery(job_id, recipe, {})
        names = {name: label for name, label in plan.tracks.items() if label != vocal_split.LABELS[name]}
        requests = [{**edit, "target": "new:" + plan.tracks[edit["target"]]}
                    if (request.get("target") or "").startswith("new:") else edit
                    for edit, request in zip(plan.masks, masks)]
        assignment = {"source_job": identifier, "vocal_masks": plan.masks, "vocal_mask_requests": requests, "mask_tracks": names,
                      "prepare_only": bool(prior.get("prepare_only"))}

        def render(work, report, stop):
            out = work / "out"
            report("Applying vocal masks", 15, "Routing marked sections on the original song timeline.")
            result = vocal_masks.write_masks(originals, out, plan, stop, passthrough=protected, raw=raw,
                                              source_layout=layout)
            names = list(result["names"])
            editable_layout = {name: spans for name, spans in result["layout"].items()
                               if name != vocal_masks.PASSTHROUGH}
            (out / "singer-layout.json").write_text(json.dumps(editable_layout), encoding="utf8")
            report("Preparing vocal preview", 75, "Combining the edited tracks and any kept original vocals.")
            dry = out / "dry-vocals.wav"
            self._sum_vocals([out / name for name in editable_layout], dry, frames, stop, ceiling=0.999)
            combined = [dry]
            if vocal_masks.PASSTHROUGH in names:
                if not editable_layout:
                    combined.clear()
                combined.append(out / vocal_masks.PASSTHROUGH)
            self._sum_vocals(combined, out / "vocals.wav", frames, stop, ceiling=0.999)
            names[0:0] = ["vocals.wav", dry.name]
            if backing is not None:
                self._mix(out / "vocals.wav", backing, frames, out / "mix.wav", _mix_settings({}), stop)
                self._preserve(backing, out / "backing.wav")
                names[0:0] = ["mix.wav", "backing.wav"]
            return names

        try:
            return self._enqueue("split", render, identifier=job_id, parent_job_id=retry_of or identifier,
                                 version_name=version_name, retry_of=retry_of, assignment=assignment,
                                 singer_split=job.get("singer_split"), vocal_stages=job.get("vocal_stages"),
                                 vocal_restoration=job.get("vocal_restoration"))
        except BaseException:
            shutil.rmtree(recovery)
            raise

    async def rerun_split(self, identifier, stage, raw_options, restoration=None, version_name="",
                          *, retry_of=None, resume_from=None, resume_stage=None):
        job = self._job(identifier)
        if job["kind"] != "split" or job["status"] != "completed":
            raise ValueError("Choose a completed singer split.")
        if any((job.get("assignment") or {}).get(key) for key in ("prepare_only", "vocal_masks")):
            raise ValueError("Open the unedited singer split to rerun its analysis or restoration.")
        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.")
        if stage not in ("restoration", "analysis"):
            raise ValueError("Choose a stage to rerun.")
        saved_options = job.get("singer_split") or {}
        options = vocal_split.settings({**saved_options, **raw_options, "isolated": saved_options.get("isolated", False)})
        stages = dict(job.get("vocal_stages") or {})
        if stage == "restoration":
            stages["restore"] = restoration is not None
        else:
            restoration = job.get("vocal_restoration")
        if restoration is not None and restoration not in RESTORATION_ENGINES:
            raise ValueError("Choose a vocal restoration option.")
        required = {vocal_split.ENGINE}
        if stage == "restoration" and restoration:
            required.add(restoration)
        ready = {item["id"] for item in self.engines.catalog() if item["ready"]}
        if required - ready:
            raise ValueError("Set up the required audio tools before starting this job.")
        available = {part["name"] for part in job["artifacts"]}
        checkpoint_names = SPLIT_INPUTS if stage == "analysis" else SPLIT_INPUTS[:-1]
        saved = {name: self.asset(identifier, name) for name in checkpoint_names if name in available}
        if not saved:
            raise ValueError("This split has no saved audio to rerun from. Start a new split with the original file.")
        latest = next(reversed(saved.values()))
        analysis_source = next(iter(saved.values()))
        if "backing.wav" in available:
            saved["backing.wav"] = self.asset(identifier, "backing.wav")
        job_id = uuid4().hex
        recipe = {"kind": "split-rerun", "split": identifier, "stage": stage,
                  "options": options, "restoration": restoration, "spec": {"vocal_stages": stages}}
        recovery = self._save_recovery(job_id, recipe, {}, resume_from)

        def run(work, report, stop):
            out = work / "out"
            for name, path in saved.items():
                _check(stop)
                try:
                    os.link(path, out / name)
                except OSError:
                    shutil.copyfile(path, out / name)
            current = out / latest.name
            assets = list(saved)
            if stage == "restoration" and restoration:
                steps = {key: key == "restore" for key in ("high_pass", "dereverb", "denoise", "low_pass", "restore")}
                current = self._prepare_stages(current, out, _frames(current), steps, restoration, 8, 60,
                                               report, stop, assets, recovery)
            return [*self._split_vocal(current, work, options, report, stop, recovery, analysis_source=analysis_source), *assets]

        try:
            return self._enqueue("split", run, parent_job_id=retry_of or identifier, rerun_from=stage, singer_split=options,
                                 identifier=job_id, retry_of=retry_of, resume_stage=resume_stage,
                                 vocal_stages=stages, vocal_restoration=restoration, version_name=version_name,
                                 assignment=self._assignment(recipe))
        except BaseException:
            shutil.rmtree(recovery)
            raise

    def _require_pitch(self):
        if not any(item["id"] == pitch_shift.ENGINE and item["ready"] for item in self.engines.catalog()):
            raise ValueError("Set up Vocal pitch before starting this job.")

    def _require_mastering(self, settings, *, has_mix=True):
        if mastering_preset(settings.get("mastering", "off")) == "off":
            return
        if not has_mix:
            raise ValueError("Choose a full mix or backing track for AI mix polish.")
        if not any(item["id"] == MASTERING_ENGINE and item["ready"] for item in self.engines.catalog()):
            raise ValueError("Open Audio setup and prepare AI mix polish before starting this render.")

    async def submit_mastering(self, identifier, preset, *, version_name="", retry_of=None, stem=None):
        options = {"mastering": mastering_preset(preset)}
        if options["mastering"] == "off":
            raise ValueError("Choose a mix polish preset.")
        self._check_capacity()
        self._require_mastering(options)
        parent = self._job(identifier)
        if parent["status"] in {"queued", "running", "cancelling"}:
            raise ValueError("Wait for this mix to finish before starting another polish.")
        if any(row.get("parent_job_id") == identifier and row.get("kind") == "mastering"
               and row["status"] in {"queued", "running", "cancelling"}
               for row in self.versions(identifier)):
            raise ValueError("This mix already has a polish job in the queue.")
        allowed = ("unmastered-mix.wav", "unmastered-backing.wav", "mix.wav", "backing.wav")
        if stem is not None and stem not in allowed:
            raise ValueError("Choose a finished mix or backing to polish.")
        available = {entry["name"] for entry in parent.get("artifacts", [])}
        saved_name = stem or next((name for name in allowed if name in available or name == parent.get("dry_result")), None)
        if saved_name is None:
            raise ValueError("Choose a finished mix or backing to polish.")
        name = saved_name.removeprefix("unmastered-")
        previous = self._recovery_folder(retry_of) / ("reference-" + name) if retry_of else None
        source = previous if previous and previous.is_file() else self.asset(identifier, saved_name)
        job_id = uuid4().hex
        recipe = {"kind": "mastering", "source_job": identifier, "stem": saved_name, **options}
        recovery = self._save_recovery(job_id, recipe, {})
        try:
            snapshot = recovery / ("reference-" + name)
            self._preserve(source, snapshot)

            def render(work, report, stop):
                self._preserve(snapshot, work / "out" / name)
                return self._polish_mix(work, [name], options, report, stop)

            return self._enqueue("mastering", render, identifier=job_id, parent_job_id=identifier,
                                 version_name=version_name, retry_of=retry_of, mix_settings=options,
                                 assignment={"source_job": identifier, "stem": saved_name, "mix_settings": options})
        except BaseException:
            shutil.rmtree(recovery)
            raise

    async def submit_pitch(self, identifier, name, settings, reference=None, reference_upload=None, version_name="",
                           *, retry_of=None, voice_details=None, reference_info=None, reference_result=None):
        adjustment = pitch_shift.options(settings)
        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.")
        if name not in VOCAL_RESULT_STEMS:
            raise ValueError("Choose an isolated vocal or individual singer track.")
        source = self.asset(identifier, name)
        if reference_result:
            if (reference_result.get("job_id"), reference_result.get("name")) == (identifier, name):
                raise ValueError("Choose a different vocal track as the pitch reference.")
            reference, reference_info = self._immutable_audio_result(reference_result, vocal=True)
        if reference_upload:
            reference = self._upload(reference_upload)
        matching = adjustment["mode"] != "manual"
        if matching != bool(reference):
            raise ValueError("Choose a reference recording to match pitch.")
        self._require_pitch()
        self._check_capacity()
        parent = self._job(identifier)
        origin = parent.get("pitch_origin") if name == "pitch-adjusted.wav" else None
        if parent["kind"] == "split" and name in vocal_split.LABELS:
            origin = {"split_id": identifier, "stem": name}
        job_id = uuid4().hex
        recipe = {"kind": "pitch", "source_job": identifier, "stem": name, "settings": adjustment,
                  "reference": bool(reference), "voice_details": voice_details,
                  "source": self._upload_details(reference_upload) or reference_info}
        recovery = self._save_recovery(job_id, recipe, {"guide.wav": reference} if reference else {})

        def render(work, report, stop):
            guide = work / "pitch-source.wav"
            self._wav(source, guide, stop)
            take = None
            if reference:
                take = work / "pitch-reference.wav"
                self._wav(recovery / "reference-guide.wav", take, stop)
            output = work / "out/pitch-adjusted.wav"
            result = self.engines.shift_pitch(guide, take, output, {**adjustment, "measure_output": True}, report, stop)
            if _frames(output) != _frames(guide):
                raise ValueError("Pitch adjustment changed the vocal timing.")
            output.with_suffix(".json").unlink(missing_ok=True)
            report("Matching pitch", 98, "Pitch-adjusted vocal is ready.", pitch_result=result)
            return [output.name]

        try:
            return self._enqueue("pitch", render, identifier=job_id, parent_job_id=retry_of or identifier,
                                 pitch_origin=origin, version_name=version_name, retry_of=retry_of,
                                 assignment=self._assignment(recipe))
        except BaseException:
            shutil.rmtree(recovery)
            raise

    def _rendered_stems(self, split_id, version_id, originals, changing):
        if version_id is None:
            return {}
        version = self._job(version_id)
        if version["kind"] != "split-replace" or version["status"] != "completed":
            raise ValueError("Choose a completed vocal replacement as the starting version.")
        ancestor = version
        seen = set()
        while ancestor["kind"] != "split" and ancestor.get("parent_job_id") and ancestor["id"] not in seen:
            seen.add(ancestor["id"])
            ancestor = self._job(ancestor["parent_job_id"])
        if ancestor["id"] != split_id:
            raise ValueError("The starting version belongs to a different singer split.")
        assets = {part["name"] for part in version.get("artifacts", [])}
        return {name: self.asset(version_id, f"replacement-{name}") for name in originals if name not in changing
                and f"replacement-{name}" in assets}

    def _pre_swap_source(self, job):
        """Follow only versions that actually used this converted vocal."""
        seen = set()
        while job["status"] == "completed" and job["id"] not in seen:
            seen.add(job["id"])
            assignment = job.get("assignment") or {}
            if job["kind"] in ("replace", "vocals"):
                if not job.get("retry_available") or assignment.get("accent_conversion"):
                    break
                if (job.get("pre_swap_pitch_editable") or assignment.get("voice") == "profile"
                        or assignment.get("voice_reference")):
                    return job
                break
            if job["kind"] != "remix" or assignment.get("stem") not in CONVERTED_STEMS:
                break
            source = assignment.get("source_job")
            if not source:
                break
            try:
                job = self._job(source)
            except FileNotFoundError:
                break
        return None

    def _pre_swap_assets(self, identifier):
        job = self._job(identifier)
        if self._pre_swap_source(job) != job:
            raise ValueError("Choose a completed voice replacement with saved inputs.")
        names = {item["name"] for item in job["artifacts"]}
        raw = "original-vocals.wav" if "backing.wav" in names else "vocal-stage-input.wav"
        if raw not in names or (job["kind"] == "replace" and "backing.wav" not in names):
            raise ValueError("The prepared vocal or backing is missing. Start from the original audio.")
        assets = {name: self.asset(identifier, name) for name in (raw, "backing.wav", "guide.wav") if name in names}
        for name in (*SPLIT_INPUTS[2:], *GUIDE_PROCESSING_PREVIEWS):
            if name in names:
                with suppress(FileNotFoundError):
                    assets[name] = self.asset(identifier, name)
        return assets, job.get("vocal_levels") or {}

    async def submit_pre_swap_pitch(self, identifier, adjustment, mix_settings, version_name=""):
        self._check_capacity()
        parent = self._job(identifier)
        source = self._pre_swap_source(parent)
        if source is None:
            raise ValueError("Choose a completed voice replacement with saved inputs.")
        pitch = pitch_shift.options({"semitones": adjustment})["semitones"]
        previous_pitch = source.get("pre_swap_pitch", (source.get("assignment") or {}).get("pre_swap_pitch", 0))
        mix = _mix_settings({**(parent.get("mix_settings") or source.get("mix_settings") or {}), **mix_settings})
        if pitch == previous_pitch:
            available = {item["name"] for item in parent["artifacts"]}
            stem = next((name for name in CONVERTED_STEMS if name in available), None)
            if stem is None:
                raise ValueError("The converted vocal is missing. Start from the original audio.")
            return await self.submit_remix(identifier, mix, stem, version_name)
        folder = self._recovery_folder(source["id"])
        recipe_file = folder / "recipe.json"
        if not recipe_file.is_file():
            raise ValueError("This render did not save its voice settings. Start from the original audio.")
        recipe = json.loads(recipe_file.read_text(encoding="utf-8"))
        take = folder / "reference-guide.wav"
        if not recipe.get("reference") or not take.is_file():
            raise ValueError("The original reference recording is missing. Start a new voice replacement.")
        spec = {**recipe["spec"], **mix, "pre_swap_pitch": pitch}
        return await self.submit(spec, take, reference_language=recipe["reference_language"],
                                 youtube_details=recipe.get("youtube"), youtube_metadata=recipe.get("youtube_metadata"),
                                 voice_details=recipe.get("voice_details"),
                                 retake_from=source["id"], parent_job_id=identifier, version_name=version_name)

    async def submit_remix(self, identifier, settings, stem=None, version_name="", *,
                           retry_of=None, resume_from=None, resume_stage=None):
        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.")
        source = self._job(identifier)
        if source["status"] != "completed":
            raise ValueError("Open a completed render to adjust its vocal.")
        available = {part["name"] for part in source["artifacts"]}
        if stem is None:
            stem = next((name for name in REMIX_STEMS if name in available), None)
        if stem not in REMIX_STEMS or stem not in available:
            raise ValueError("Choose an available vocal from this render.")
        protected = self.asset(identifier, vocal_masks.PASSTHROUGH) if vocal_masks.PASSTHROUGH in available else None
        mask_layout = self._singer_layout(identifier) if (source["kind"] in ("split-replace", "remix")
                                                         or (source.get("assignment") or {}).get("vocal_masks")) else {}
        masked_mix = protected is not None or bool(mask_layout)
        if masked_mix and stem == "vocals.wav" and "dry-vocals.wav" in available:
            stem = "dry-vocals.wav"
        vocals = self.asset(identifier, stem)
        mix_source, original_stem = source, stem
        if stem == "pitch-adjusted.wav":
            seen = set()
            while mix_source["kind"] == "pitch" and original_stem == "pitch-adjusted.wav":
                if mix_source["id"] in seen or mix_source.get("pitch_origin"):
                    raise ValueError("Apply this pitch adjustment when changing the individual singer.")
                seen.add(mix_source["id"])
                origin = mix_source.get("assignment") or {}
                mix_source, original_stem = self._job(origin.get("source_job")), origin.get("stem")
            if mix_source["status"] != "completed" or original_stem not in {
                *REMIX_STEMS[:-1], *GUIDE_PROCESSING_PREVIEWS, "mix-pitched-vocals.wav",
                "vocal-stage-pre-swap-pitch.flac",
            }:
                raise ValueError("Choose a pitch preview of the whole vocal track to mix with the original backing.")
        backing = self._remix_backing(mix_source)
        if stem == "pitch-adjusted.wav" and (backing is None or _frames(backing) != _frames(vocals)):
            raise ValueError("This pitch preview has no original backing with matching song timing.")
        settings = _mix_settings(settings)
        self._require_mastering(settings, has_mix=backing is not None)
        prior_settings = mix_source.get("mix_settings") or {}
        reuse_pitch = (settings["mix_pitch"] and stem == "dry-vocals.wav" and "mix-pitched-vocals.wav" in available
                       and settings["mix_pitch"] == prior_settings.get("mix_pitch"))
        pitched = self.asset(identifier, "mix-pitched-vocals.wav") if reuse_pitch else None
        if settings["mix_pitch"] and pitched is None:
            self._require_pitch()
        reuse_finished = (backing is not None and stem == "dry-vocals.wav" and "vocals.wav" in available
                          and all(settings[key] == prior_settings.get(key)
                                  for key in ("vocal_eq_compression", "vocal_reverb", "mix_pitch")))
        already_finished = (stem == "pitch-adjusted.wav" and original_stem == "vocals.wav" and not settings["mix_pitch"]
                            and all(settings[key] == prior_settings.get(key)
                                    for key in ("vocal_eq_compression", "vocal_reverb")))
        finished_vocal = self.asset(identifier, "vocals.wav") if reuse_finished else vocals if already_finished else None
        prior_levels = mix_source.get("vocal_levels") or {}
        reference = prior_levels.get("separated")
        prior_replacement = self._pre_swap_source(source) if stem in CONVERTED_STEMS else None
        guide_pitch = (prior_replacement.get("pre_swap_pitch", 0) if prior_replacement else None)
        job_id = uuid4().hex
        recipe = {"kind": "remix", "source_job": identifier, "stem": stem, "mix_settings": settings}
        recovery = await asyncio.to_thread(self._save_recovery, job_id, recipe, {}, resume_from)

        def render(work, report, stop):
            out = work / "out"
            frames = _frames(backing) if backing is not None else None
            report("Mixing", 5, "Reusing the selected vocal from the completed render.")
            dry = out / "dry-vocals.wav"
            if vocals.suffix == ".wav" and (frames is None or _frames(vocals) == frames):
                self._preserve(vocals, dry)
                frames = _frames(dry)
            else:
                frames = self._wav(vocals, dry, stop, frames)
            if finished_vocal is None:
                levels = self._finish_mix_vocal(
                    dry, frames, work, recovery, settings, report, stop, reference,
                    start=15, end=90, vocal_only=backing is None, pitch_preview=pitched)
                if masked_mix:
                    self._restore_mask_boundaries(work, dry, frames, mask_layout, protected, stop)
                measurements = {"separated": reference, **levels} if reference else None
            else:
                report("Finishing the vocal", 85, "Reusing the vocal mix effects from the completed render.")
                self._preserve(finished_vocal, out / "vocals.wav")
                if pitched is not None:
                    self._preserve(pitched, out / pitched.name)
                if masked_mix:
                    if protected is not None:
                        self._preserve(protected, out / vocal_masks.PASSTHROUGH)
                    (out / "singer-layout.json").write_text(json.dumps(mask_layout), encoding="utf8")
                measurements = prior_levels or None
            names = ["vocals.wav", dry.name]
            if backing is not None:
                report("Mixing", 95, "Combining the vocal and instrumental at the selected levels.", vocal_levels=measurements)
                self._mix(out / "vocals.wav", backing, frames, out / "mix.wav", settings, stop)
                self._preserve(backing, out / "backing.wav")
                names = ["mix.wav", "vocals.wav", "backing.wav", dry.name]
            elif measurements:
                report("Finishing the vocal", 95, "Vocal is ready.", vocal_levels=measurements)
            if settings["mix_pitch"]:
                names.append("mix-pitched-vocals.wav")
            if protected is not None:
                names.append(vocal_masks.PASSTHROUGH)
            return self._polish_mix(work, names, settings, report, stop)

        try:
            return self._enqueue("remix", render, identifier=job_id, parent_job_id=retry_of or identifier,
                                 version_name=version_name, retry_of=retry_of, resume_stage=resume_stage,
                                 assignment=self._assignment(recipe), mix_settings=settings, pre_swap_pitch=guide_pitch)
        except BaseException:
            shutil.rmtree(recovery)
            raise

    def _remix_backing(self, source):
        if any(part["name"] == "backing.wav" for part in source["artifacts"]):
            return self.asset(source["id"], "backing.wav")
        if source["kind"] == "split-replace":
            original = (source.get("assignment") or {}).get("source_job")
            if original and any(part["name"] == "backing.wav" for part in self._job(original)["artifacts"]):
                return self.asset(original, "backing.wav")
        return None

    async def submit_singer_replacement(self, identifier, takes, pitches=None, pitch_sources=None, version_name="",
                                        *, retry_of=None, resume_from=None, resume_stage=None, voice_details=None,
                                        processing_device=None, processing_settings=None, base_version_id=None,
                                        mix_settings=None, conversion=None):
        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.")
        if not takes or not takes.keys() <= vocal_split.LABELS.keys():
            raise ValueError("Choose at least one detected singer and replacement voice.")
        job = self._job(identifier)
        if job["kind"] != "split" or job["status"] != "completed":
            raise ValueError("Open a completed singer split to select replacement voices.")
        available = {part["name"] for part in job["artifacts"]}
        if not takes.keys() <= available:
            raise ValueError("One of the selected singers is no longer available.")
        pitch_only = {name for name, take in takes.items() if take is None}
        engine = next((item for item in self.engines.catalog() if item["id"] == "seed-vc" and item["ready"]), {})
        if not engine and takes.keys() - pitch_only:
            raise ValueError("Set up voice swap before starting this job.")
        device = processing_device or engine.get("device", "auto")
        conversion = _conversion_controls(conversion or {})
        conversion_settings = {"device": device, **conversion}
        processing = _vocal_processing_settings(processing_settings)
        mix_settings = _mix_settings(mix_settings)
        shifts = {name: pitch_shift.options(settings) for name, settings in (pitches or {}).items()}
        pitch_sources = pitch_sources or {}
        for name in pitch_only - pitch_sources.keys():
            shift = shifts.get(name, {})
            if shift.get("mode") != "manual" or not shift.get("semitones"):
                raise ValueError("Choose a nonzero manual shift or a saved pitch adjustment.")
        if not shifts.keys() <= takes.keys():
            raise ValueError("Choose replacement voices before setting pitch for those singers.")
        if shifts or mix_settings["mix_pitch"]:
            self._require_pitch()
        originals = {name: self.asset(identifier, name) for name in vocal_split.LABELS if name in available}
        automatic_gain = any(_automatic_gain_modes(processing).values())
        masked = bool((job.get("assignment") or {}).get("vocal_masks"))
        raw_input = next((self.asset(identifier, name) for name in ("original-vocals.wav", "vocal-stage-input.wav")
                          if name in available), None) if automatic_gain and not masked else None
        rendered = self._rendered_stems(identifier, base_version_id, originals, takes)
        backing = self.asset(identifier, "backing.wav") if "backing.wav" in available else None
        protected = self.asset(identifier, vocal_masks.PASSTHROUGH) if vocal_masks.PASSTHROUGH in available else None
        self._require_mastering(mix_settings, has_mix=backing is not None)
        if not pitch_sources.keys() <= takes.keys() or pitch_sources.keys() & shifts.keys():
            raise ValueError("Choose a saved pitch adjustment or a new one for each singer.")
        adjusted_sources = {}
        for name, pitch_id in pitch_sources.items():
            pitch_job = self._job(pitch_id)
            if (pitch_job["kind"] != "pitch" or pitch_job.get("pitch_origin") != {"split_id": identifier, "stem": name}):
                raise ValueError("Choose a pitch adjustment made for this exact vocal track.")
            path = self.asset(pitch_id, "pitch-adjusted.wav")
            if _frames(path) != _frames(originals[name]):
                raise ValueError("The pitch-adjusted track does not match the song timing.")
            adjusted_sources[name] = path
        layout = self._singer_layout(identifier)
        job_id = uuid4().hex
        recipe = {"kind": "split-replace", "split": identifier, "tracks": sorted(takes),
                  "pitches": shifts, "pitch_sources": pitch_sources, "voices": voice_details, "device": device,
                  "processing": processing, "mix_settings": mix_settings, "conversion": conversion,
                  "pitch_only": sorted(pitch_only),
                  "mask_tracks": (job.get("assignment") or {}).get("mask_tracks"),
                  "base_version_id": base_version_id, "reused_stems": sorted(rendered),
                  "kept_stems": sorted(originals.keys() - takes.keys() - rendered.keys())}
        recovery = await asyncio.to_thread(self._save_recovery, job_id, recipe,
                                           {name: take for name, take in takes.items() if take is not None}, resume_from)

        def run(work, report, stop):
            out = work / "out"
            dry_tracks = dict(originals)
            frames = _frames(next(iter(originals.values())))
            refs = {name: recovery / f"reference-{name}" for name in recipe["tracks"]}
            outputs = []
            for name, rendered_path in rendered.items():
                _check(stop)
                if _frames(rendered_path) != frames:
                    raise ValueError("A reused vocal does not match the song timing.")
                target = out / rendered_path.name
                self._preserve(rendered_path, target)
                outputs.append(target.name)
                converted = f"converted-{Path(name).stem}.flac"
                try:
                    previous = self.asset(base_version_id, converted)
                except FileNotFoundError:
                    dry_tracks[name] = target
                else:
                    self._preserve(previous, out / converted)
                    outputs.append(converted)
                    dry_tracks[name] = self._dry_singer(previous, originals[name], layout.get(name), work, frames, stop)
            for index, (name, take) in enumerate(refs.items()):
                _check(stop)
                start, width = 5 + 82 * index / len(refs), 82 / len(refs)
                guide = originals[name]
                turns = layout.get(name)
                if name in pitch_only:
                    report("Matching pitch", round(start), "Shifting the singer while keeping the original voice.")
                    pitched = adjusted_sources.get(name)
                    if pitched is None:
                        pitched = recovery / f"adjusted-{name}"
                        identity = self.stage_fingerprint(pitch_shift.ENGINE, shifts[name], guide)
                        if not self._matches_stage(recovery, pitched.stem, identity, pitched):
                            pending = work / pitched.name
                            self.engines.shift_pitch(guide, None, pending, shifts[name],
                                                     lambda stage, percent, detail: report(
                                                         stage, None if percent is None else round(start + width * percent / 100),
                                                         detail), stop)
                            if _frames(pending) != frames:
                                raise ValueError("Pitch adjustment changed the singer timing.")
                            pending.replace(pitched)
                            self._record_stage(recovery, pitched.stem, identity, pitched)
                            report("Matching pitch", None, "Pitch-adjusted vocal saved.", checkpoint="pitched")
                    target = out / f"replacement-{name}"
                    vocal_split.keep_turns(pitched, guide, target, turns, stop)
                    filename = f"pitched-{Path(name).stem}.flac"
                    self._preview(target, out / filename, frames, stop)
                    dry_tracks[name] = target
                    outputs.extend((target.name, filename))
                    continue
                report("Converting the vocal", round(start), "Applying the selected voice to a singer.")
                raw = recovery / f"raw-{name}"
                finished = work / f"finished-{name}"
                prepared = recovery / f"prepared-{name}"
                saved_output = recovery / f"replacement-{name}"
                levels = None
                selected_guide = adjusted_sources.get(name, guide)
                analysis_inputs = (raw_input,) if raw_input else ()
                preparation_identity = self.stage_fingerprint(
                    "singer-preparation", {"processing": processing, "frames": frames, "turns": turns},
                    selected_guide, guide, *analysis_inputs,
                )
                if not self._matches_stage(recovery, prepared.stem, preparation_identity, prepared):
                    levels = self._vocal_levels(guide, stop)
                    pending = work / prepared.name
                    gain_options = {}
                    if raw_input is not None:
                        raw_guide = work / "unprocessed-singer.wav"
                        vocal_split.keep_turns(raw_input, guide, raw_guide, turns, stop)
                        gain_options["analysis_source"] = raw_guide
                    elif automatic_gain:
                        gain_options["analysis_source"] = guide

                    def gain_progress(stage, percent, detail):
                        report(stage, round(start), detail)

                    self.prepare_vocal_processing(selected_guide, pending, frames, levels,
                                                  processing, stop, gain_progress, **gain_options)
                    pending.replace(prepared)
                    self._record_stage(recovery, prepared.stem, preparation_identity, prepared)
                    report("Converting the vocal", round(start), "Prepared vocal saved.", checkpoint="prepared")

                def progress(stage, percent, detail, **updates):
                    result = None if percent is None else round(start + width * percent / 100)
                    report(stage, result, detail, **updates)

                if name in shifts:
                    adjusted = recovery / f"adjusted-{name}"
                    needs_match = shifts[name]["mode"] != "manual"
                    pitch_identity = self.stage_fingerprint(pitch_shift.ENGINE, shifts[name], prepared,
                                                            *((take,) if needs_match else ()))

                    def pitch_progress(stage, percent, detail):
                        progress(stage, None if percent is None else percent * .3, detail)

                    if not self._matches_stage(recovery, adjusted.stem, pitch_identity, adjusted):
                        match_to = None
                        if needs_match:
                            match_to = work / f"pitch-reference-{name}"
                            self._wav(take, match_to, stop)
                        pending = work / adjusted.name
                        self.engines.shift_pitch(prepared, match_to, pending, shifts[name], pitch_progress, stop)
                        if _frames(pending) != frames:
                            raise ValueError("Pitch adjustment changed the singer timing.")
                        pending.replace(adjusted)
                        self._record_stage(recovery, adjusted.stem, pitch_identity, adjusted)
                        report("Matching pitch", None, "Pitch-adjusted vocal saved.", checkpoint="pitched")
                    prepared = adjusted

                    def conversion_progress(stage, percent, detail, **updates):
                        progress(stage, None if percent is None else 30 + percent * .7, detail, **updates)
                else:
                    conversion_progress = progress
                for stage, preview in (("prepared", recovery / f"prepared-{name}"), ("pitched", prepared)):
                    if stage == "pitched" and name not in shifts:
                        continue
                    filename = f"{stage}-{Path(name).stem}.flac"
                    self._preview(preview, out / filename, frames, stop)
                    outputs.append(filename)
                identity = self.stage_fingerprint("seed-vc", {**conversion_settings, "spans": turns}, prepared, take)
                if not self._matches_stage(recovery, raw.stem, identity, raw):
                    pending = work / raw.name
                    self._convert_with_checkpoints(prepared, take, pending, conversion_settings, conversion_progress,
                                                    stop, work, recovery, name, turns)
                    pending.replace(raw)
                    self._record_stage(recovery, raw.stem, identity, raw)
                    report("Converting the vocal", None, "Converted vocal saved.", checkpoint="converted")
                filename = f"converted-{Path(name).stem}.flac"
                self._preview(raw, out / filename, frames, stop)
                outputs.append(filename)
                target = out / f"replacement-{name}"
                finish_identity = self.stage_fingerprint("singer-finishing", {"frames": frames, "turns": turns}, raw, guide)
                if not self._matches_stage(recovery, saved_output.stem, finish_identity, saved_output):
                    if levels is None:
                        levels = self._vocal_levels(guide, stop)
                    self.finish_converted_vocal(raw, finished, frames, stop, levels)
                    vocal_split.keep_turns(finished, guide, target, turns, stop)
                    self._preserve(target, saved_output)
                    self._record_stage(recovery, saved_output.stem, finish_identity, saved_output)
                    report("Finishing the vocal", None, "Completed singer track saved.", checkpoint="finished")
                else:
                    self._preserve(saved_output, target)
                dry_tracks[name] = self._dry_singer(raw, guide, turns, work, frames, stop)
                outputs.append(target.name)
            report("Mixing", 92, "Mixing replaced and original singers.")
            dry = out / "dry-vocals.wav"
            self._sum_vocals(list(dry_tracks.values()), dry, frames, stop)
            input_name = "original-vocals.wav" if backing else "vocal-stage-input.wav"
            reference = self._vocal_levels(self.asset(identifier, input_name), stop) if input_name in available else None
            levels = self._finish_mix_vocal(dry, frames, work, recovery, mix_settings, report, stop, reference,
                                            start=92, end=97, vocal_only=backing is None)
            if masked:
                self._restore_mask_boundaries(work, dry, frames, layout, protected, stop)
                if protected is not None:
                    outputs.append(vocal_masks.PASSTHROUGH)
            if reference:
                report("Finishing the vocal", 97, "Applied the measured vocal level and peak ceiling.",
                       vocal_levels={"separated": reference, **levels})
            if mix_settings["mix_pitch"]:
                outputs.append("mix-pitched-vocals.wav")
            if backing:
                report("Mixing", 98, "Combining the vocal and instrumental at the selected levels.")
                self._mix(out / "vocals.wav", backing, frames, out / "mix.wav", mix_settings, stop)
                self._preserve(backing, out / "backing.wav")
                outputs[0:0] = ["mix.wav", "backing.wav"]
            return self._polish_mix(work, ["vocals.wav", *outputs, dry.name], mix_settings, report, stop)

        try:
            return self._enqueue("split-replace", run, identifier=job_id, parent_job_id=retry_of or base_version_id or identifier,
                                 version_name=version_name, retry_of=retry_of, resume_stage=resume_stage,
                                 assignment=self._assignment(recipe), mix_settings=mix_settings)
        except BaseException:
            shutil.rmtree(recovery)
            raise

    async def submit(self, spec: dict, reference: Path | None = None, *, reference_language: str | None = None,
                     source_loader=None, retry_of=None, resume_from=None, resume_stage=None, saved_source=None,
                     youtube_details=None, youtube_metadata=None, voice_details=None, retake_from=None, parent_job_id=None,
                     version_name="", rewrite_result=None) -> dict:
        self._check_capacity()
        spec = dict(spec)
        kind = spec.get("kind")
        if kind == "split":
            return self._submit_split(spec, source_loader, youtube_details=youtube_details, youtube_metadata=youtube_metadata)
        voice = spec.get("voice", "designed")
        if kind not in {"music", "vocals", "replace"}:
            raise ValueError("Choose Music, Vocals, or Replace vocals.")
        if voice not in {"designed", "profile"}:
            raise ValueError("Choose a designed voice or one from My Voices.")
        selection, replacement_selection = spec.get("source_result"), spec.get("replacement_result")
        if selection and (spec.get("source_id") or source_loader or saved_source or kind == "music"):
            raise ValueError("Choose one original audio source or add the track as a music reference.")
        if replacement_selection and (spec.get("replacement_id") or kind != "replace" or voice == "profile"):
            raise ValueError("Choose one isolated replacement vocal or a voice from My Voices.")
        previous = self._recovery_folder(retry_of) if retry_of else None
        stages, restoration = self._preparation_settings(spec)
        spec.update(vocal_restoration=restoration, vocal_stages=stages)
        processing = _vocal_processing_settings(spec.get("vocal_processing"))
        spec["vocal_processing"] = processing
        if spec.get("device", "auto") not in DEVICES:
            raise ValueError("Choose a supported processing device.")
        language = spec.get("language", "auto")
        if not isinstance(language, str) or (language != "auto" and language not in VOCAL_LANGUAGES):
            raise ValueError("Choose Auto or a supported singing language.")
        accent_conversion = spec.get("accent_conversion", False)
        accent_excerpt = spec.get("accent_excerpt")
        if accent_excerpt is not None and (not accent_conversion or source_loader or not (selection or spec.get("source_id"))):
            raise ValueError("Choose Polish accent and a local track to use an excerpt.")
        if type(accent_conversion) is not bool:
            raise ValueError("Choose whether to enable Polish accent conversion.")
        singing_conversion = voice == "profile" and kind in {"vocals", "replace"} and not accent_conversion
        if singing_conversion:
            spec.update(_conversion_controls(spec))
        elif any(key in spec for key in ("conversion_steps", "conversion_guidance")):
            raise ValueError("These conversion settings apply to singing with a saved voice.")
        if accent_conversion:
            if kind != "replace" or voice != "profile" or spec.get("replacement_id") or replacement_selection:
                raise ValueError("Polish accent conversion requires Replace vocals with a voice from My Voices.")
            if language != "pl":
                raise ValueError("Choose Polish as the vocal language to use accent conversion.")
            # The host provides the saved selected take's language separately
            # from the job settings the browser is allowed to specify.
            if (not isinstance(reference_language, str) or
                    reference_language.casefold().replace("_", "-").partition("-")[0] != "pl"):
                raise ValueError("Choose a My Voices recording with Polish set as its language to use accent conversion.")
            if spec.get("semitone_shift", 0) != 0:
                raise ValueError("Set pitch shift to zero to use Polish accent conversion.")
        guide_pitch = pitch_shift.options({"semitones": spec.pop("pre_swap_pitch", 0)})["semitones"]
        can_shift_guide = kind in ("replace", "vocals") and voice == "profile" and not accent_conversion
        if guide_pitch and not can_shift_guide:
            raise ValueError("Choose a saved voice for standard vocal replacement to adjust pitch before conversion.")
        if can_shift_guide:
            spec["pre_swap_pitch"] = guide_pitch
        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.")
        style_references, style_paths, style_labels = [], [], []
        if "conditioning" in spec:
            from . import conditioning

            if kind not in {"music", "vocals"}:
                raise ValueError("Use music conditioning when creating a track or a vocal.")
            raw_conditioning = {**spec["conditioning"]}
            approved = raw_conditioning.pop("approved_preview", None)
            spec["conditioning"] = raw_conditioning
            options = conditioning.parse_options(raw_conditioning)
            if spec.get("seed") is not None:
                options["inference"].setdefault("seed", spec["seed"])
            style_references = conditioning.parse_references(kind, options.get("references", []))
            if style_references and (kind != "music" or spec.get("source_id") or selection or source_loader):
                raise conditioning.ConditioningError("reference_role_invalid", "Use Create music to generate with style references.")
            overrides = []
            if previous:
                for index, row in enumerate(style_references):
                    snapshot = previous / f"reference-style-{index:02}{Path(row.get('name') or 'upload.wav').suffix}"
                    overrides.append(snapshot if snapshot.is_file() else None)
            style_paths, style_labels = await asyncio.to_thread(self._transform_inputs, style_references, overrides)
            if style_references:
                await asyncio.to_thread(conditioning.crops_and_lengths, style_references, style_paths)
            receipt = spec.get("conditioning_receipt") if retry_of else None
            if not receipt:
                defaults = {"duration_seconds": spec.get("duration", 30), "language": spec.get("language", "auto"),
                            "instrumental": spec.get("instrumental", False), "device": spec.get("device", "auto")}
                args = (kind, spec.get("prompt", ""), spec.get("lyrics", ""), options, style_references, style_paths, defaults)
                if approved:
                    receipt = await asyncio.to_thread(self._approved_conditioning, approved, *args, {})
                else:
                    receipt = await asyncio.to_thread(self._resolve_conditioning, *args, rewrite_result)
            spec = conditioning.apply(spec, receipt)
            if style_labels:
                spec["style_references"] = spec.get("style_references") or style_labels
        if any((reference, spec.get("source_id"), spec.get("replacement_id"), selection, replacement_selection,
                voice == "profile")) and spec.get("rights_confirmed") is not True:
            raise ValueError("Confirm that you have permission to use the selected recording or voice.")
        retake, prior_levels = self._pre_swap_assets(retake_from) if retake_from else ({}, {})
        source = retake.get("original-vocals.wav") or retake.get("vocal-stage-input.wav")
        source_details = self._upload_details(spec.get("source_id"))
        replacement_details = self._upload_details(spec.get("replacement_id"))
        linked = None
        if selection:
            selected_source, source_details = await asyncio.to_thread(
                self._immutable_audio_result, selection, vocal=kind == "vocals",
                fallback=self._linked_snapshot(previous, "source", selection))
            if source is None:
                source = selected_source
                if kind == "replace":
                    linked = self._linked_mix_stems(selection, source, previous)
        if source is None:
            source = self._upload(spec["source_id"]) if spec.get("source_id") else saved_source
        replacement = self._upload(spec["replacement_id"]) if spec.get("replacement_id") else None
        if replacement_selection:
            replacement, replacement_details = await asyncio.to_thread(
                self._immutable_audio_result, replacement_selection, vocal=True,
                fallback=self._linked_snapshot(previous, "replacement", replacement_selection))
        if voice == "profile" and (reference is None or not reference.is_file()):
            raise ValueError("Choose an available recording from My Voices.")
        selected_music = None
        if kind == "replace":
            if (source is None and source_loader is None) or (replacement is not None) == (voice == "profile"):
                raise ValueError("Choose a song and either a replacement vocal or a voice from My Voices.")
            if source is not None and (source == replacement or selection and selection == replacement_selection):
                raise ValueError("Choose a separate isolated vocal recording.")
            if accent_conversion and source is not None:
                duration = source_details["duration"] if selection else _frames(source) / RATE
                if accent_excerpt is not None:
                    valid = isinstance(accent_excerpt, dict) and set(accent_excerpt) == {"start", "end"} and all(
                        type(value) in (int, float) and isfinite(value) for value in accent_excerpt.values())
                    start, end = (accent_excerpt["start"], accent_excerpt["end"]) if valid else (0, 0)
                    if start < 0 or end > duration + 1e-8 or not .3 - 1e-8 <= end - start <= MAX_ACCENT_SOURCE_DURATION + 1e-8:
                        raise ValueError(f"Choose a range inside the original track between 0.3 and {MAX_ACCENT_SOURCE_DURATION} seconds.")
                    linked = None
                elif duration > MAX_ACCENT_SOURCE_DURATION:
                    raise ValueError(f"Choose a song clip no longer than {MAX_ACCENT_SOURCE_DURATION} seconds for Polish accent conversion.")
        else:
            if replacement is not None or (source and (kind != "vocals" or voice != "profile")):
                raise ValueError("A guide recording is supported when creating vocals with My Voices.")
            if kind == "music" and voice == "profile":
                raise ValueError("Choose Vocals to create singing with a voice from My Voices.")
            if kind == "vocals":
                spec["instrumental"] = False
            else:
                spec.setdefault("instrumental", False)
            if not source:
                prompt = str(spec.get("prompt") or "").strip()
                lyrics = str(spec.get("lyrics") or "").strip()
                if not prompt and (not lyrics or spec["instrumental"]):
                    raise ValueError("Enter a musical prompt or lyrics.")
                if lyrics and not spec["instrumental"] and not has_sung_words(lyrics):
                    raise ValueError("Add words to sing, or leave lyrics empty to write them from the prompt.")
                duration = spec.get("duration", 30)
                maximum = MAX_GENERATION_DURATION
                validator = getattr(self.engines, "validate_music_profile", None)
                if validator and not source_loader:
                    selected_music = await asyncio.to_thread(validator, spec)
                    maximum = selected_music["max_seconds"]
                    if selected_music.get("ace_version"):
                        spec.update(ace_version=selected_music["ace_version"], music_profile=selected_music["profile"])
                if (isinstance(duration, bool) or not isinstance(duration, (float, int)) or
                        not MIN_GENERATION_DURATION <= duration <= maximum):
                    raise ValueError(f"Choose a duration between {MIN_GENERATION_DURATION} and {maximum} seconds.")
                spec["duration"] = duration
        if source is None and source_loader is None and spec.get("seed") is None:
            spec["seed"] = int.from_bytes(os.urandom(4), "big") & 0x7fffffff
        mix_settings = _mix_settings(spec)
        self._require_mastering(mix_settings, has_mix=(
            (kind in {"music", "replace"} or
             kind == "vocals" and (source is None and source_loader is None or "backing.wav" in retake))
            and not accent_conversion
        ))
        if mix_settings["mix_pitch"] or guide_pitch:
            if kind == "music":
                raise ValueError("Create isolated vocals before adjusting their pitch.")
            self._require_pitch()
        spec.update(mix_settings)
        required = []
        if source is None and source_loader is None:
            profile = (selected_music or {}).get("profile")
            required.append(f"ace-step-{profile}" if profile in ("base", "xl-base", "xl-sft") else "ace-step")
        if not retake and not linked and (kind == "replace" or (kind == "vocals" and source is None)):
            required.append(SEPARATION_ENGINE)
        if voice == "profile":
            required.extend(self._preparation_engines(stages, restoration, retake))
            required.append("seed-vc-accent" if accent_conversion else "seed-vc")
        ready = {engine["id"] for engine in self.engines.catalog() if engine["ready"]}
        missing = [ENGINE_NAMES[engine] for engine in required if engine not in ready]
        if missing:
            raise ValueError("Set up " + ", ".join(missing) + " before starting this job.")
        identifier = uuid4().hex
        snapshot = self._take_snapshot(identifier) if reference is not None else None
        recovery = None
        try:
            if snapshot is not None:
                # Join the copy before cancellation can release its workspace.
                copy_task = asyncio.create_task(asyncio.to_thread(_copy_take, reference, snapshot))
                try:
                    await asyncio.shield(copy_task)
                except asyncio.CancelledError:
                    while not copy_task.done():
                        try:
                            await asyncio.shield(copy_task)
                        except (asyncio.CancelledError, Exception):
                            pass
                    if not copy_task.cancelled():
                        copy_task.exception()
                    raise
            recipe = {"kind": kind, "spec": spec, "reference": snapshot is not None,
                      "reference_language": reference_language, "downloaded": bool(source_loader or saved_source),
                      "source": source_details, "youtube": youtube_details,
                      "youtube_metadata": youtube_metadata,
                      "replacement": replacement_details, "voice_details": voice_details,
                      "retake_from": retake_from}
            if source_loader is None or youtube_details:
                recovery = self._save_recovery(identifier, recipe, {"guide.wav": snapshot} if snapshot else {}, resume_from)
                if saved_source is not None and not (recovery / "downloaded.wav").is_file():
                    self._preserve(saved_source, recovery / "downloaded.wav")
                if selection:
                    saved = self._linked_snapshot(recovery, "source", selection)
                    self._preserve(selected_source, saved)
                    if not retake:
                        source = saved
                if replacement_selection:
                    saved = self._linked_snapshot(recovery, "replacement", replacement_selection)
                    self._preserve(replacement, saved)
                    replacement = saved
                linked = self._save_linked_stems(recovery, linked, source)
            style_snapshots = []
            for index, path in enumerate(style_paths):
                copy = recovery / f"reference-style-{index:02}{path.suffix}"
                self._preserve(path, copy)
                style_snapshots.append(copy)
            def render(work, report, stop):
                if style_snapshots:
                    from .music_transform import render_style_reference

                    names = render_style_reference(self, spec["conditioning_receipt"], style_references, style_snapshots,
                                                   work, report, stop, recovery=recovery, spec=spec)
                    return self._polish_mix(work, names, spec, report, stop)
                current_recovery = recovery
                track = source
                if selection and not retake:
                    track = self._normalize_linked_audio(track, work / "linked-source.wav", stop)
                if accent_excerpt is not None:
                    report("Preparing audio", 5, "Preparing the selected excerpt.")
                    start = round(accent_excerpt["start"] * RATE)
                    length = round(accent_excerpt["end"] * RATE) - start
                    clipped = work / "accent-excerpt.wav"
                    self._wav(track, clipped, stop, length, start_sample=start)
                    track = clipped
                if source_loader:
                    track, observed = self._load_source(source_loader, work, report, stop)
                    current_recovery = recovery or self._save_recovery(identifier, recipe, {"guide.wav": snapshot} if snapshot else {})
                    self._preserve(track, current_recovery / "downloaded.wav")
                    recipe["youtube_metadata"] = observed
                    self._write_recipe(current_recovery, recipe)
                    report("Getting audio from YouTube", None, "Downloaded audio saved.", checkpoint="downloaded",
                           source_metadata=observed)
                if source_loader and accent_conversion and _frames(track) > MAX_ACCENT_SOURCE_DURATION * RATE:
                    raise ValueError(f"Choose a song clip no longer than {MAX_ACCENT_SOURCE_DURATION} seconds for Polish accent conversion.")
                names = self._render(spec, work, snapshot, track, replacement, report, stop, current_recovery,
                                     retake, prior_levels, linked_stems=linked)
                return self._polish_mix(work, names, spec, report, stop)

            return self._enqueue(kind, render,
                                 identifier=identifier,
                                 vocal_restoration=restoration if voice == "profile" and stages["restore"] else None,
                                 vocal_processing=processing if voice == "profile" else None,
                                 vocal_stages=stages if voice == "profile" else None,
                                 parent_job_id=retry_of or parent_job_id or (selection or {}).get("job_id") or
                                 (replacement_selection or {}).get("job_id"), retry_of=retry_of, resume_stage=resume_stage,
                                 rerun_from="pre_swap_pitch" if retake_from else None, version_name=version_name,
                                 assignment=self._assignment(recipe),
                                 mix_settings=mix_settings if kind != "music" or "mastering" in mix_settings else None,
                                 pre_swap_pitch=guide_pitch if can_shift_guide else None)
        except BaseException:
            if recovery is not None:
                shutil.rmtree(recovery)
            if snapshot is not None:
                with suppress(OSError):
                    snapshot.unlink(missing_ok=True)
            raise

    async def cancel(self, job_id: str) -> dict:
        state = self._job(job_id)
        stop = self.stops.get(job_id)
        if stop is not None and state["status"] in {"queued", "running"}:
            self.user_cancelled.add(job_id)
            with closing(self._db()) as db, db:
                db.execute("""UPDATE jobs SET state=json_set(state, '$.cancel_requested', json('true'))
                    WHERE id=? AND json_extract(state, '$.status') IN ('queued', 'running')""", (job_id,))
            stop.set()
            if job_id != self.running_job:
                state.update(status="cancelled", phase="Cancelled", progress=None, finished_at=_now(),
                             message="The job was cancelled.")
                self._log_stage(state)
                self._persist(state)
                self.stops.pop(job_id, None)
        # Active workers write the final status after their process has stopped.
        return state

    async def close(self) -> None:
        self.closed = True
        for stop in self.stops.values():
            stop.set()
        try:
            if self.runner is not None:
                await asyncio.shield(self.runner)
        finally:
            if self.runner is None or self.runner.done():
                self._workspace_lock.close()
            else:
                self.runner.add_done_callback(lambda _: self._workspace_lock.close())

    async def _dispatch(self) -> None:
        while not self.queue.empty():
            state, run, stop = self.queue.get_nowait()
            identifier = state["id"]
            try:
                if (not stop.is_set() and self.foreground_busy
                        and self.foreground_busy()):
                    state.update(phase="Queued", message="Waiting for Live speech generation to finish.")
                    self._persist(state)
                    while not stop.is_set() and self.foreground_busy():
                        await asyncio.sleep(.25)
                if identifier in self.stops:
                    self.running_job = identifier
                    await asyncio.to_thread(self._execute, state, run, stop)
            finally:
                self.running_job = None
                with suppress(OSError):
                    self._take_snapshot(identifier).unlink(missing_ok=True)
                self.stops.pop(identifier, None)
                self.user_cancelled.discard(identifier)
                self.queue.task_done()

    @staticmethod
    def _log_stage(state, notice=None):
        events = state.setdefault("stage_log", [])
        now = _now()
        # Keep one row per run of a stage, keeping the first time and updating its latest progress.
        if events and events[-1]["phase"] == state["phase"]:
            entry = events[-1]
        else:
            if events:
                events[-1]["ended_at"] = now
            entry = {"phase": state["phase"], "at": now}
            events.append(entry)
            if len(events) > 64:
                del events[1]
        if notice:
            issues = entry.setdefault("issues", [])
            if notice not in issues:
                issues.append(notice)
        else:
            entry["detail"] = state["message"]
        if state["progress"] is not None or "progress" not in entry:
            entry["progress"] = state["progress"]

    def _execute(self, state, run, stop):
        last = 0.0

        def report(stage: str, progress: int | None, detail: str, *, vocal_levels: dict | None = None,
                   pitch_result: dict | None = None, checkpoint: str | None = None,
                   source_metadata: dict | None = None, transform_details: dict | None = None,
                   dry_source: Path | None = None, mastering_result: dict | None = None,
                   stage_progress: float | None = None, singer_analysis: dict | None = None,
                   imported_audio: dict | None = None) -> None:
            nonlocal last
            if checkpoint is None:
                _check(stop)
            now = time.monotonic()
            notice = STAGE_NOTICES.get(detail)
            if matched := re.fullmatch(r"Confirmed processing device: ([\w ()-]{1,80})", detail):
                state.setdefault("stage_devices", {})[stage] = matched[1]
            if vocal_levels is not None:
                state["vocal_levels"] = vocal_levels
            if transform_details is not None:
                state["transform_details"] = {**state.get("transform_details", {}), **transform_details}
            if dry_source is not None:
                directory = self._recovery_folder(state["id"]) / "dry-result"
                directory.mkdir(parents=True, exist_ok=True)
                if directory.resolve() != directory or dry_source.name not in {"mix.wav", "backing.wav"}:
                    raise ValueError("The dry mix workspace is invalid.")
                self._preserve(dry_source, directory / dry_source.name)
                state["dry_result"] = dry_source.name
                state["dry_artifact"] = self._result_link(state["id"], dry_source.name, dry_source)
                state["dry_artifact"]["url"] += "?preview=dry"
            if mastering_result is not None:
                state["mastering_result"] = mastering_result
            if singer_analysis is not None:
                state["singer_analysis"] = singer_analysis
            if imported_audio is not None:
                state["imported_audio"] = imported_audio
            if source_metadata is not None:
                assignment = state.get("assignment") or {}
                youtube = {**(assignment.get("source") or {}).get("youtube", {}), **source_metadata}
                state["assignment"] = {**assignment, "source": {"youtube": youtube}}
                state["render_details"] = {**state.get("render_details", {}),
                                           "source": {"type": "youtube", "youtube": youtube}}
            if checkpoint:
                state["resume_stage"] = checkpoint
                state["retry_available"] = True
            if (checkpoint or notice or matched or vocal_levels is not None or pitch_result is not None
                    or dry_source is not None or mastering_result is not None or singer_analysis is not None
                    or source_metadata is not None or transform_details is not None or imported_audio is not None
                    or stage != state["phase"] or now - last >= .25):
                state.update(phase=stage, progress=progress, message=detail)
                if stage_progress is None:
                    state.pop("stage_progress", None)
                else:
                    state["stage_progress"] = max(0, min(100, round(stage_progress)))
                if pitch_result is not None:
                    state["pitch_result"] = pitch_result
                self._log_stage(state, notice)
                self._persist(state)
                last = now
            if checkpoint:
                _check(stop)

        output = self.artifacts_path / state["id"]
        published = False
        try:
            _check(stop)
            self._render_budget(state)
            if not self._claim(state):
                return
            with TemporaryDirectory(dir=self.work, prefix=state["id"] + "-") as directory:
                work = Path(directory)
                (work / "out").mkdir()
                try:
                    names = run(work, report, stop)
                except (OSError, RuntimeError, ValueError) as error:
                    _check(stop)
                    if state["phase"] != "Polishing the mix" or not state.get("dry_result"):
                        raise
                    logger.warning("Akustia mix polish failed for %s", state["id"], exc_info=True)
                    names = sorted(path.name for path in (work / "out").iterdir()
                                   if path.is_file() and path.name in LABELS)
                    report("Polishing the mix", 99, "AI mix polish could not finish. The original mix is saved.",
                           mastering_result={**state["mastering_result"], "status": "failed",
                                             "reason": getattr(error, "reason", "stage_error")})
                if names and state.get("assignment", {}).get("lrc_granularity"):
                    names = self.append_lyric_outputs(state, work, names, report, stop)
                _check(stop)
                main_audio = next((name for name in ("mix.wav", "vocals.wav", "backing.wav") if name in names), None)
                if main_audio:
                    path = work / "out" / main_audio
                    with suppress(OSError, RuntimeError, ValueError):
                        report("Checking output levels", 99, "Measuring loudness, true peak and stereo balance.")
                        state["audio_quality"] = {**self._output_levels(path, stop, protect_mix=(
                            main_audio == "mix.wav" and state["kind"] != "repaint")), "name": main_audio}
                if ({"mix.wav", "vocals.wav", "backing.wav"}.issubset(names) and
                        (state.get("mastering_result") or {}).get("status") != "completed"):
                    with suppress(OSError, RuntimeError, ValueError):
                        paths = [work / "out" / name for name in ("mix.wav", "vocals.wav", "backing.wav")]
                        times = [(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                                 for path in paths for stat in (path.stat(),)]
                        mix = state.get("mix_settings") or {}
                        gains = _gain(mix, "vocal_gain_db"), _gain(mix, "backing_gain_db")
                        matches = _stems_reconstruct_mix(tuple(times), gains)
                        if not matches and any(gains):
                            matches = _stems_reconstruct_mix(tuple(times), (0., 0.))
                        state["stems_reconstruct_mix"] = matches
                _check(stop)
                message = {"setup": "The model is ready.", "video": "Your video is ready.", "audio-import": "Your imported audio is ready.",
                           "lyric-timing": "Your lyric timing draft is ready."}.get(state["kind"], "Your audio is ready.")
                state.update(status="completed", phase="Complete", progress=100, message=message, finished_at=_now(),
                             artifacts=[self._result_link(state["id"], name, work / "out" / name) for name in names])
                for key in ("resume_stage", "stage_progress", "dry_result", "dry_artifact", "worker_owner"):
                    state.pop(key, None)
                self._log_stage(state)
                if names:
                    self._write_result_receipt(work / "out", state)
                    (work / "out").replace(output)
                    published = True
                self._persist(state)
                folder = self._recovery_folder(state["id"])
                shutil.rmtree(folder / "dry-result", ignore_errors=True)
                with suppress(OSError):
                    for item in folder.iterdir():
                        if item.name in {"recipe.json", "downloaded.wav"} or item.name.startswith(("reference-", "image-")):
                            continue
                        if item.is_file():
                            item.unlink(missing_ok=True)
        except (Cancelled, InterruptedError):
            state.pop("worker_owner", None)
            if self.closed and state.get("retry_available") and state["id"] not in self.user_cancelled:
                state.update(status="failed", phase="interrupted", progress=None, requeue_on_start=True,
                             message="Mymio closed before this job finished. Submit the job again.", finished_at=_now())
            else:
                state.update(status="cancelled", phase="Cancelled", progress=None, message="The job was cancelled.",
                             finished_at=_now())
            self._log_stage(state)
            self._persist(state)
        except Exception as error:
            if published:
                logger.exception("Akustia saved the render, but the job record could not be updated for %s.", state["id"])
                return
            state.pop("worker_owner", None)
            failed_stage = state["phase"]
            diagnostic = getattr(error, "diagnostic_tail", "")
            reason = getattr(error, "reason", getattr(error, "code", "stage_error"))
            returncode = getattr(error, "returncode", None)
            detected = worker_reason(str(error))
            if reason in ("stage_error", "worker_exit") and detected != "worker_exit":
                reason = detected
            if isinstance(error, MemoryError):
                reason = "memory"
            elif isinstance(error, OSError) and error.errno == 28:
                reason = "disk_space"
            elif isinstance(error, TimeoutError):
                reason = "timeout"
            logger.error("Akustia job %s failed during %s (%s).%s", state["id"], failed_stage, reason,
                         f" Worker output:\n{diagnostic.rstrip()}" if diagnostic else "", exc_info=True)
            state["failed_stage"] = failed_stage
            state["failure"] = {"reason": reason, "exit_code": returncode}
            message = str(error) if isinstance(error, (RuntimeError, ValueError, FileNotFoundError)) else ""
            state.update(status="failed", phase="Failed", progress=None, artifacts=[],
                         message=message.strip()[:300] or "Akustia could not finish this job.", finished_at=_now())
            state["can_restart_stage"] = False
            with suppress(OSError):
                state["can_restart_stage"] = self._can_restart_stage(state, self._recovery_folder(state["id"]))
            self._log_stage(state)
            self._persist(state)

    def _mix(self, vocals, backing, frames, output, spec, stop):
        graph = (f'[0:a]volume={spec["vocal_gain_db"]}dB[v];'
                 f'[1:a]volume={spec["backing_gain_db"]}dB[b];'
                 f'[v][b]amix=inputs=2:duration=first:normalize=0,'
                 f'alimiter=limit=0.94:level=false:latency=true,apad=whole_len={frames},atrim=end_sample={frames}[mix]')
        self._media(["-i", vocals, "-i", backing, "-filter_complex", graph, "-map", "[mix]",
                     "-c:a", WORKSPACE_CODEC, output], stop, "The vocals and instrumental could not be mixed.")
        if _frames(output) != frames:
            raise ValueError("The synchronized mix did not match the song length.")

    def _polish_mix(self, work, names, spec, report, stop):
        preset = mastering_preset(spec.get("mastering", "off"))
        if preset == "off":
            return names

        name = next((name for name in ("mix.wav", "backing.wav") if name in names), None)
        if name is None:
            raise ValueError("Choose a full mix or backing track for AI mix polish.")
        source = work / "out" / name
        frames = _frames(source)
        phase = "Polishing the mix"
        report(phase, None, "The original mix is ready. Finishing AI mix polish.",
               dry_source=source, mastering_result={"status": "running", "preset": preset}, stage_progress=0)
        reference = self._vocal_levels(source, stop)
        if reference is None:
            raise ValueError("The mix is too quiet to polish.")

        with TemporaryDirectory(prefix="mix-polish-", dir=work) as scratch:
            folder = Path(scratch)
            result = folder / "polished.wav"
            final = folder / "final.wav"

            def progress(_stage, percent, detail):
                report(phase, None, detail, stage_progress=percent)

            self.engines.master_mix(source, result, {"prompt": MASTERING_PROMPTS[preset]}, progress, stop)
            _check(stop)
            import soundfile as sf

            audio = sf.info(result)
            if audio.samplerate <= 0 or abs(audio.frames * RATE / audio.samplerate - frames) > RATE / 10:
                raise ValueError("AI mix polish changed the song length.")
            measured = self._vocal_levels(result, stop)
            if measured is None:
                raise ValueError("AI mix polish returned audio that is too quiet to use.")
            volume = max(-12.0, min(12.0, reference["lufs"] - measured["lufs"]))
            chain = (f"volume={volume:.3f}dB,aresample=192000,"
                     "alimiter=limit=0.84:attack=4:release=65:level=false:latency=true,"
                     f"aresample={RATE},apad=whole_len={frames},atrim=end_sample={frames}")
            self._media(["-i", result, "-af", chain, "-ac", "2", "-c:a", WORKSPACE_CODEC, final],
                        stop, "The polished mix could not be exported.")
            if _frames(final) != frames:
                raise ValueError("The polished mix did not match the original timeline.")
            finished_levels = self._vocal_levels(final, stop)
            if finished_levels is None or finished_levels["true_peak_dbtp"] > -0.3:
                raise ValueError("The polished version did not meet the export level checks.")
            _check(stop)
            original = source.with_name(f"unmastered-{name}")
            self._preserve(source, original)
            final.replace(source)
        report(phase, 99, "The polished and original mixes are ready to compare.",
               mastering_result={"status": "completed", "preset": preset, "original_levels": reference,
                                 "finished_levels": finished_levels}, stage_progress=100)
        return [*names, original.name]

    def prepare_conversion_vocal(self, source: Path, target: Path, stop: Event, *,
                                 reduce_room_tail: bool = True, detect_echo: bool = True,
                                 high_pass: bool = True, low_pass: bool = True) -> dict:
        """Prepare a dry guide without trimming, resampling or moving any samples."""
        import numpy as np
        from scipy import signal
        import soundfile as sf

        _check(stop)
        frames = _frames(source)
        echo = _stable_echo(source, stop) if detect_echo else None
        if not echo and not (reduce_room_tail or high_pass or low_pass):
            self._preserve(source, target)
            return {"frames": frames, "echo_delay_ms": None, "echo_subtraction_gain": None}
        fft = (signal.ShortTimeFFT(signal.windows.hann(1024, sym=False).astype("float32"), 384, RATE)
               if reduce_room_tail else None)
        low_cut = signal.butter(2, 95, btype="highpass", fs=RATE, output="sos") if high_pass else None
        high_cut = signal.butter(2, 17000, btype="lowpass", fs=RATE, output="sos") if low_pass else None
        block, context = 8 * RATE, RATE // 4
        delay, gain = echo or (0, 0.)
        margin = max(context, 2 * delay)
        crossfade = np.linspace(0., 1., RATE // 8, dtype="float32")[:, None]
        previous_overlap = None
        with sf.SoundFile(source) as original, sf.SoundFile(target, "w", RATE, 2, subtype=WORKSPACE_PCM) as cleaned:
            for start in range(0, frames, block):
                _check(stop)
                end = min(frames, start + block)
                begin = max(0, start - context - margin)
                original.seek(begin)
                audio = original.read(min(frames, end + context) - begin, dtype="float32", always_2d=True)
                pad = min(9, len(audio) - 1)
                if low_cut is not None:
                    audio = signal.sosfiltfilt(low_cut, audio, axis=0, padlen=pad)
                if high_cut is not None:
                    audio = signal.sosfiltfilt(high_cut, audio, axis=0, padlen=pad)
                audio = audio.astype("float32", copy=False)
                if delay:
                    # A bounded two-term inverse cancels part of a stable copy.
                    # The second term limits the spurious double-delay copy
                    # that first-order subtraction alone would leave behind.
                    adjusted = audio.copy()
                    adjusted[delay:] -= gain * audio[:-delay]
                    adjusted[2 * delay:] += gain ** 2 * audio[:-2 * delay]
                    audio = adjusted
                processed = _reduce_room_tail(audio, fft) if fft is not None else audio
                audio = processed[start - begin:end - begin]
                overlap = processed[end - begin:end - begin + len(crossfade)]
                # Leave predictable headroom for the downstream voice model.
                # Scale the block only when a strong filter transient needs it.
                scale = min(1., .98 / max(.001, float(np.abs(processed).max())))
                audio *= scale
                if previous_overlap is not None:
                    length = len(previous_overlap)
                    fade = crossfade[:length]
                    audio[:length] = audio[:length] * fade + previous_overlap * (1. - fade)
                previous_overlap = overlap * scale
                cleaned.write(audio)
        _check(stop)
        if _frames(target) != frames:
            raise ValueError("The cleaned vocal did not match the song timing.")
        return {"frames": frames, "low_cut_hz": 95 if high_pass else None, "room_tail_reduction": reduce_room_tail,
                "echo_delay_ms": round(delay * 1000 / RATE, 2) if echo else None,
                "echo_subtraction_gain": round(gain, 3) if echo else None}

    def _vocal_levels(self, source: Path, stop: Event) -> dict | None:
        output = self._media(["-protocol_whitelist", "file,pipe", "-format_whitelist", AUDIO_FORMATS,
                              "-i", source, "-map", "0:a:0", "-af", "ebur128=peak=true:framelog=verbose",
                              "-f", "null", "-"], stop, "The vocal loudness could not be measured.", capture=True)
        summary = output.rsplit("Summary:", 1)[-1]
        loudness = re.search(r"\bI:\s*(-?\d+(?:\.\d+)?)\s+LUFS", summary)
        peak = re.search(r"\bPeak:\s*(-?\d+(?:\.\d+)?)\s+dBFS", summary)
        if not loudness or not peak or float(loudness[1]) <= -65:
            return None
        return {"lufs": float(loudness[1]), "true_peak_dbtp": float(peak[1])}

    def _output_levels(self, source, stop, *, protect_mix):
        import numpy as np
        import soundfile as sf

        levels = self._vocal_levels(source, stop) or {}
        true_peak = levels.get("true_peak_dbtp")
        if protect_mix and true_peak is not None and true_peak > -.3:
            attenuated = source.with_name("peak-checked.wav")
            gain = -.45 - true_peak
            try:
                self._media(["-i", source, "-af", f"volume={gain:.3f}dB", "-c:a", WORKSPACE_CODEC, attenuated],
                            stop, "The final mix level could not be reduced.")
                if _frames(attenuated) != _frames(source):
                    raise ValueError("The level check could not preserve the mix timing.")
                attenuated.replace(source)
            finally:
                attenuated.unlink(missing_ok=True)
            levels = {**(self._vocal_levels(source, stop) or {}), "peak_trim_db": round(gain, 2)}
        mid_power = side_power = 0.
        with sf.SoundFile(source) as audio:
            if audio.channels == 2:
                for block in audio.blocks(blocksize=65536, dtype="float32", always_2d=True):
                    _check(stop)
                    left, right = block.T
                    mid_power += float(np.sum(np.square(left + right), dtype="float64"))
                    side_power += float(np.sum(np.square(left - right), dtype="float64"))
        if mid_power + side_power > 1e-8:
            levels["stereo_ratio_db"] = round(10 * log10(max(side_power, 1e-12) / max(mid_power, 1e-12)), 1)
        return levels

    def _match_vocal_levels(self, source: Path, target: Path, frames: int, reference: dict | None, stop: Event,
                            *, pre_swap: bool = False) -> dict:
        measured = self._vocal_levels(source, stop)
        if measured is None and not pre_swap:
            self._wav(source, target, stop, frames)
            return {}
        target_lufs = reference["lufs"] if reference is not None else None
        peak_ceiling = min(-1.0, reference["true_peak_dbtp"]) if reference is not None else -1.0
        # FFmpeg's limiter has a minimum threshold. A temporary shared gain
        # keeps very quiet references in its range without altering their target.
        offset = max(0.0, -22.0 - peak_ceiling)
        limit = peak_ceiling + offset - .2
        gain_ceiling = 16.0
        if pre_swap and measured:
            # Keep the final limiter for brief peaks by limiting its input
            # gain to about 2 dB of reduction even when the LUFS target is high.
            gain_ceiling = min(gain_ceiling, peak_ceiling + 1.8 - measured["true_peak_dbtp"])
        gain = 0.0 if target_lufs is None or measured is None else target_lufs - measured["lufs"]
        gain = min(gain_ceiling, max(-24.0, gain))
        attack, release = (3, 45) if pre_swap else (5, 65)
        final = None
        for attempt in range(2):
            filters = (f"volume={gain + offset:.4f}dB,aresample=192000,"
                       f"alimiter=limit={10 ** (limit / 20):.6f}:attack={attack}:release={release}:level=false:latency=true,"
                       f"aresample={RATE},volume={-offset:.4f}dB,apad=whole_len={frames},atrim=end_sample={frames}")
            self._media(["-i", source, "-af", filters, "-c:a", WORKSPACE_CODEC, target], stop,
                        "The vocal could not be matched to the separated stem's level.")
            final = self._vocal_levels(target, stop)
            if not final:
                break
            remaining = target_lufs - final["lufs"] if target_lufs is not None and measured else 0.0
            excess = max(0.0, final["true_peak_dbtp"] - peak_ceiling)
            retry_gain = min(gain_ceiling, max(-24.0, gain + min(2.0, remaining)))
            if attempt == 0 and ((abs(remaining) > .3 and abs(retry_gain - gain) > .05) or excess > 0):
                gain = retry_gain
                limit -= excess
            else:
                break
        if final and final["true_peak_dbtp"] > peak_ceiling:
            # Resampling can reveal an intersample peak. Correct any residual
            # overshoot with constant attenuation, without another limiter pass.
            adjusted = target.with_name(target.stem + "-limited.wav")
            reduction = peak_ceiling - final["true_peak_dbtp"] - .15
            self._media(["-i", target, "-af", f"volume={reduction:.3f}dB", "-c:a", WORKSPACE_CODEC, adjusted], stop,
                        "The finished vocal peak could not be safely reduced.")
            adjusted.replace(target)
            final = self._vocal_levels(target, stop)
        return {"finished": final, "target_lufs": target_lufs, "peak_ceiling_dbtp": peak_ceiling,
                "limiter_dbtp": round(limit - offset, 2)}

    def prepare_swap_dynamics(self, source: Path, target: Path, frames: int, reference: dict | None, stop: Event) -> dict:
        """Set serial compression thresholds from this guide's active vocal."""
        import numpy as np
        import soundfile as sf

        def measure_envelope(path, window_ms, transients):
            window = RATE * window_ms // 1000
            envelopes = []
            with sf.SoundFile(path) as audio:
                for block in audio.blocks(blocksize=window * 240, dtype="float32", always_2d=True):
                    _check(stop)
                    if len(block) % window:
                        block = np.pad(block, ((0, (-len(block)) % window), (0, 0)))
                    chunks = block.reshape(-1, window, audio.channels)
                    if transients:
                        values = np.abs(chunks).max(axis=(1, 2))
                    else:
                        values = np.sqrt(np.square(chunks).mean(axis=1)).max(axis=1)
                    envelopes.append(values)
            db = 20 * np.log10(np.maximum(np.concatenate(envelopes), 1e-6))
            return db[db >= max(-60, float(db.max()) - 32)]

        length = f"apad=whole_len={frames},atrim=end_sample={frames}"
        with TemporaryDirectory(prefix="swap-dynamics-", dir=target.parent) as scratch:
            peak_caught = Path(scratch) / "peak-caught.wav"
            deessed = Path(scratch) / "deessed.wav"
            peaks = measure_envelope(source, 5, transients=True)
            if not len(peaks):
                return self._match_vocal_levels(source, target, frames, reference, stop, pre_swap=True)
            ordinary_peak, loud_peak = np.percentile(peaks, [95, 99.5])
            initial = self._vocal_levels(source, stop)
            peak_reduction = 3.0
            if reference and initial:
                # Project a loud transient to the original loudness before
                # comparing it with the original true-peak budget.
                level_offset = float(np.clip(reference["lufs"] - initial["lufs"], -12, 12))
                excess = loud_peak + level_offset - min(-1., reference["true_peak_dbtp"])
                peak_reduction = float(np.clip(3.0 + .25 * excess, 2, 4))
            peak_threshold = float(np.clip(max(ordinary_peak, loud_peak - peak_reduction / (1 - 1 / 8)), -54, 0))
            peak_filter = (f"acompressor=threshold={10 ** (peak_threshold / 20):.8f}:ratio=8:"
                           "attack=1.5:release=70:knee=1.5:detection=peak:link=maximum:makeup=1")
            self._media(["-i", source, "-af", f"{peak_filter},{length}", "-c:a", "pcm_f32le", peak_caught], stop,
                        "The vocal peaks could not be compressed.")
            caught = self._vocal_levels(peak_caught, stop)
            makeup = max(0.0, min(4.0, initial["lufs"] - caught["lufs"])) if initial and caught else 0.0
            if caught:
                makeup = min(makeup, max(0.0, -.1 - caught["true_peak_dbtp"]))
            phrases = measure_envelope(peak_caught, 25, transients=False)
            leveling = ""
            phrase_threshold = None
            if len(phrases):
                typical_phrase, loud_phrase = np.percentile(phrases, [70, 95]) + makeup
                phrase_reduction = 4.0
                if reference and caught:
                    level_excess = caught["lufs"] + makeup - reference["lufs"]
                    phrase_reduction = float(np.clip(4.0 + .25 * level_excess, 3, 6))
                preferred = typical_phrase - phrase_reduction / (1 - 1 / 3)
                loud_floor = loud_phrase - 6 / (1 - 1 / 3)
                phrase_threshold = float(np.clip(max(preferred, loud_floor), -54, 0))
                leveling = (f"acompressor=threshold={10 ** (phrase_threshold / 20):.8f}:ratio=3:"
                            "attack=18:release=200:knee=2.5:detection=rms:link=maximum:makeup=1,")
            # FFmpeg's de-esser expresses its maximum as (1 - m) * 48 dB.
            filters = f"volume={makeup:.4f}dB,{leveling}deesser=i=.48:m=.955:f=.55:s=o,{length}"
            self._media(["-i", peak_caught, "-af", filters, "-c:a", "pcm_f32le", deessed], stop,
                        "The vocal phrases could not be levelled and de-essed.")
            result = self._match_vocal_levels(deessed, target, frames, reference, stop, pre_swap=True)
            result.update(peak_compressor_dbfs=round(peak_threshold, 2),
                          phrase_compressor_dbfs=round(phrase_threshold, 2) if phrase_threshold is not None else None)
            return result

    def prepare_vocal_processing(self, source: Path, target: Path, frames: int, reference: dict | None,
                                 settings: dict, stop: Event, report, *, preview=None, analysis_source=None) -> dict:
        """Apply the selected stages in order and record the actual guide levels."""
        from .vocal_gain import analyze_vocal_gain, apply_auto_gain, apply_gain_rider

        _check(stop)
        automatic = _automatic_gain_modes(settings)
        if any(automatic.values()):
            report("Analyzing vocal levels", 0, "Finding the starting loudness and phrase levels before processing.")
            targets = analyze_vocal_gain(self, analysis_source or source, frames, stop, **automatic)
            settings = {**settings, **targets}
        levels = {}
        with TemporaryDirectory(prefix="vocal-gain-", dir=target.parent) as scratch:
            guide = source
            if settings["auto_gain"]:
                report("Matching guide loudness", 0, "Measuring sustained loudness and applying a fixed gain.")
                adjusted = Path(scratch) / "auto-gain.wav"
                levels["auto_gain"] = apply_auto_gain(self, guide, adjusted, frames, settings["auto_gain_lufs"], stop)
                if automatic["auto_gain"]:
                    levels["auto_gain"]["target_mode"] = "automatic"
                guide = adjusted
                if preview:
                    preview(guide, "auto-gain")
            if settings["gain_rider"]:
                report("Riding guide gain", 33, "Shaping phrase levels with smooth, bounded gain changes.")
                adjusted = Path(scratch) / "gain-rider.wav"
                levels["gain_rider"] = apply_gain_rider(self, guide, adjusted, frames, settings["rider_target_dbfs"],
                                                        settings["rider_range_db"], stop)
                if automatic["gain_rider"]:
                    levels["gain_rider"]["target_mode"] = "automatic"
                guide = adjusted
                if preview:
                    preview(guide, "gain-rider")
            if settings["dynamics"]:
                report("Preparing guide dynamics", 66, "Catching peaks, levelling phrases and softening sibilance.")
                levels.update(self.prepare_swap_dynamics(guide, target, frames, reference, stop))
                if preview:
                    preview(target, "dynamics")
            else:
                if guide == source:
                    shutil.copyfile(guide, target)
                else:
                    self._wav(guide, target, stop, frames)
                levels["finished"] = self._vocal_levels(target, stop)
        _check(stop)
        return levels

    def _dry_singer(self, source, guide, turns, work, frames, stop):
        aligned = work / "align-dry-singer.wav"
        target = work / f"dry-{guide.name}"
        self._wav(source, aligned, stop, frames)
        vocal_split.keep_turns(aligned, guide, target, turns, stop)
        aligned.unlink()
        return target

    def _finish_mix_vocal(self, dry, frames, work, recovery, settings, report, stop, reference=None, *,
                          start=93, end=97, vocal_only=False, pitch_preview=None):
        out = work / "out"
        source = dry
        pitch = settings["mix_pitch"]
        if pitch:
            source = out / "mix-pitched-vocals.wav"
            saved = recovery / source.name
            pitch_options = {"mode": "manual", "semitones": pitch}
            identity = self.stage_fingerprint(pitch_shift.ENGINE, pitch_options, dry)
            report("Shifting mix pitch", start, "Applying the selected pitch while keeping the vocal timing.")
            if self._matches_stage(recovery, source.stem, identity, saved):
                self._preserve(saved, source)
                report("Shifting mix pitch", end, "Reused the saved pitch-adjusted vocal.", checkpoint="mix_pitch")
            else:
                def progress(_stage, percent, detail):
                    current = None if percent is None else round(start + (end - start) * percent / 100)
                    report("Shifting mix pitch", current, detail)

                result = None
                if pitch_preview is None:
                    result = self.engines.shift_pitch(dry, None, source, pitch_options, progress, stop)
                else:
                    self._preserve(pitch_preview, source)
                if _frames(source) != frames:
                    raise ValueError("Pitch adjustment changed the vocal timing.")
                source.with_suffix(".json").unlink(missing_ok=True)
                self._preserve(source, saved)
                self._record_stage(recovery, source.stem, identity, saved)
                report("Shifting mix pitch", end, "Pitch-adjusted vocal saved.", pitch_result=result,
                       checkpoint="mix_pitch")
        report("Finishing the vocal", end, "Applying the selected EQ, compression and reverb.")
        final = out / "vocals.wav"
        saved_vocal = recovery / "mix-finished-vocals.wav"
        saved_levels = recovery / "mix-levels.json"
        gain = settings["vocal_gain_db"] if vocal_only else 0
        finishing = {key: settings[key] for key in ("vocal_eq_compression", "vocal_reverb")}
        identity = self.stage_fingerprint("mix-finish", {**finishing, "gain": gain, "frames": frames,
                                                          "reference_level": reference}, source)
        if self._matches_stage(recovery, saved_vocal.stem, identity, saved_vocal, saved_levels):
            self._preserve(saved_vocal, final)
            report("Finishing the vocal", end, "Reused the saved finished vocal.", checkpoint="mix_finished")
            return json.loads(saved_levels.read_text(encoding="utf-8"))
        target = final if not gain else work / "finished-vocal.wav"
        levels = self.finish_converted_vocal(source, target, frames, stop, reference, mix_settings=settings)
        if gain:
            self._media(["-i", target, "-af", f"volume={gain}dB,{VOCAL_PEAK_CONTROL}",
                         "-c:a", WORKSPACE_CODEC, final], stop, "The vocal level could not be applied.")
            if _frames(final) != frames:
                raise ValueError("The vocal level change did not match the song timing.")
            levels["finished"] = self._vocal_levels(final, stop)
        self._preserve(final, saved_vocal)
        level_file = work / saved_levels.name
        level_file.write_text(json.dumps(levels), encoding="utf-8")
        level_file.replace(saved_levels)
        self._record_stage(recovery, saved_vocal.stem, identity, saved_vocal, saved_levels)
        report("Finishing the vocal", end, "Finished vocal saved.", checkpoint="mix_finished")
        return levels

    def finish_converted_vocal(self, source: Path, target: Path, frames: int, stop: Event,
                                reference_level: dict | None = None, *, mix_settings=None) -> dict:
        _check(stop)
        length = f"apad=whole_len={frames},atrim=end_sample={frames}"
        fade = min(RATE // 100, frames)
        normalization = _room_gain_option(self.ffmpeg)
        settings = mix_settings or _mix_settings({})
        eq, offset, ratio, attack, release = MIX_EQ[settings["vocal_eq_compression"]]
        base = max(-30, min(-9, reference_level["lufs"] + 2)) if reference_level else -13.9794
        threshold = 10 ** ((base + offset) / 20)
        definition = (f"{eq},acompressor=threshold={threshold:.5f}:ratio={ratio}:attack={attack}:"
                      f"release={release}:makeup=1:knee=2.5:detection=rms")
        peak_filter = "" if reference_level else VOCAL_PEAK_CONTROL + ","
        graph = (f"[0:a:0]aresample={RATE},aformat=channel_layouts=stereo,{definition},{length},asplit=2[dry][send];"
                 f"[send][1:a:0]afir=irfmt=input:{normalization}:minp=256:maxp=2048,"
                 f"afade=t=out:start_sample={frames - fade}:nb_samples={fade}[room];"
                 f"[dry][room]amix=inputs=2:duration=first:normalize=0,{peak_filter}{length}[finished]")
        with TemporaryDirectory(prefix="vocal-room-", dir=self.work) as scratch:
            ir = Path(scratch) / "small-room.wav"
            _write_small_room(ir, settings["vocal_reverb"])
            prepared = Path(scratch) / "prepared.wav" if reference_level else target
            codec = "pcm_f32le" if reference_level else WORKSPACE_CODEC
            self._media([
                "-protocol_whitelist", "file,pipe", "-format_whitelist", AUDIO_FORMATS,
                "-i", source, "-i", ir, "-map", "[finished]", "-vn", "-sn", "-dn", "-filter_complex", graph,
                "-ac", "2", "-c:a", codec, "-t", str(MAX_DURATION + 1), prepared,
            ], stop, "The vocal could not be finished. Check that the Mymio audio tools are installed.")
            levels = self._match_vocal_levels(prepared, target, frames, reference_level, stop) if reference_level else {}
        if _frames(target) != frames:
            raise ValueError("The finished vocal did not match the song timing.")
        return levels

    def _convert_with_checkpoints(self, guide, take, output, spec, report, stop, work, recovery, name, spans=None):
        import soundfile as sf

        frames = _frames(guide)
        regions = vocal_split.conversion_regions(spans, frames, RATE)
        accent = spec.get("accent_conversion")
        if not accent and (regions or frames >= 30 * RATE):
            reference_seconds = sf.info(take).duration
            regions = vocal_split.checkpoint_regions(regions, frames, RATE, max(8, min(22, int(28 - reference_seconds))))
        session = getattr(self.engines, "conversion_session", None)
        converters = session(spec, stop) if session else nullcontext(self.engines.convert)
        if not regions:
            with converters as convert:
                convert(guide, take, output, spec, report, stop)
            if not accent and sf.info(output).duration + .24 < frames / RATE:
                raise ValueError("The converted vocal ended early. Retry the conversion to recover the missing audio.")
            return

        identity = self.stage_fingerprint("seed-vc", spec, guide, take)
        parts = []
        with converters as convert:
            for index, (first, last) in enumerate(regions, start=1):
                _check(stop)
                aligned = recovery / f"part-{index:02}-{name}"
                part_identity = {"input": identity, "start": first, "end": last} if identity else None
                if not self._matches_stage(recovery, aligned.stem, part_identity, aligned):
                    snippet = work / f"guide-part-{index:02}.wav"
                    converted = work / f"raw-part-{index:02}.wav"
                    requested_frames = last - first
                    self._wav(guide, snippet, stop, requested_frames, start_sample=first)

                    def section_progress(stage, percent, detail):
                        if percent is not None:
                            percent = (100 * (index - 1) + percent) / len(regions)
                        report(stage, percent, f"Vocal section {index}/{len(regions)}: {detail}")

                    convert(snippet, take, converted, spec, section_progress, stop)
                    if sf.info(converted).duration + .24 < requested_frames / RATE:
                        raise ValueError(f"Vocal section {index} ended early. Retry to continue from that section.")
                    finished = work / aligned.name
                    self._wav(converted, finished, stop, requested_frames)
                    finished.replace(aligned)
                    self._record_stage(recovery, aligned.stem, part_identity, aligned)
                    report("Converting the vocal", None, f"Saved vocal section {index}/{len(regions)}.", checkpoint="section")
                parts.append((first, last, aligned))
        vocal_split.assemble_regions(parts, output, frames, RATE, stop)

    def _check_accent_words(self, guide, output, work, stop):
        from difflib import SequenceMatcher
        from statistics import median

        if self.lyric_recognizer is None:
            return {"status": "unavailable"}
        try:
            recognize, _ = self.lyric_recognizer("pl")
        except (OSError, ValueError, RuntimeError):
            return {"status": "unavailable"}

        def read(path, name):
            folder = work / name
            folder.mkdir(exist_ok=True)
            duration = _frames(path) / RATE
            result = recognize(path, folder, duration, lambda *_args: None, stop)
            words = lyric_timing._source_words(result.get("cues", []) if isinstance(result, dict) else result, duration)
            return [word for word in words if not word.estimated and word.confidence >= .55]

        try:
            before, after = read(guide, "accent-original"), read(output, "accent-converted")
        except (OSError, ValueError, RuntimeError):
            _check(stop)
            return {"status": "inconclusive"}
        if len(before) < 3:
            return {"status": "inconclusive"}
        comparison = SequenceMatcher(None, [lyric_timing._key(word.text) for word in before],
                                     [lyric_timing._key(word.text) for word in after], autojunk=False)
        matches = [(left + offset, right + offset) for left, right, count in comparison.get_matching_blocks()
                   for offset in range(count)]
        retained = len(matches) / len(before)
        added = (len(after) - len(matches)) / len(before)
        drift = median(abs(before[left].start - after[right].start) for left, right in matches) if matches else None
        status = "review" if retained < .8 or added > .25 or (drift is not None and drift > .35) else "matched"
        return {"status": status, "word_retention": round(retained, 3), "original_words": len(before),
                "converted_words": len(after), "median_timing_error_seconds": round(drift, 3) if drift is not None else None}

    def _render(self, spec, work, reference, source, replacement, report, stop, recovery, retake, prior_levels,
                *, linked_stems=None):
        out = work / "out"
        kind = spec["kind"]
        generated_vocals = kind == "vocals" and source is None
        assets = []
        levels = {}

        def meter(start, end, phase=None):
            def progress(stage, percent, detail, **updates):
                result = None if percent is None else round(start + (end - start) * max(0, min(100, percent)) / 100)
                report(phase or stage, result, detail, **updates)
            return progress

        def checkpoint(path, stage, reason, progress=None):
            self._preserve(path, recovery / path.name)
            report(stage, progress, reason, checkpoint={"Generating music": "generated", "Converting the vocal": "converted",
                                                        "Preparing guide dynamics": "prepared"}[stage])

        if retake:
            separate = "backing.wav" in retake
        elif kind != "replace" and source is None:
            generated = work / "generated.wav"
            frames = round(spec["duration"] * RATE)
            report("Generating music", 2, "Creating a performance with the local model.")
            engine_request = {**spec, "pcm_subtype": WORKSPACE_PCM}
            generation_identity = self.stage_fingerprint("ace-step", engine_request)
            saved_audio = recovery / generated.name
            reused = self._matches_stage(recovery, generated.stem, generation_identity, saved_audio)
            metadata_path = recovery / "generated-metadata.json"
            details = None
            if reused:
                self._preserve(recovery / generated.name, generated)
                with suppress(OSError, ValueError):
                    details = json.loads(metadata_path.read_text(encoding="utf-8"))
            else:
                options = ({"lyric_checkpoint": recovery / "lyrics-plan.json"}
                           if getattr(self.engines, "lyric_checkpoints", False) else {})
                details = self.engines.music(engine_request, generated,
                                             meter(2, 88 if kind == "music" else 55), stop, **options)
                self._record_stage(recovery, generated.stem, generation_identity, generated)
                if isinstance(details, dict):
                    receipt = work / metadata_path.name
                    receipt.write_text(json.dumps(details, ensure_ascii=False, allow_nan=False), encoding="utf-8")
                    self._preserve(receipt, metadata_path)
            if isinstance(details, dict):
                report("Generating music", 88 if kind == "music" else 55, "Generated performance is ready.",
                       transform_details=details)
            _check(stop)
            if kind == "music":
                def prepare_export():
                    if not reused:
                        checkpoint(generated, "Generating music", "Generated performance saved.", 88)
                    report("Exporting", 93, "Preparing the WAV download.")

                from .music_transform import delivery_clocks

                mix = out / "mix.wav"
                self._export_music(generated, mix, stop, frames, prepare_export)
                report("Exporting", 97, "The WAV is ready.",
                       transform_details={"clocks": delivery_clocks(generated, mix, stop)})
                return ["mix.wav"]
            if not reused:
                checkpoint(generated, "Generating music", "Generated performance saved.", 55)
            source = work / "full-guide.wav"
            self._wav(generated, source, stop)
            separate = True
        else:
            separate = kind == "replace"
        count = _frames(source)
        if retake:
            vocal_source = source
            report("Guide ready", 4, "Reusing the saved isolated vocal and its preparation.")
            for name, path in retake.items():
                if name in ("original-vocals.wav", "vocal-stage-input.wav", "backing.wav", "guide.wav"):
                    self._preserve(path, out / name)
                    if name != "backing.wav":
                        assets.append(name)
            if prior_levels.get("separated"):
                levels["separated"] = prior_levels["separated"]
        elif separate:
            report("Separating vocals", 5 if kind == "replace" else 57, "Isolating the vocals and instrumental.")
            saved_vocal, saved_backing = recovery / "source-vocals.wav", recovery / "source-backing.wav"
            identity = self.stage_fingerprint(SEPARATION_ENGINE, {}, source)
            if linked_stems:
                vocal_source, backing_source = linked_stems
                report("Separating vocals", 48, "Reusing the vocal and backing from the selected render.")
            elif self._matches_stage(recovery, saved_vocal.stem, identity, saved_vocal, saved_backing):
                vocal_source, backing_source = saved_vocal, saved_backing
            else:
                vocal_source, backing_source = self.engines.separate(
                    source, work / "stems", meter(6 if kind == "replace" else 58, 48 if kind == "replace" else 74), stop)
                self._preserve(vocal_source, saved_vocal)
                self._preserve(backing_source, saved_backing)
                self._record_stage(recovery, saved_vocal.stem, identity, saved_vocal, saved_backing)
                report("Separating vocals", None, "Separated stems saved.", checkpoint="separated")
            raw_level = self._vocal_levels(vocal_source, stop)
            if raw_level:
                levels["separated"] = raw_level
                report("Measuring separated vocal", 49 if kind == "replace" else 75,
                       "Measured the vocal before cleanup and conversion.", vocal_levels=levels.copy())
            if generated_vocals:
                report("Finding singing", 75, "Keeping a section that includes the lead vocal.")
                full_vocals = work / "full-vocals.wav"
                self._wav(vocal_source, full_vocals, stop, count)
                count = round(spec["duration"] * RATE)
                guide_window = {}
                start = _singing_start(full_vocals, source, count, stop, evidence=guide_window)
                guide = out / "guide.wav"
                vocal_source = out / ("original-vocals.wav" if reference is not None else "dry-vocals.wav")
                window = {"start_sample": start, "fade_end": True}
                self._wav(source, guide, stop, count, **window)
                self._wav(backing_source, out / "backing.wav", stop, count, **window)
                self._wav(full_vocals, vocal_source, stop, count, **window)
                guide_window["levels"] = self._vocal_levels(vocal_source, stop)
                report("Finding singing", 76, "The saved guide includes the detected lead vocal.",
                       transform_details={"guide_window": guide_window})
                assets.append(guide.name)
                if reference is not None:
                    assets.append(vocal_source.name)
            else:
                self._wav(backing_source, out / "backing.wav", stop, count)
                if kind == "replace" or reference is not None:
                    original_vocals = out / "original-vocals.wav"
                    self._wav(vocal_source, original_vocals, stop, count)
                    vocal_source = original_vocals
                    assets.append("original-vocals.wav")
        else:
            vocal_source = source
        reference_level = levels.get("separated")
        if replacement is not None:
            vocal_source = replacement
        elif reference is not None:
            cleaning, dynamics, conversion, converted_end = (
                (50, 62, 65, 89) if kind == "replace" else (76, 83, 85, 94) if separate
                else (6, 35, 40, 94)
            )
            if not separate:
                reference_level = self._vocal_levels(vocal_source, stop)
                if reference_level:
                    levels["guide_input"] = reference_level
                    report("Measuring guide vocal", 4, "Measured the uploaded vocal before processing.",
                           vocal_levels=levels.copy())
            if not separate and not retake:
                guide_input = out / "vocal-stage-input.wav"
                shutil.copyfile(vocal_source, guide_input)
                assets.append(guide_input.name)
            current = self._prepare_stages(vocal_source, out, count, spec["vocal_stages"],
                                            spec["vocal_restoration"], cleaning, dynamics, report, stop, assets, recovery,
                                            borrowed=retake)
            prepared = work / "swap-guide.wav"

            def save_stage(path, stage):
                name = f"vocal-stage-{stage}.flac"
                self._preview(path, out / name, count, stop)
                assets.append(name)

            processing = spec["vocal_processing"]
            previews = [name for key, name in zip(("auto_gain", "gain_rider", "dynamics"), GUIDE_PROCESSING_PREVIEWS)
                        if processing[key]]
            guide_identity = self.stage_fingerprint("guide-dynamics", {"processing": processing, "frames": count,
                                                                        "reference_level": reference_level},
                                                    current, vocal_source)
            saved_guide = recovery / prepared.name
            saved_levels = recovery / "guide-levels.json"
            saved_previews = [recovery / name for name in previews]
            if self._matches_stage(recovery, prepared.stem, guide_identity, saved_guide, saved_levels, *saved_previews):
                self._preserve(saved_guide, prepared)
                for preview in saved_previews:
                    self._preserve(preview, out / preview.name)
                    assets.append(preview.name)
                guide_levels = json.loads(saved_levels.read_text(encoding="utf8"))
            else:
                if retake and all(name in retake for name in previews):
                    self._wav(retake[previews[-1]] if previews else current, prepared, stop, count)
                    guide_levels = {key: prior_levels[key] for key in
                                    ("auto_gain", "gain_rider", "target_lufs", "peak_ceiling_dbtp") if key in prior_levels}
                    guide_levels["finished"] = prior_levels.get("pre_swap") or self._vocal_levels(prepared, stop)
                    guide_levels.update(prior_levels.get("pre_swap_thresholds") or {})
                    for name in previews:
                        self._preserve(retake[name], out / name)
                        assets.append(name)
                else:
                    guide_levels = self.prepare_vocal_processing(current, prepared, count, reference_level,
                                                                  processing, stop, meter(dynamics, conversion),
                                                                  preview=save_stage, analysis_source=vocal_source)
                for preview in saved_previews:
                    self._preserve(out / preview.name, preview)
                level_file = work / saved_levels.name
                level_file.write_text(json.dumps(guide_levels), encoding="utf8")
                level_file.replace(saved_levels)
                self._record_stage(recovery, prepared.stem, guide_identity, prepared, saved_levels, *saved_previews)
                checkpoint(prepared, "Preparing guide dynamics", "Prepared vocal saved.")
            if _frames(prepared) != count:
                raise ValueError("The prepared vocal did not match the song timing.")
            pitch = spec.get("pre_swap_pitch", 0)
            guide = prepared
            if pitch:
                guide = work / "guide-pitched.wav"
                pitch_phase = "Shifting guide pitch"
                pitch_end = (dynamics + 2 * conversion) // 3
                pitch_options = {"mode": "manual", "semitones": pitch}
                pitch_identity = self.stage_fingerprint(pitch_shift.ENGINE, pitch_options, prepared)
                saved_pitch = recovery / guide.name
                report(pitch_phase, pitch_end, "Shifting the prepared guide before applying the selected voice.")
                if self._matches_stage(recovery, guide.stem, pitch_identity, saved_pitch):
                    self._preserve(saved_pitch, guide)
                else:
                    self.engines.shift_pitch(prepared, None, guide, pitch_options,
                                             meter(pitch_end, conversion, pitch_phase), stop)
                    if _frames(guide) != count:
                        raise ValueError("Pitch adjustment changed the vocal timing.")
                    self._preserve(guide, saved_pitch)
                    self._record_stage(recovery, guide.stem, pitch_identity, saved_pitch)
                save_stage(guide, "pre-swap-pitch")
                report(pitch_phase, conversion, "Pitch-adjusted guide saved.", checkpoint="pitched")
            if guide_levels["finished"]:
                levels["pre_swap"] = guide_levels["finished"]
                for key in ("auto_gain", "gain_rider", "target_lufs", "peak_ceiling_dbtp"):
                    if key in guide_levels:
                        levels[key] = guide_levels[key]
                if "limiter_dbtp" in guide_levels:
                    levels["pre_swap_thresholds"] = {
                        key: guide_levels.get(key)
                        for key in ("peak_compressor_dbfs", "phrase_compressor_dbfs", "limiter_dbtp")
                    }
                report("Guide ready", conversion, "Prepared the guide and measured its final level.",
                       vocal_levels=levels.copy())
            if spec.get("accent_conversion") is True:
                report("Applying Polish accent", conversion,
                       "Using the Polish reference recording for pronunciation. Listen back to check cadence and word timing.")
            else:
                report("Converting the vocal", conversion,
                       "Keeping the guide's performance and applying the selected voice.")
            converted = work / "converted.wav"
            conversion_engine = "seed-vc-accent" if spec.get("accent_conversion") else "seed-vc"
            conversion_identity = self.stage_fingerprint(conversion_engine, spec, guide, reference)
            saved_conversion = recovery / converted.name
            if self._matches_stage(recovery, converted.stem, conversion_identity, saved_conversion):
                self._preserve(saved_conversion, converted)
            else:
                self._convert_with_checkpoints(guide, reference, converted, spec, meter(conversion, converted_end),
                                               stop, work, recovery, "swap-guide.wav")
                self._record_stage(recovery, converted.stem, conversion_identity, converted)
                checkpoint(converted, "Converting the vocal", "Converted vocal saved.")
            vocal_source = converted
            if spec.get("accent_conversion") is True:
                report("Checking accent conversion", converted_end, "Comparing spoken words with the original guide.")
                accent_check = self._check_accent_words(guide, converted, work, stop)
                report("Checking accent conversion", converted_end,
                       "Accent preview ready. Compare it with the original before using it.",
                       transform_details={"accent_check": accent_check})
        if replacement is not None or reference is not None:
            self._preview(vocal_source, out / "vocal-stage-converted.flac", count, stop)
            assets.append("vocal-stage-converted.flac")
        dry = out / "dry-vocals.wav"
        if vocal_source != dry:
            self._wav(vocal_source, dry, stop, count)
        settings = _mix_settings(spec)
        levels.update(self._finish_mix_vocal(dry, count, work, recovery, settings, report, stop,
                                            reference_level, vocal_only=not separate))
        if reference_level:
            report("Finishing the vocal", 97, "Applied the measured vocal level and peak ceiling.",
                   vocal_levels=levels.copy())
        assets.append(dry.name)
        if settings["mix_pitch"]:
            assets.append("mix-pitched-vocals.wav")
        if not separate:
            return ["vocals.wav", *assets]
        report("Mixing", 98, "Combining the backing and vocal without changing the song length.")
        self._mix(out / "vocals.wav", out / "backing.wav", count, out / "mix.wav", spec, stop)
        return ["mix.wav", "vocals.wav", "backing.wav", *assets]
