"""Private Akustia workspace, owned jobs, and sample-aligned audio export."""

from __future__ import annotations

import asyncio
from array import array
from collections import OrderedDict
from contextlib import closing, suppress
from datetime import datetime, timezone
from functools import lru_cache
import json
import logging
from math import isfinite
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Event
import time
from uuid import uuid4
import wave

from . import lyric_timing, pitch_shift, vocal_split

from .adapters import (
    DEFAULT_RESTORATION, DEREVERB_ENGINE, ENHANCEMENT_ENGINE, Engines, RESTORATION_ENGINES,
    SEED_REFERENCE_MAX_SECONDS, SEPARATION_ENGINE, VOCAL_LANGUAGES, WorkerFailure, worker_reason,
)
from .quick_video_reactive import PALETTES as VIDEO_PALETTES


logger = logging.getLogger(__name__)

STAGE_NOTICES = {
    "Vulkan is unavailable. Retrying BS-RoFormer on CPU.": "cpu_fallback",
    "The Vulkan runner could not be installed. BS-RoFormer will use CPU.": "cpu_fallback",
    "Retrying stereo de-reverb on CPU.": "cpu_fallback",
    "Vulkan is unavailable. Vocal cleanup will use CPU.": "cpu_fallback",
    "Original audio was kept in sections without a usable restoration crossover.": "restoration_preserved",
}

RATE = 48000
MAX_DURATION = 600
MAX_UPLOAD = 200 * 1024 * 1024
MAX_ACCENT_SOURCE_DURATION = 30
SPLIT_INPUTS = ("original-vocals.wav", "vocal-stage-input.wav", "vocal-stage-high-pass.wav",
                "vocal-stage-dereverb.wav", "vocal-stage-denoise.wav", "vocal-stage-low-pass.wav",
                "vocal-stage-restoration.wav")
LYRIC_MIX_STEMS = ("dry-vocals.wav", "vocals.wav", "original-vocals.wav", "vocal-stage-input.wav", "guide.wav")
LYRIC_STEMS = {*LYRIC_MIX_STEMS, *SPLIT_INPUTS, "pitch-adjusted.wav", "mix-pitched-vocals.wav",
               *vocal_split.LABELS, *(f"replacement-{name}" for name in vocal_split.LABELS)}
CONVERTED_STEMS = ("dry-vocals.wav", "vocal-stage-converted.flac", "vocals.wav")
REMIX_STEMS = (*CONVERTED_STEMS, *reversed(SPLIT_INPUTS))
GUIDE_PROCESSING_PREVIEWS = ("vocal-stage-auto-gain.flac", "vocal-stage-gain-rider.flac", "vocal-stage-dynamics.flac")
MIN_GENERATION_DURATION = 10
MAX_GENERATION_DURATION = 180
ID = re.compile(r"[0-9a-f]{32}")
LABELS = {
    "pitch-adjusted.wav": "Pitch-adjusted vocals",
    **{f"replacement-{name}": f"Replacement {label.lower()}" for name, label in vocal_split.LABELS.items()},
    **{f"{stage}-{Path(name).stem}.flac": f"{title} · {label}" for
       stage, title in (("prepared", "Prepared"), ("pitched", "Pitch-adjusted"), ("converted", "Before finishing"))
       for name, label in vocal_split.LABELS.items()},
    **vocal_split.LABELS,
    "vocal-stage-input.wav": "Guide before processing",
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
    "mix.wav": "Full mix",
    "vocals.wav": "Vocals",
    "backing.wav": "Instrumental backing",
    "guide.wav": "Generated singing guide",
    "original-vocals.wav": "Original vocals",
    "dry-vocals.wav": "Dry vocals before mix effects",
    "mix-pitched-vocals.wav": "After mix pitch adjustment",
}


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
    pitch_shift.ENGINE: "Vocal pitch",
    vocal_split.ENGINE: "Singer analysis",
    "ace-step": "Music generation",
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
    try:
        with wave.open(str(path)) as audio:
            if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (RATE, 2, 2):
                raise ValueError("Expected a 48 kHz stereo PCM WAV.")
            count = audio.getnframes()
    except (OSError, EOFError, wave.Error) as error:
        raise ValueError("The result is not a readable WAV file.") from error
    if count < RATE // 20:
        raise ValueError("The audio is too short to use.")
    if count > MAX_DURATION * RATE:
        raise ValueError("The audio exceeds the 10-minute workspace limit.")
    return count


def _stable_echo(path: Path, stop: Event) -> tuple[int, float] | None:
    """Find consistent delayed copies in several different vocal passages."""
    import numpy as np
    from scipy import signal

    scan_rate = RATE // 6
    bandpass = signal.butter(2, (420, 3100), btype="bandpass", fs=scan_rate, output="sos")
    low, high = (int(scan_rate * seconds) for seconds in (.11, .55))
    passages = []
    with wave.open(str(path)) as audio:
        # Sample the song for repeated evidence. Normalize each passage before
        # scoring so a loud chorus cannot dominate quieter verses.
        count = audio.getnframes()
        for offset in np.linspace(0, max(0, count - 4 * RATE), min(12, max(1, count // (3 * RATE))), dtype=int):
            _check(stop)
            audio.setpos(int(offset))
            stereo = np.frombuffer(audio.readframes(4 * RATE), dtype="<i2").reshape(-1, 2)
            voice = signal.resample_poly(stereo.mean(axis=1), 1, 6)
            if len(voice) <= high * 2:
                continue
            voice = signal.sosfilt(bandpass, voice)
            level = np.dot(voice, voice)
            if level < len(voice) * 40 ** 2:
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


def _pcm_ac_power(block: bytes) -> float:
    samples = array("h", block)
    if sys.byteorder != "little":
        samples.byteswap()
    frames = len(samples) // 2
    if not frames:
        return 0.
    # Per-channel AC energy excludes offsets and keeps panned vocals.
    return max(sum(sample * sample for sample in channel) / frames -
               (sum(channel) / frames) ** 2 for channel in (samples[::2], samples[1::2]))


def _singing_start(path: Path, guide: Path, length: int, stop: Event) -> int:
    """Find a sustained vocal entrance in the isolated 48 kHz stereo stem."""
    block_frames = RATE // 5
    levels = []
    with wave.open(str(path)) as audio, wave.open(str(guide)) as mix:
        available = audio.getnframes()
        while block := audio.readframes(block_frames):
            _check(stop)
            vocal_power = _pcm_ac_power(block)
            mix_power = _pcm_ac_power(mix.readframes(block_frames))
            # Exclude low-level backing bleed even in a loud passage.
            levels.append(vocal_power if vocal_power >= mix_power * .05 ** 2 else 0.)
    # Require activity across three 200 ms slices within one second to
    # ignore isolated clicks. Both floors discard quiet separation residue.
    threshold = max(128 ** 2, max(levels, default=0.) / 100)
    active = [level >= threshold for level in levels]
    for index, heard in enumerate(active):
        if heard and sum(active[index:index + 5]) >= 3:
            before = RATE // 4
            return min(max(0, available - length), max(0, index * block_frames - before))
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
    return {"vocal_gain_db": _gain(spec, "vocal_gain_db"),
            "backing_gain_db": _gain(spec, "backing_gain_db"),
            "vocal_eq_compression": eq,
            "vocal_reverb": reverb,
            "mix_pitch": pitch_shift.options({"semitones": spec.get("mix_pitch", 0)})["semitones"]}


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

    records_assignments = True
    vocal_gain_modes = True
    mix_remix_available = True
    pre_swap_pitch_available = True
    records_source_metadata = True
    quick_video_motion = True
    quick_video_reactive = True
    quick_video_palettes = tuple(VIDEO_PALETTES)
    lyric_video_available = True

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
            for identifier, raw in db.execute("SELECT id, state FROM jobs"):
                state = json.loads(raw)
                if identifier in external_jobs:
                    continue
                if state["status"] in {"queued", "running"} or state.get("requeue_on_start"):
                    if state.get("retry_available"):
                        self.interrupted.append((state["created_at"], identifier, bool(state.get("resume_stage"))))
                    state.update(status="failed", phase="interrupted", progress=None, updated_at=_now(),
                                 message="Mymio closed before this job finished. Submit the job again.")
                    if state.get("retry_available"):
                        state["requeue_on_start"] = True
                    self._log_stage(state)
                    db.execute("UPDATE jobs SET state=? WHERE id=?", (json.dumps(state), identifier))
                if ID.fullmatch(identifier):
                    with suppress(OSError):
                        self._take_snapshot(identifier).unlink(missing_ok=True)
        self.queue = asyncio.Queue()
        self.runner: asyncio.Task | None = None
        self.running_job: str | None = None
        self.stops: dict[str, Event] = {}
        self.retries: set[str] = set()
        self.restart_phases: dict[str, str] = {}
        self.user_cancelled: set[str] = set()
        self.closed = False
        self.lyric_transcripts: OrderedDict[tuple, dict] = OrderedDict()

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
                ON CONFLICT(id) DO UPDATE SET state=excluded.state""",
                (state["id"], state["created_at"], json.dumps(state, ensure_ascii=False)))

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

    def job_page(self, before=None) -> dict:
        pending = tuple(self.stops.copy())
        stopping = self.user_cancelled.copy()
        with closing(self._db()) as db:
            base = "SELECT jobs.state, job_names.name FROM jobs LEFT JOIN job_names USING(id)"
            window, values = "", ()
            if before:
                cursor = db.execute("SELECT created_at FROM jobs WHERE id=?", (before,)).fetchone()
                if cursor is None:
                    raise FileNotFoundError("This render history page no longer exists.")
                window = " WHERE (jobs.created_at, jobs.id) < (?, ?)"
                values = (cursor[0], before)
            recent = [self._named_job(row) for row in db.execute(
                base + window + " ORDER BY jobs.created_at DESC, jobs.id DESC LIMIT 101", values)]
            active = {job["id"]: job for job in map(self._named_job, db.execute(
                base + " WHERE json_extract(jobs.state, '$.status') IN ('queued', 'running', 'cancelling')"))}
            page = {job["id"]: job for job in recent[:100]}
            if not before:
                page.update(active)
            missing = {job["song_job_id"] for job in page.values() if job.get("song_job_id")} - page.keys()
            for identifier in sorted(missing):
                result = db.execute(base + " WHERE jobs.id=?", (identifier,)).fetchone()
                if result:
                    page[identifier] = self._named_job(result)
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
        return {"jobs": list(page.values()), "next_cursor": recent[99]["id"] if len(recent) > 100 else None,
                "queue_positions_available": True}

    @staticmethod
    def _video_song_title(job):
        assignment = job.get("assignment") or {}
        source = (job.get("render_details") or {}).get("source") or assignment.get("source") or {}
        youtube = source.get("youtube") or {}
        title = source.get("file_name") or (youtube.get("title") if isinstance(youtube, dict) else None)
        if not title:
            title = source.get("prompt") or source.get("lyrics") or assignment.get("prompt") or assignment.get("lyrics")
        return " ".join(title.split())[:120] if isinstance(title, str) else ""

    def video_sources(self, query="", before=None):
        """List owned full mixes in a stable order without scanning media directories."""
        page_size = 20
        wanted = query.casefold().split()
        selected = []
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
                AND EXISTS (
                    SELECT 1 FROM json_each(mix.state, '$.artifacts') AS output
                    WHERE json_extract(output.value, '$.name') = 'mix.wav'
                )
                {boundary}
                ORDER BY mix.created_at DESC, mix.id DESC""", params)
            for state, name, root_state, root_name in rows:
                job = self._named_job((state, name))
                if not ID.fullmatch(job["id"]):
                    continue
                root = self._named_job((root_state, root_name)) if root_state is not None else job
                song = root.get("version_name") or self._video_song_title(root) or self._video_song_title(job)
                label = job.get("version_name") or song
                created = job["created_at"]
                haystack = " ".join((label, song, self._video_song_title(job), str(created))).casefold()
                if any(word not in haystack for word in wanted):
                    continue
                path = self.artifacts_path / job["id"] / "mix.wav"
                if not path.is_file() or path.resolve().parent != self.artifacts_path / job["id"]:
                    continue
                entry = {"jobId": job["id"], "name": "mix.wav", "label": label, "createdAt": created}
                entry["hasVocals"] = any(
                    item["name"] in LYRIC_MIX_STEMS
                    and (self.artifacts_path / job["id"] / item["name"]).is_file()
                    for item in job["artifacts"]
                )
                if song and song != label:
                    entry["source"] = song
                with suppress(OSError, EOFError, wave.Error, ZeroDivisionError):
                    with wave.open(str(path)) as audio:
                        entry["duration"] = audio.getnframes() / audio.getframerate()
                selected.append(entry)
                if len(selected) > page_size:
                    break
        return {"mixes": selected[:page_size],
                "nextCursor": selected[page_size - 1]["jobId"] if len(selected) > page_size else None}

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
                "lyric_video_available": self.lyric_video_available,
                "mix_remix_available": self.mix_remix_available, "vocal_gain_modes": self.vocal_gain_modes,
                "pre_swap_pitch_available": self.pre_swap_pitch_available}

    def _upload(self, identifier: str) -> Path:
        if not isinstance(identifier, str) or not ID.fullmatch(identifier):
            raise ValueError("Choose an uploaded audio file.")
        with closing(self._db()) as db:
            row = db.execute("SELECT frames FROM uploads WHERE id=?", (identifier,)).fetchone()
        path = self.uploads_path / (identifier + ".wav")
        if not row or not path.is_file() or path.resolve().parent != self.uploads_path:
            raise FileNotFoundError("This uploaded audio is missing. Upload it again.")
        return path

    def asset(self, job_id: str, name: str) -> Path:
        job = self._job(job_id)
        if job["status"] != "completed" or name not in LABELS or not any(
                part["name"] == name for part in job["artifacts"]):
            raise FileNotFoundError("This result does not exist.")
        path = self.artifacts_path / job_id / name
        if not path.is_file() or path.resolve().parent != self.artifacts_path / job_id:
            raise FileNotFoundError("This result is missing from the workspace.")
        return path

    def waveform(self, job_id, name):
        path = self.asset(job_id, name)
        if path.suffix not in {".wav", ".flac"}:
            raise ValueError("This result has no audio waveform.")
        stat = path.stat()
        return _waveform(path, stat.st_mtime_ns, stat.st_size)

    def _lyric_vocal(self, job_id, name):
        source = self.asset(job_id, name)
        if name in LYRIC_STEMS:
            return source, _frames(source) / RATE
        if name != "mix.wav":
            raise ValueError("Choose a full mix or isolated vocals to time lyrics.")
        frames = _frames(source)
        for stem in LYRIC_MIX_STEMS:
            try:
                vocal = self.asset(job_id, stem)
                if abs(_frames(vocal) - frames) <= RATE // 20:
                    return vocal, frames / RATE
            except (FileNotFoundError, ValueError):
                continue
        raise ValueError("This mix has no time-aligned isolated vocals. Split or replace the vocals first.")

    async def submit_lyric_timing(self, job_id, name, lyrics, language, transcribe, model):
        lyric_timing.validate_lyrics(lyrics)
        vocal, duration = await asyncio.to_thread(self._lyric_vocal, job_id, name)

        def prepare(work, report, stop):
            stat = vocal.stat()
            cache_key = (vocal, stat.st_size, stat.st_mtime_ns, language, model)
            if cache_key in self.lyric_transcripts:
                self.lyric_transcripts.move_to_end(cache_key)
                recognition = self.lyric_transcripts[cache_key]
            else:
                report("Timing lyrics", 5, "Listening to the isolated vocal.")
                recognition = transcribe(vocal, work, duration, report, stop)
                _check(stop)
                self.lyric_transcripts[cache_key] = recognition
                if len(self.lyric_transcripts) > 8:
                    self.lyric_transcripts.popitem(last=False)
            report("Timing lyrics", 95, "Matching the words to the supplied lyrics.")
            timings = lyric_timing.align_lyrics(recognition, lyrics, duration)
            timings["language"] = recognition.get("language") or language
            destination = work / "out" / "lyrics-timing.json"
            destination.write_text(json.dumps(timings, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            return [destination.name]

        return self._enqueue("lyric-timing", prepare, parent_job_id=job_id,
                             assignment={"source_job": job_id, "stem": vocal.name, "language": language})

    def lyric_timing_status(self, identifier):
        job = self._job(identifier)
        if job["kind"] != "lyric-timing":
            raise FileNotFoundError("This lyric timing draft does not exist.")
        result = {key: job[key] for key in ("id", "status", "phase", "progress", "message") if key in job}
        if job["status"] == "completed":
            artifact = self.asset(identifier, "lyrics-timing.json")
            result.update(json.loads(artifact.read_text(encoding="utf-8")))
        return result

    def _preview(self, source, destination, frames, stop):
        self._media(["-i", source, "-map", "0:a:0", "-af",
                     f"aresample=48000,apad=whole_len={frames},atrim=end_sample={frames}",
                     "-ac", "2", "-sample_fmt", "s16", "-c:a", "flac", "-compression_level", "2", destination],
                    stop, "A vocal stage could not be saved for comparison.")

    def _media(self, arguments: list, stop: Event, on_error: str, *, capture=False, timeout=180, cwd=None) -> str | None:
        _check(stop)
        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.")
        with TemporaryFile() as diagnostics:
            command = [self.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "info" if capture else "error",
                       "-y", *map(str, arguments)]
            flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                       stderr=diagnostics, cwd=cwd, **flags)
            started = time.monotonic()
            try:
                while process.poll() is None:
                    if stop.wait(.1):
                        raise Cancelled()
                    if time.monotonic() - started > timeout:
                        raise WorkerFailure("Processing took too long. Try a shorter clip.", "timeout")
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

    def _wav(self, source: Path, target: Path, stop: Event, length: int | None = None, *, start_sample=0, fade_end=False) -> int:
        filters = ["aresample=48000"]
        if start_sample:
            filters.extend([f"atrim=start_sample={start_sample}", "asetpts=PTS-STARTPTS",
                            f"afade=t=in:nb_samples={RATE // 20}"])
        if length is not None:
            filters.extend([f"apad=whole_len={length}", f"atrim=end_sample={length}"])
            if fade_end:
                fade = RATE // 20
                filters.append(f"afade=t=out:start_sample={length - fade}:nb_samples={fade}")
        self._media([
            "-protocol_whitelist", "file,pipe", "-format_whitelist", AUDIO_FORMATS,
            "-i", source, "-map", "0:a:0", "-vn", "-sn", "-dn",
            "-af", ",".join(filters), "-ac", "2", "-c:a", "pcm_s16le", "-t", str(MAX_DURATION + 1), target,
        ], stop, "The audio could not be decoded. Choose a valid audio file.")
        count = _frames(target)
        if length is not None and count != length:
            raise ValueError("The replacement did not match the song length.")
        return count

    def import_upload(self, temp_path: Path, filename: str) -> dict:
        path = Path(temp_path)
        if not path.is_file() or path.stat().st_size > MAX_UPLOAD:
            raise ValueError("Choose an audio file up to 200 MB and 10 minutes long.")
        identifier = uuid4().hex
        # Use the display name only. IDs, not client filenames, select storage paths.
        name = str(filename).replace("\\", "/").strip("/").rsplit("/", 1)[-1]
        name = "".join(char for char in name if char.isprintable()).strip()[:140] or "Audio"
        created = _now()
        with TemporaryDirectory(dir=self.work, prefix="upload-") as scratch:
            stamped = Path(scratch) / "upload.wav"
            count = self._wav(path, stamped, Event())
            dest = self.uploads_path / (identifier + ".wav")
            stamped.replace(dest)
            try:
                with closing(self._db()) as db, db:
                    db.execute("INSERT INTO uploads VALUES (?, ?, ?, ?)", (identifier, name, created, count))
            except BaseException:
                dest.unlink(missing_ok=True)
                raise
        return {"id": identifier, "name": name, "duration": count / RATE, "created_at": created}

    def _check_capacity(self) -> None:
        if self.closed:
            raise RuntimeError("Akustia is closing. Reopen the workspace to submit another job.")
        if len(self.stops) >= 8:
            raise RuntimeError("Up to eight Akustia jobs can wait or run at once.")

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
                            "guide-levels.json", "singer-turns.json", "mix-levels.json"):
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

    def _upload_details(self, identifier):
        if not identifier:
            return None
        with closing(self._db()) as db:
            row = db.execute("SELECT name, frames FROM uploads WHERE id=?", (identifier,)).fetchone()
        return {"upload_id": identifier, "file_name": row[0], "duration": row[1] / RATE} if row else {"upload_id": identifier}

    def _assignment(self, recipe):
        """Job history includes settings and selected identities, never local paths or media."""
        kind = recipe["kind"]
        spec = recipe.get("spec", {})
        excluded = {"kind", "profile_id", "reference_id", "source_id", "replacement_id"}
        if kind == "split":
            excluded.update(spec.keys() - {"singer_split", "vocal_stages", "vocal_restoration", "rights_confirmed"})
        if kind in ("music", "vocals", "replace") and spec.get("voice") != "profile":
            excluded.update(("vocal_stages", "vocal_restoration", "vocal_processing"))
        if kind == "replace" or spec.get("source_id"):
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
        if kind == "split-replace":
            assignment["assignments"] = [
                {"stem": name, "voice_reference": self._render_voice((recipe.get("voices") or {}).get(name)),
                 "pitch": recipe["pitches"].get(name), "pitch_job_id": recipe["pitch_sources"].get(name)}
                for name in recipe["tracks"]
            ]
            assignment["vocal_processing"] = recipe.get("processing", VOCAL_PROCESSING_DEFAULTS)
            assignment["rights_confirmed"] = True
            assignment["kept_stems"] = recipe.get("kept_stems", [])
            if recipe.get("base_version_id"):
                assignment["base_version_id"] = recipe["base_version_id"]
                assignment["reused_stems"] = recipe.get("reused_stems", [])
        for key in ("source_job", "stem", "settings", "stage", "options", "restoration", "device", "video_options",
                    "provenance", "mix_settings"):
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
        return self._render_fields(metadata or {}, ("upload_id", "file_name", "duration"))

    def _render_source(self, job, assignment):
        metadata = assignment.get("source") or {}
        if isinstance(metadata.get("youtube"), dict):
            youtube = self._render_fields(metadata["youtube"],
                                          ("url", "title", "start", "end", "duration", "video_duration"))
            return {"type": "youtube", "youtube": youtube}
        if upload := self._render_upload(metadata):
            return {"type": "file", **upload}
        if job["kind"] == "music" or (job["kind"] == "vocals" and (assignment.get("prompt") or assignment.get("lyrics"))):
            return {"type": "generated", **self._render_fields(assignment, (
                "prompt", "lyrics", "language", "seed", "duration", "instrumental",
            ))}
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
                steps = ("high_pass", "dereverb", "denoise", "low_pass", "restore")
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
        if name == "downloaded.wav":
            return 0
        if name == "generated.wav":
            return 1
        if name in {"source-vocals.wav", "source-backing.wav", "original-vocals.wav", "backing.wav"}:
            return 2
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

    def _restart_files(self, folder, target, stage):
        cutoff = {
            "downloading youtube audio": 0, "getting audio from youtube": 0,
            "generating music": 1, "synthesis": 1, "arrangement": 1,
            "separating vocals": 2, "separation": 2,
            "high-pass filter": 3, "removing stereo reverb": 4, "reducing vocal noise": 5,
            "low-pass filter": 6, "restoring guide": 7, "restoration": 7,
            "preparing guide dynamics": 8, "measuring guide vocal": 8, "guide ready": 8,
            "matching pitch": 9, "shifting guide pitch": 9, "conversion": 10, "converting the vocal": 10,
            "applying polish accent": 10, "finding singers": 10,
            "shifting mix pitch": 11, "finishing the vocal": 12, "exporting singer tracks": 12,
            "mixing": 13, "exporting": 13, "exporting stems": 13,
        }.get(stage.casefold())
        if cutoff is None:
            return None
        finished = {item.name.removeprefix("replacement-") for item in folder.glob("replacement-*.wav")}
        saved = []
        for path in folder.iterdir():
            if (path.name.startswith("reference-") or not path.is_file()
                    or (path.suffix not in (".wav", ".flac") and path.name not in
                        ("guide-levels.json", "singer-turns.json", "mix-levels.json"))):
                continue
            rank = self._checkpoint_rank(path.name)
            previously_finished = any(path.name.endswith(stem) for stem in finished)
            if rank < cutoff or (cutoff >= 8 and previously_finished):
                self._preserve(path, target / path.name)
                if rank < cutoff:
                    saved.append(rank)
        labels = ("downloaded", "generated", "separated", "high_pass", "dereverb", "denoise",
                  "low_pass", "restore", "prepared", "pitched", "converted", "mix_pitch", "finished")
        return labels[max(saved)] if saved else None

    async def recover_job(self, identifier, resume, source_factory=None, *, restart_stage=False):
        job = self._job(identifier)
        if job["status"] not in ("failed", "cancelled", "completed") or (resume and job["status"] == "completed"):
            raise ValueError("Choose a finished or stopped job to try again.")
        if identifier in self.retries or any(
                row.get("parent_job_id") == identifier and row["status"] in ("queued", "running")
                for row in self.versions(identifier)):
            raise ValueError("A retry or resume is already running for this job.")
        folder = self._recovery_folder(identifier)
        if not (folder / "recipe.json").is_file():
            raise ValueError("This older job did not save its inputs. Start it again from the available results.")
        if resume and not job.get("resume_stage"):
            raise ValueError("This job has no saved processing step. Use Retry from start.")
        phase = job.get("failed_stage") if restart_stage and job["status"] == "failed" else None
        if restart_stage and not phase:
            raise ValueError("This job did not record a failed stage. Use Resume or Retry from start.")
        recipe = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))
        self.retries.add(identifier)
        subset = None
        try:
            previous = folder if resume else None
            checkpoint = job.get("resume_stage") if resume else None
            if phase:
                self.restart_phases[identifier] = phase
                subset = TemporaryDirectory(prefix="restart-stage-", dir=self.recovery)
                previous = Path(subset.name)
                checkpoint = self._restart_files(folder, previous, phase)
            if recipe["kind"] == "split-replace":
                takes = {name: folder / f"reference-{name}" for name in recipe["tracks"]}
                return await self.submit_singer_replacement(
                    recipe["split"], takes, recipe["pitches"], recipe["pitch_sources"],
                    retry_of=identifier, resume_from=previous,
                    resume_stage=checkpoint,
                    voice_details=recipe.get("voices"), processing_device=recipe.get("device"),
                    processing_settings=recipe.get("processing"),
                    base_version_id=recipe.get("base_version_id"),
                    mix_settings=recipe.get("mix_settings"),
                )
            if recipe["kind"] == "remix":
                return await self.submit_remix(recipe["source_job"], recipe["mix_settings"], recipe["stem"],
                                               version_name=job.get("version_name", ""),
                                               retry_of=identifier, resume_from=previous, resume_stage=checkpoint)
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
                                               lyric_marker=(folder / "image-lyric-marker.bin").read_bytes()
                                               if options.get("custom_lyric_marker") else None, **animation)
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
        self._persist(state)
        stop = self.stops[identifier] = Event()
        self.queue.put_nowait((state, run, stop))
        if self.runner is None or self.runner.done():
            self.runner = asyncio.create_task(self._dispatch())
        return dict(state)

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

    async def submit_video(self, images, mode, position, transition, upload_id, job_id, name, *, retry_of=None,
                           image_names=None, motion="none", motion_speed="normal", bounce_size=20,
                           background="#161616", aspect="landscape", version_name="", lyrics=None, lyric_marker=None,
                           audio_motion_strength=45, visualizer="none", visualizer_palette="ice",
                           visualizer_position="lower", background_only=False):
        from . import lyric_overlay, quick_video

        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.")
        animation = {"motion": motion, "motion_speed": motion_speed, "bounce_size": bounce_size,
                     "background": background, "aspect": aspect, "audio_motion_strength": audio_motion_strength,
                     "visualizer": visualizer, "visualizer_palette": visualizer_palette,
                     "visualizer_position": visualizer_position, "background_only": background_only}
        quick_video.validate(mode, position, transition, images, **animation)
        if upload_id and not (job_id or name):
            source = self._upload(upload_id)
        elif not upload_id and job_id and name and Path(name).suffix.lower() in (".mp3", ".wav"):
            source = self.asset(job_id, name)
        else:
            raise ValueError("Choose an MP3 or WAV track for your video.")

        if lyrics is not None or lyric_marker is not None:
            duration = (await asyncio.to_thread(_frames, source)) / RATE if source.suffix.lower() == ".wav" else MAX_DURATION
            lyrics = lyric_overlay.validate(lyrics, lyric_marker, duration=duration)
            animation.update(lyrics=lyrics, lyric_marker=lyric_marker)

        def export(work, report, stop):
            report("Preparing video", 5, "Preparing the audio and images.")
            guide = work / "track.wav"
            frames = self._wav(source, guide, stop)
            report("Rendering video", None, "Rendering MP4. This can take a moment.")
            return quick_video.render(self._media, guide, frames / RATE, images,
                                      mode, position, transition, work, stop, **animation)

        identifier = uuid4().hex
        video_options = {"mode": mode, "position": position, "transition": transition,
                         "image_count": len(images), "image_names": image_names,
                         **{key: animation[key] for key in quick_video.DEFAULTS}}
        if lyrics is not None:
            video_options.update(lyric_lines=len(lyrics["lines"]), lyric_effect=lyrics["style"]["effect"],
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
        stages = {"high_pass": True, "dereverb": True, "denoise": True, "low_pass": True, "restore": True}
        overrides = spec.get("vocal_stages", {})
        if (not isinstance(overrides, dict) or not overrides.keys() <= stages.keys()
                or any(type(value) is not bool for value in overrides.values())):
            raise ValueError("Choose which vocal preparation steps to enable.")
        return {**stages, **overrides}, restoration

    @staticmethod
    def _preparation_engines(stages, restoration, cached=()):
        return [engine for key, engine, asset in (
            ("dereverb", DEREVERB_ENGINE, "vocal-stage-dereverb.wav"),
            ("denoise", ENHANCEMENT_ENGINE, "vocal-stage-denoise.wav"),
            ("restore", restoration, "vocal-stage-restoration.wav"),
        ) if stages[key] and asset not in cached]

    def _prepare_stages(self, source, out, frames, stages, restoration, start, end, report, stop, assets, recovery=None):
        order = (
            ("high_pass", "high-pass", "Applying the 95 Hz high-pass."),
            ("dereverb", "dereverb", "Removing stereo reverb."),
            ("denoise", "denoise", "Reducing vocal noise."),
            ("low_pass", "low-pass", "Applying the 17 kHz low-pass."),
            ("restore", "restoration", "Restoring the vocal before conversion."),
        )
        enabled = [step for step in order if stages[step[0]]]
        for index, (key, name, message) in enumerate(enabled):
            first = start + index * (end - start) / len(enabled)
            last = start + (index + 1) * (end - start) / len(enabled)
            phase = {"low_pass": "Low-pass filter", "high_pass": "High-pass filter",
                     "dereverb": "Removing stereo reverb", "denoise": "Reducing vocal noise",
                     "restore": "Restoring guide"}[key]
            report(phase, round(first), message)
            target = out / f"vocal-stage-{name}.wav"

            def progress(_stage, percent, detail):
                value = None if percent is None else round(first + (last - first) * percent / 100)
                report(phase, value, detail)

            saved = recovery / target.name if recovery else None
            if saved and saved.is_file():
                self._preserve(saved, target)
            elif key in ("high_pass", "low_pass"):
                self.prepare_conversion_vocal(source, target, stop, reduce_room_tail=False, detect_echo=False,
                                              high_pass=key == "high_pass", low_pass=key == "low_pass")
            elif key == "restore":
                self.engines.restore_vocal(restoration, source, target, progress, stop)
            elif key == "dereverb":
                self.engines.dereverb_vocal(source, target, progress, stop)
            else:
                self.engines.enhance_vocal(source, target, progress, stop)
            if _frames(target) != frames:
                raise ValueError("A vocal preparation step changed the track length.")
            if saved and not saved.is_file():
                self._preserve(target, saved)
                report(phase, round(last), message, checkpoint=key)
            source = target
            assets.append(target.name)
        return source

    def _submit_split(self, spec, source_loader=None, *, retry_of=None, resume_from=None,
                      resume_stage=None, saved_source=None, youtube_details=None, youtube_metadata=None):
        options = vocal_split.settings(spec.get("singer_split", {}))
        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.")
        if spec.get("rights_confirmed") is not True:
            raise ValueError("Confirm that you have permission to use the selected recording or voice.")
        source = None if source_loader else saved_source or self._upload(spec.get("source_id"))
        stages, restoration = self._preparation_settings(spec)
        required = {vocal_split.ENGINE}
        if not options["isolated"]:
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
                  "source": self._upload_details(spec.get("source_id")), "youtube": youtube_details,
                  "youtube_metadata": youtube_metadata}
        recovery = None
        if not source_loader or youtube_details:
            recovery = self._save_recovery(job_id, recipe, {}, resume_from)
            if saved_source is not None and not (recovery / "downloaded.wav").is_file():
                self._preserve(saved_source, recovery / "downloaded.wav")

        def run(work, report, stop):
            out = work / "out"
            current_recovery = recovery
            track = source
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
                if prior_vocal.is_file() and prior_backing.is_file():
                    self._preserve(prior_vocal, vocals)
                    self._preserve(prior_backing, backing_path)
                else:
                    raw, backing = self.engines.separate(track, work / "stems", separate_progress, stop)
                    self._wav(raw, vocals, stop, frames)
                    self._wav(backing, backing_path, stop, frames)
                    self._preserve(vocals, prior_vocal)
                    self._preserve(backing_path, prior_backing)
                    report("Separating vocals", None, "Separated stems saved.", checkpoint="separated")
                stems.extend(("original-vocals.wav", "backing.wav"))
            if options["isolated"]:
                preview = out / "vocal-stage-input.wav"
                shutil.copyfile(vocals, preview)
                stems.append(preview.name)
            vocals = self._prepare_stages(vocals, out, frames, stages, restoration, 35, 60, report, stop, stems, current_recovery)
            return [*self._split_vocal(vocals, work, options, report, stop, current_recovery), *stems]

        try:
            return self._enqueue("split", run, singer_split=options, vocal_stages=stages, identifier=job_id,
                                 parent_job_id=retry_of, retry_of=retry_of, resume_stage=resume_stage,
                                 vocal_restoration=restoration if stages["restore"] else None, assignment=self._assignment(recipe))
        except BaseException:
            if recovery:
                shutil.rmtree(recovery)
            raise

    def _split_vocal(self, vocals, work, options, report, stop, recovery):
        out = work / "out"
        mono = work / "singer-input.wav"
        self._media(["-i", vocals, "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", mono], stop,
                    "Could not prepare the vocal track for analysis.")
        report("Finding singers", 61, "Identifying singers in the vocal track.")
        def split_progress(stage, percent, detail):
            report(stage, None if percent is None else 61 + round(percent * .24), detail)
        saved = recovery / "singer-turns.json"
        if saved.is_file():
            turns = json.loads(saved.read_text(encoding="utf8"))
        else:
            turns = self.engines.analyze_singers(mono, work / "turns.json", options, split_progress, stop)
            pending = work / saved.name
            pending.write_text(json.dumps(turns), encoding="utf8")
            pending.replace(saved)
            report("Finding singers", 85, "Singer analysis saved.", checkpoint="analysis")
        report("Exporting singer tracks", 88, "Preparing synchronized WAV tracks.")
        return vocal_split.write_stems(vocals, out, turns, options, stop, layout=out / "singer-layout.json")


    async def rerun_split(self, identifier, stage, raw_options, restoration=None, version_name="",
                          *, retry_of=None, resume_from=None, resume_stage=None):
        job = self._job(identifier)
        if job["kind"] != "split" or job["status"] != "completed":
            raise ValueError("Choose a completed singer split.")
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
            return [*self._split_vocal(current, work, options, report, stop, recovery), *assets]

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

    async def submit_pitch(self, identifier, name, settings, reference=None, reference_upload=None, version_name="",
                           *, retry_of=None, voice_details=None, reference_info=None):
        adjustment = pitch_shift.options(settings)
        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.")
        if name not in ("vocals.wav", "original-vocals.wav", "pitch-adjusted.wav") and name not in vocal_split.LABELS:
            raise ValueError("Choose an isolated vocal or individual singer track.")
        source = self.asset(identifier, name)
        if reference_upload:
            reference = self._upload(reference_upload)
        matching = adjustment["mode"] != "manual"
        if matching != bool(reference):
            raise ValueError("Choose a reference recording to match pitch.")
        self._require_pitch()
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
            result = self.engines.shift_pitch(guide, take, output, adjustment, report, stop)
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
        vocals = self.asset(identifier, stem)
        backing = self.asset(identifier, "backing.wav") if "backing.wav" in available else None
        if backing is None and source["kind"] == "split-replace":
            original_split = (source.get("assignment") or {}).get("source_job")
            if original_split and any(part["name"] == "backing.wav" for part in self._job(original_split)["artifacts"]):
                backing = self.asset(original_split, "backing.wav")
        settings = _mix_settings(settings)
        prior_settings = source.get("mix_settings") or {}
        reuse_pitch = (settings["mix_pitch"] and stem == "dry-vocals.wav" and "mix-pitched-vocals.wav" in available
                       and settings["mix_pitch"] == prior_settings.get("mix_pitch"))
        pitched = self.asset(identifier, "mix-pitched-vocals.wav") if reuse_pitch else None
        if settings["mix_pitch"] and pitched is None:
            self._require_pitch()
        reuse_finished = (backing is not None and stem == "dry-vocals.wav" and "vocals.wav" in available
                          and all(settings[key] == prior_settings.get(key)
                                  for key in ("vocal_eq_compression", "vocal_reverb", "mix_pitch")))
        finished_vocal = self.asset(identifier, "vocals.wav") if reuse_finished else None
        prior_levels = source.get("vocal_levels") or {}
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
                if pitched is not None:
                    self._preserve(pitched, recovery / pitched.name)
                levels = self._finish_mix_vocal(
                    dry, frames, work, recovery, settings, report, stop, reference,
                    start=15, end=90, vocal_only=backing is None)
                measurements = {"separated": reference, **levels} if reference else None
            else:
                report("Finishing the vocal", 85, "Reusing the vocal mix effects from the completed render.")
                self._preserve(finished_vocal, out / "vocals.wav")
                if pitched is not None:
                    self._preserve(pitched, out / pitched.name)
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
            return names

        try:
            return self._enqueue("remix", render, identifier=job_id, parent_job_id=retry_of or identifier,
                                 version_name=version_name, retry_of=retry_of, resume_stage=resume_stage,
                                 assignment=self._assignment(recipe), mix_settings=settings, pre_swap_pitch=guide_pitch)
        except BaseException:
            shutil.rmtree(recovery)
            raise

    async def submit_singer_replacement(self, identifier, takes, pitches=None, pitch_sources=None, version_name="",
                                        *, retry_of=None, resume_from=None, resume_stage=None, voice_details=None,
                                        processing_device=None, processing_settings=None, base_version_id=None,
                                        mix_settings=None):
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
        engine = next((item for item in self.engines.catalog() if item["id"] == "seed-vc" and item["ready"]), None)
        if not engine:
            raise ValueError("Set up voice swap before starting this job.")
        device = processing_device or engine.get("device", "auto")
        conversion_settings = {"device": device}
        processing = _vocal_processing_settings(processing_settings)
        mix_settings = _mix_settings(mix_settings)
        shifts = {name: pitch_shift.options(settings) for name, settings in (pitches or {}).items()}
        if not shifts.keys() <= takes.keys():
            raise ValueError("Choose replacement voices before setting pitch for those singers.")
        if shifts or mix_settings["mix_pitch"]:
            self._require_pitch()
        originals = {name: self.asset(identifier, name) for name in vocal_split.LABELS if name in available}
        automatic_gain = any(_automatic_gain_modes(processing).values())
        raw_input = next((self.asset(identifier, name) for name in ("original-vocals.wav", "vocal-stage-input.wav")
                          if name in available), None) if automatic_gain else None
        rendered = self._rendered_stems(identifier, base_version_id, originals, takes)
        backing = self.asset(identifier, "backing.wav") if "backing.wav" in available else None
        pitch_sources = pitch_sources or {}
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
        layout_path = self.artifacts_path / identifier / "singer-layout.json"
        layout = {}
        if layout_path.is_file() and layout_path.resolve().parent == self.artifacts_path / identifier:
            layout = json.loads(layout_path.read_text(encoding="utf8"))
        job_id = uuid4().hex
        recipe = {"kind": "split-replace", "split": identifier, "tracks": sorted(takes),
                  "pitches": shifts, "pitch_sources": pitch_sources, "voices": voice_details, "device": device,
                  "processing": processing, "mix_settings": mix_settings,
                  "base_version_id": base_version_id, "reused_stems": sorted(rendered),
                  "kept_stems": sorted(originals.keys() - takes.keys() - rendered.keys())}
        recovery = await asyncio.to_thread(self._save_recovery, job_id, recipe, takes, resume_from)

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
                report("Converting the vocal", round(start), "Applying the selected voice to a singer.")
                raw = recovery / f"raw-{name}"
                finished = work / f"finished-{name}"
                guide = originals[name]
                prepared = recovery / f"prepared-{name}"
                saved_output = recovery / f"replacement-{name}"
                levels = None
                if not prepared.is_file() or not saved_output.is_file():
                    levels = self._vocal_levels(guide, stop)
                if not prepared.is_file():
                    pending = work / prepared.name
                    gain_options = {}
                    if raw_input is not None:
                        raw_guide = work / "unprocessed-singer.wav"
                        vocal_split.keep_turns(raw_input, guide, raw_guide, layout.get(name), stop)
                        gain_options["analysis_source"] = raw_guide
                    elif automatic_gain:
                        gain_options["analysis_source"] = guide

                    def gain_progress(stage, percent, detail):
                        report(stage, round(start), detail)

                    self.prepare_vocal_processing(adjusted_sources.get(name, guide), pending, frames, levels,
                                                  processing, stop, gain_progress, **gain_options)
                    pending.replace(prepared)
                    report("Converting the vocal", round(start), "Prepared vocal saved.", checkpoint="prepared")

                def progress(stage, percent, detail, **updates):
                    result = None if percent is None else round(start + width * percent / 100)
                    report(stage, result, detail, **updates)

                if name in shifts:
                    adjusted = recovery / f"adjusted-{name}"
                    normalized_take = work / f"pitch-reference-{name}"
                    match_to = None
                    if not adjusted.is_file() and shifts[name]["mode"] != "manual":
                        self._wav(take, normalized_take, stop)
                        match_to = normalized_take

                    def pitch_progress(stage, percent, detail):
                        progress(stage, None if percent is None else percent * .3, detail)

                    if not adjusted.is_file():
                        pending = work / adjusted.name
                        self.engines.shift_pitch(prepared, match_to, pending, shifts[name], pitch_progress, stop)
                        pending.replace(adjusted)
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
                if not raw.is_file():
                    pending = work / raw.name
                    self._convert_with_checkpoints(prepared, take, pending, conversion_settings, conversion_progress,
                                                   stop, work, recovery, name, layout.get(name))
                    pending.replace(raw)
                    report("Converting the vocal", None, "Converted vocal saved.", checkpoint="converted")
                filename = f"converted-{Path(name).stem}.flac"
                self._preview(raw, out / filename, frames, stop)
                outputs.append(filename)
                target = out / f"replacement-{name}"
                if not saved_output.is_file():
                    self.finish_converted_vocal(raw, finished, frames, stop, levels)
                    vocal_split.keep_turns(finished, guide, target, layout.get(name), stop)
                    self._preserve(target, saved_output)
                    report("Finishing the vocal", None, "Completed singer track saved.", checkpoint="finished")
                else:
                    self._preserve(saved_output, target)
                dry_tracks[name] = self._dry_singer(raw, guide, layout.get(name), work, frames, stop)
                outputs.append(target.name)
            report("Mixing", 92, "Mixing replaced and original singers.")
            dry = out / "dry-vocals.wav"
            sources = [argument for track in dry_tracks.values() for argument in ("-i", track)]
            if len(dry_tracks) == 1:
                self._preserve(next(iter(dry_tracks.values())), dry)
            else:
                self._media([*sources, "-filter_complex",
                             f"amix=inputs={len(dry_tracks)}:normalize=0,alimiter=limit=0.990:level=false:latency=true",
                             "-c:a", "pcm_s16le", dry], stop, "The singer tracks could not be mixed.")
            if _frames(dry) != frames:
                raise ValueError("The finished vocal did not match the song timing.")
            input_name = "original-vocals.wav" if backing else "vocal-stage-input.wav"
            reference = self._vocal_levels(self.asset(identifier, input_name), stop) if input_name in available else None
            levels = self._finish_mix_vocal(dry, frames, work, recovery, mix_settings, report, stop, reference,
                                            start=92, end=97, vocal_only=backing is None)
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
            return ["vocals.wav", *outputs, dry.name]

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
                     version_name="") -> dict:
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
        if type(accent_conversion) is not bool:
            raise ValueError("Choose whether to enable Polish accent conversion.")
        if accent_conversion:
            if kind != "replace" or voice != "profile" or spec.get("replacement_id"):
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
        if any((reference, spec.get("source_id"), spec.get("replacement_id"), voice == "profile")) and spec.get("rights_confirmed") is not True:
            raise ValueError("Confirm that you have permission to use the selected recording or voice.")
        retake, prior_levels = self._pre_swap_assets(retake_from) if retake_from else ({}, {})
        source = retake.get("original-vocals.wav") or retake.get("vocal-stage-input.wav")
        if source is None:
            source = self._upload(spec["source_id"]) if spec.get("source_id") else saved_source
        replacement = self._upload(spec["replacement_id"]) if spec.get("replacement_id") else None
        if voice == "profile" and (reference is None or not reference.is_file()):
            raise ValueError("Choose an available recording from My Voices.")
        if kind == "replace":
            if (source is None and source_loader is None) or (replacement is not None) == (voice == "profile"):
                raise ValueError("Choose a song and either a replacement vocal or a voice from My Voices.")
            if source is not None and source == replacement:
                raise ValueError("Choose a separate isolated vocal recording.")
            if accent_conversion and source is not None and _frames(source) > MAX_ACCENT_SOURCE_DURATION * RATE:
                raise ValueError(f"Choose a song clip no longer than {MAX_ACCENT_SOURCE_DURATION} seconds for Polish accent conversion.")
        else:
            if replacement is not None or (source and (kind != "vocals" or voice != "profile")):
                raise ValueError("A guide recording is supported when creating vocals with My Voices.")
            if kind == "music" and voice == "profile":
                raise ValueError("Choose Vocals to create singing with a voice from My Voices.")
            if not source and not str(spec.get("prompt") or "").strip() and not str(spec.get("lyrics") or "").strip():
                raise ValueError("Enter a musical prompt or lyrics.")
            if not source:
                duration = spec.get("duration", 30)
                if (isinstance(duration, bool) or not isinstance(duration, (float, int)) or
                        not MIN_GENERATION_DURATION <= duration <= MAX_GENERATION_DURATION):
                    raise ValueError("Choose a duration between 10 and 180 seconds.")
                spec["duration"] = duration
            if kind == "vocals":
                spec["instrumental"] = False
            else:
                spec.setdefault("instrumental", False)
        if source is None and source_loader is None and spec.get("seed") is None:
            spec["seed"] = int.from_bytes(os.urandom(4), "big") & 0x7fffffff
        mix_settings = _mix_settings(spec)
        if mix_settings["mix_pitch"] or guide_pitch:
            if kind == "music":
                raise ValueError("Create isolated vocals before adjusting their pitch.")
            self._require_pitch()
        spec.update(mix_settings)
        required = []
        if source is None and source_loader is None:
            required.append("ace-step")
        if not retake and (kind == "replace" or (kind == "vocals" and source is None)):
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
                      "source": self._upload_details(spec.get("source_id")), "youtube": youtube_details,
                      "youtube_metadata": youtube_metadata,
                      "replacement": self._upload_details(spec.get("replacement_id")), "voice_details": voice_details,
                      "retake_from": retake_from}
            if source_loader is None or youtube_details:
                recovery = self._save_recovery(identifier, recipe, {"guide.wav": snapshot} if snapshot else {}, resume_from)
                if saved_source is not None and not (recovery / "downloaded.wav").is_file():
                    self._preserve(saved_source, recovery / "downloaded.wav")
            def render(work, report, stop):
                current_recovery = recovery
                track = source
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
                return self._render(spec, work, snapshot, track, replacement, report, stop, current_recovery,
                                    retake, prior_levels)

            return self._enqueue(kind, render,
                                 identifier=identifier,
                                 vocal_restoration=restoration if voice == "profile" and stages["restore"] else None,
                                 vocal_processing=processing if voice == "profile" else None,
                                 vocal_stages=stages if voice == "profile" else None,
                                 parent_job_id=retry_of or parent_job_id, retry_of=retry_of, resume_stage=resume_stage,
                                 rerun_from="pre_swap_pitch" if retake_from else None, version_name=version_name,
                                 assignment=self._assignment(recipe), mix_settings=mix_settings if kind != "music" else None,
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
        if self.runner is not None:
            await asyncio.shield(self.runner)

    async def _dispatch(self) -> None:
        while not self.queue.empty():
            state, run, stop = self.queue.get_nowait()
            identifier = state["id"]
            try:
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
                   source_metadata: dict | None = None) -> None:
            nonlocal last
            if checkpoint is None:
                _check(stop)
            now = time.monotonic()
            notice = STAGE_NOTICES.get(detail)
            if vocal_levels is not None:
                state["vocal_levels"] = vocal_levels
            if source_metadata is not None:
                assignment = state.get("assignment") or {}
                youtube = {**(assignment.get("source") or {}).get("youtube", {}), **source_metadata}
                state["assignment"] = {**assignment, "source": {"youtube": youtube}}
                state["render_details"] = {**state.get("render_details", {}),
                                           "source": {"type": "youtube", "youtube": youtube}}
            if checkpoint:
                state["resume_stage"] = checkpoint
                state["retry_available"] = True
            if (checkpoint or notice or vocal_levels is not None or pitch_result is not None
                    or source_metadata is not None or stage != state["phase"] or now - last >= .25):
                state.update(phase=stage, progress=progress, message=detail)
                if pitch_result is not None:
                    state["pitch_result"] = pitch_result
                self._log_stage(state, notice)
                self._persist(state)
                last = now
            if checkpoint:
                _check(stop)

        output = self.artifacts_path / state["id"]
        moved = False
        try:
            _check(stop)
            state.update(status="running", phase="Starting", message="Preparing the audio workspace.", started_at=_now())
            self._log_stage(state)
            self._persist(state)
            with TemporaryDirectory(dir=self.work, prefix=state["id"] + "-") as directory:
                work = Path(directory)
                (work / "out").mkdir()
                names = run(work, report, stop)
                _check(stop)
                if names:
                    (work / "out").replace(output)
                    moved = True
                message = {"setup": "The model is ready.", "video": "Your video is ready.",
                           "lyric-timing": "Your lyric timing draft is ready."}.get(state["kind"], "Your audio is ready.")
                state.update(status="completed", phase="Complete", progress=100, message=message, finished_at=_now(),
                             artifacts=[{"name": name, "label": LABELS[name],
                                         "url": f'/api/akustia/jobs/{state["id"]}/assets/{name}'} for name in names])
                state.pop("resume_stage", None)
                self._log_stage(state)
                self._persist(state)
                folder = self._recovery_folder(state["id"])
                with suppress(OSError):
                    for item in folder.iterdir():
                        if item.name in {"recipe.json", "downloaded.wav"} or item.name.startswith(("reference-", "image-")):
                            continue
                        item.unlink(missing_ok=True)
        except (Cancelled, InterruptedError):
            if self.closed and state.get("retry_available") and state["id"] not in self.user_cancelled:
                state.update(status="failed", phase="interrupted", progress=None, requeue_on_start=True,
                             message="Mymio closed before this job finished. Submit the job again.", finished_at=_now())
            else:
                state.update(status="cancelled", phase="Cancelled", progress=None, message="The job was cancelled.",
                             finished_at=_now())
            self._log_stage(state)
            self._persist(state)
        except Exception as error:
            if moved:
                for name in names:
                    (output / name).unlink(missing_ok=True)
                output.rmdir()
            failed_stage = state["phase"]
            diagnostic = getattr(error, "diagnostic_tail", "")
            reason = getattr(error, "reason", "stage_error")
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
            self._log_stage(state)
            self._persist(state)

    def _mix(self, vocals, backing, frames, output, spec, stop):
        graph = (f'[0:a]volume={spec["vocal_gain_db"]}dB[v];'
                 f'[1:a]volume={spec["backing_gain_db"]}dB[b];'
                 f'[v][b]amix=inputs=2:duration=first:normalize=0,'
                 f'alimiter=limit=0.94:level=false:latency=true,apad=whole_len={frames},atrim=end_sample={frames}[mix]')
        self._media(["-i", vocals, "-i", backing, "-filter_complex", graph, "-map", "[mix]",
                     "-c:a", "pcm_s16le", output], stop, "The vocals and instrumental could not be mixed.")
        if _frames(output) != frames:
            raise ValueError("The synchronized mix did not match the song length.")

    def prepare_conversion_vocal(self, source: Path, target: Path, stop: Event, *,
                                 reduce_room_tail: bool = True, detect_echo: bool = True,
                                 high_pass: bool = True, low_pass: bool = True) -> dict:
        """Prepare a dry guide without trimming, resampling or moving any samples."""
        import numpy as np
        from scipy import signal

        _check(stop)
        frames = _frames(source)
        echo = _stable_echo(source, stop) if detect_echo else None
        fft = (signal.ShortTimeFFT(signal.windows.hann(1024, sym=False).astype("float32"), 384, RATE)
               if reduce_room_tail else None)
        low_cut = signal.butter(2, 95, btype="highpass", fs=RATE, output="sos") if high_pass else None
        high_cut = signal.butter(2, 17000, btype="lowpass", fs=RATE, output="sos") if low_pass else None
        block, context = 8 * RATE, RATE // 4
        delay, gain = echo or (0, 0.)
        margin = max(context, 2 * delay)
        crossfade = np.linspace(0., 1., RATE // 8, dtype="float32")[:, None]
        previous_overlap = None
        with wave.open(str(source)) as original, wave.open(str(target), "wb") as cleaned:
            cleaned.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
            for start in range(0, frames, block):
                _check(stop)
                end = min(frames, start + block)
                begin = max(0, start - context - margin)
                original.setpos(begin)
                data = np.frombuffer(original.readframes(min(frames, end + context) - begin), dtype="<i2")
                audio = data.reshape(-1, 2).astype("float32") / 32768.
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
                scale = min(.96, .98 / max(.001, float(np.abs(processed).max())))
                audio *= scale
                if previous_overlap is not None:
                    length = len(previous_overlap)
                    fade = crossfade[:length]
                    audio[:length] = audio[:length] * fade + previous_overlap * (1. - fade)
                previous_overlap = overlap * scale
                cleaned.writeframesraw(np.rint(audio * 32767).astype("<i2").tobytes())
        _check(stop)
        if _frames(target) != frames:
            raise ValueError("The cleaned vocal did not match the song timing.")
        return {"frames": frames, "low_cut_hz": 78, "room_tail_reduction": reduce_room_tail,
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
            self._media(["-i", source, "-af", filters, "-c:a", "pcm_s16le", target], stop,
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
            self._media(["-i", target, "-af", f"volume={reduction:.3f}dB", "-c:a", "pcm_s16le", adjusted], stop,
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
                          start=93, end=97, vocal_only=False):
        out = work / "out"
        source = dry
        pitch = settings["mix_pitch"]
        if pitch:
            source = out / "mix-pitched-vocals.wav"
            saved = recovery / source.name
            report("Shifting mix pitch", start, "Applying the selected pitch while keeping the vocal timing.")
            if saved.is_file():
                self._preserve(saved, source)
                report("Shifting mix pitch", end, "Reused the saved pitch-adjusted vocal.", checkpoint="mix_pitch")
            else:
                def progress(_stage, percent, detail):
                    current = None if percent is None else round(start + (end - start) * percent / 100)
                    report("Shifting mix pitch", current, detail)

                result = self.engines.shift_pitch(dry, None, source, {"mode": "manual", "semitones": pitch},
                                                  progress, stop)
                if _frames(source) != frames:
                    raise ValueError("Pitch adjustment changed the vocal timing.")
                source.with_suffix(".json").unlink(missing_ok=True)
                self._preserve(source, saved)
                report("Shifting mix pitch", end, "Pitch-adjusted vocal saved.", pitch_result=result,
                       checkpoint="mix_pitch")
        report("Finishing the vocal", end, "Applying the selected EQ, compression and reverb.")
        final = out / "vocals.wav"
        saved_vocal = recovery / "mix-finished-vocals.wav"
        saved_levels = recovery / "mix-levels.json"
        if saved_vocal.is_file() and saved_levels.is_file():
            self._preserve(saved_vocal, final)
            report("Finishing the vocal", end, "Reused the saved finished vocal.", checkpoint="mix_finished")
            return json.loads(saved_levels.read_text(encoding="utf-8"))
        gain = settings["vocal_gain_db"] if vocal_only else 0
        target = final if not gain else work / "finished-vocal.wav"
        levels = self.finish_converted_vocal(source, target, frames, stop, reference, mix_settings=settings)
        if gain:
            self._media(["-i", target, "-af", f"volume={gain}dB,{VOCAL_PEAK_CONTROL}",
                         "-c:a", "pcm_s16le", final], stop, "The vocal level could not be applied.")
            if _frames(final) != frames:
                raise ValueError("The vocal level change did not match the song timing.")
            levels["finished"] = self._vocal_levels(final, stop)
        self._preserve(final, saved_vocal)
        level_file = work / saved_levels.name
        level_file.write_text(json.dumps(levels), encoding="utf-8")
        level_file.replace(saved_levels)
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
            codec = "pcm_f32le" if reference_level else "pcm_s16le"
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
        frames = _frames(guide)
        regions = vocal_split.conversion_regions(spans, frames, RATE)
        # The accent workflow takes one short phrase and preserves its own timing.
        if not regions and frames >= 30 * RATE and not spec.get("accent_conversion"):
            import soundfile as sf

            reference_seconds = sf.info(take).duration
            regions = vocal_split.checkpoint_regions([], frames, RATE, max(8, min(22, int(28 - reference_seconds))))
        if not regions:
            self.engines.convert(guide, take, output, spec, report, stop)
            return

        parts = []
        for index, (first, last) in enumerate(regions, start=1):
            _check(stop)
            aligned = recovery / f"part-{index:02}-{name}"
            if not aligned.is_file() or _frames(aligned) != last - first:
                snippet = work / f"guide-part-{index:02}.wav"
                converted = work / f"raw-part-{index:02}.wav"
                self._wav(guide, snippet, stop, last - first, start_sample=first)

                def section_progress(stage, percent, detail):
                    if percent is not None:
                        percent = (100 * (index - 1) + percent) / len(regions)
                    report(stage, percent, f"Vocal section {index}/{len(regions)}: {detail}")

                self.engines.convert(snippet, take, converted, spec, section_progress, stop)
                finished = work / aligned.name
                self._wav(converted, finished, stop, last - first)
                finished.replace(aligned)
                report("Converting the vocal", None, f"Saved vocal section {index}/{len(regions)}.", checkpoint="section")
            parts.append((first, last, aligned))
        vocal_split.assemble_regions(parts, output, frames, RATE, stop)

    def _render(self, spec, work, reference, source, replacement, report, stop, recovery, retake, prior_levels):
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

        def checkpoint(path, stage, reason):
            self._preserve(path, recovery / path.name)
            report(stage, None, reason, checkpoint={"Generating music": "generated", "Converting the vocal": "converted",
                                                    "Preparing guide dynamics": "prepared"}[stage])

        if retake:
            separate = "backing.wav" in retake
        elif kind != "replace" and source is None:
            generated = work / "generated.wav"
            frames = round(spec["duration"] * RATE)
            report("Generating music", 2, "Creating a performance with the local model.")
            if (recovery / generated.name).is_file():
                self._preserve(recovery / generated.name, generated)
            else:
                self.engines.music(spec, generated, meter(2, 88 if kind == "music" else 55), stop)
                checkpoint(generated, "Generating music", "Generated performance saved.")
            _check(stop)
            if kind == "music":
                report("Exporting", 93, "Preparing the WAV download.")
                self._wav(generated, out / "mix.wav", stop, frames, fade_end=True)
                return ["mix.wav"]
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
                elif not (recovery / name).is_file():
                    self._preserve(path, recovery / name)
            if prior_levels.get("separated"):
                levels["separated"] = prior_levels["separated"]
        elif separate:
            report("Separating vocals", 5 if kind == "replace" else 57, "Isolating the vocals and instrumental.")
            saved_vocal, saved_backing = recovery / "source-vocals.wav", recovery / "source-backing.wav"
            if saved_vocal.is_file() and saved_backing.is_file():
                vocal_source, backing_source = saved_vocal, saved_backing
            else:
                vocal_source, backing_source = self.engines.separate(
                    source, work / "stems", meter(6 if kind == "replace" else 58, 48 if kind == "replace" else 74), stop)
                self._preserve(vocal_source, saved_vocal)
                self._preserve(backing_source, saved_backing)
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
                start = _singing_start(full_vocals, source, count, stop)
                guide = out / "guide.wav"
                vocal_source = out / ("original-vocals.wav" if reference is not None else "dry-vocals.wav")
                window = {"start_sample": start, "fade_end": True}
                self._wav(source, guide, stop, count, **window)
                self._wav(backing_source, out / "backing.wav", stop, count, **window)
                self._wav(full_vocals, vocal_source, stop, count, **window)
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
                                           spec["vocal_restoration"], cleaning, dynamics, report, stop, assets, recovery)
            prepared = work / "swap-guide.wav"

            def save_stage(path, stage):
                name = f"vocal-stage-{stage}.flac"
                self._preview(path, out / name, count, stop)
                assets.append(name)

            processing = spec["vocal_processing"]
            final_preview = next((name for enabled, name in zip(
                ("dynamics", "gain_rider", "auto_gain"), reversed(GUIDE_PROCESSING_PREVIEWS)
            ) if processing[enabled]), None)
            borrowed_guide = retake.get(final_preview) if final_preview else current
            if retake and borrowed_guide and not (recovery / prepared.name).is_file():
                self._wav(borrowed_guide, prepared, stop, count)
                guide_levels = {key: prior_levels[key] for key in
                                ("auto_gain", "gain_rider", "target_lufs", "peak_ceiling_dbtp") if key in prior_levels}
                guide_levels["finished"] = prior_levels.get("pre_swap") or self._vocal_levels(prepared, stop)
                guide_levels.update(prior_levels.get("pre_swap_thresholds") or {})
                level_file = work / "guide-levels.json"
                level_file.write_text(json.dumps(guide_levels), encoding="utf-8")
                level_file.replace(recovery / level_file.name)
                checkpoint(prepared, "Preparing guide dynamics", "Reused the prepared vocal.")
            if (recovery / prepared.name).is_file():
                self._preserve(recovery / prepared.name, prepared)
                for name in GUIDE_PROCESSING_PREVIEWS:
                    preview = recovery / name
                    if preview.is_file():
                        self._preserve(preview, out / preview.name)
                        assets.append(preview.name)
                level_file = recovery / "guide-levels.json"
                guide_levels = json.loads(level_file.read_text(encoding="utf8")) if level_file.is_file() else {
                    "finished": self._vocal_levels(prepared, stop),
                }
            else:
                guide_levels = self.prepare_vocal_processing(current, prepared, count, reference_level,
                                                             spec["vocal_processing"], stop, meter(dynamics, conversion),
                                                             preview=save_stage, analysis_source=vocal_source)
                for name in assets:
                    if name.endswith(".flac"):
                        self._preserve(out / name, recovery / name)
                level_file = work / "guide-levels.json"
                level_file.write_text(json.dumps(guide_levels), encoding="utf8")
                level_file.replace(recovery / level_file.name)
                checkpoint(prepared, "Preparing guide dynamics", "Prepared vocal saved.")
            if _frames(prepared) != count:
                raise ValueError("The prepared vocal did not match the song timing.")
            pitch = spec.get("pre_swap_pitch", 0)
            guide = prepared
            if pitch:
                guide = work / "guide-pitched.wav"
                pitch_phase = "Shifting guide pitch"
                pitch_end = (dynamics + 2 * conversion) // 3
                report(pitch_phase, pitch_end, "Shifting the prepared guide before applying the selected voice.")
                if (recovery / guide.name).is_file():
                    self._preserve(recovery / guide.name, guide)
                else:
                    self.engines.shift_pitch(prepared, None, guide, {"mode": "manual", "semitones": pitch},
                                             meter(pitch_end, conversion, pitch_phase), stop)
                    if _frames(guide) != count:
                        raise ValueError("Pitch adjustment changed the vocal timing.")
                    self._preserve(guide, recovery / guide.name)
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
            if (recovery / converted.name).is_file():
                self._preserve(recovery / converted.name, converted)
            else:
                self._convert_with_checkpoints(guide, reference, converted, spec, meter(conversion, converted_end),
                                               stop, work, recovery, "swap-guide.wav")
                checkpoint(converted, "Converting the vocal", "Converted vocal saved.")
            vocal_source = converted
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
