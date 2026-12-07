"""Private Akustia workspace, owned jobs, and sample-aligned audio export."""

from __future__ import annotations

import asyncio
from array import array
from contextlib import closing, suppress
from datetime import datetime, timezone
from functools import lru_cache
import json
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

from .adapters import (
    Engines, FRCRN_ENGINE, RESTORATION_ENGINES, SEED_REFERENCE_MAX_SECONDS, SEPARATION_ENGINE, VOCAL_LANGUAGES,
)


RATE = 48000
MAX_DURATION = 600
MAX_UPLOAD = 200 * 1024 * 1024
MAX_ACCENT_SOURCE_DURATION = 30
MIN_GENERATION_DURATION = 10
MAX_GENERATION_DURATION = 180
ID = re.compile(r"[0-9a-f]{32}")
LABELS = {
    "quick-video.mp4": "Quick Video",
    "mix.wav": "Full mix",
    "vocals.wav": "Vocals",
    "backing.wav": "Instrumental backing",
    "guide.wav": "Generated singing guide",
    "original-vocals.wav": "Original vocals",
}
ENGINE_NAMES = {
    "ace-step": "ACE-Step music",
    SEPARATION_ENGINE: "BS-RoFormer vocal separation",
    FRCRN_ENGINE: "FRCRN vocal cleanup",
    **RESTORATION_ENGINES,
    "seed-vc": "Seed-VC voice conversion",
    "seed-vc-accent": "Seed-VC Polish accent conversion",
}
DEVICES = frozenset({"auto", "cpu", "cuda", "vulkan"})
AUDIO_FORMATS = "aac,aiff,ape,asf,au,flac,m4a,matroska,mov,mp3,mp4,ogg,wav,wavpack,webm"
VOCAL_EQ = "highpass=f=72:p=2,equalizer=f=245:t=q:w=0.9:g=-1.1"
VOCAL_COMPRESSOR = "acompressor=threshold={threshold:.5f}:ratio=1.45:attack=18:release=120:makeup=1:knee=2.5:detection=rms"
VOCAL_DEFINITION = f"{VOCAL_EQ},{VOCAL_COMPRESSOR.format(threshold=.20)}"
VOCAL_PEAK_CONTROL = "alimiter=limit=0.90:attack=5:release=65:level=false:latency=true"
VOCAL_PROCESSING_DEFAULTS = {
    "auto_gain": False, "auto_gain_lufs": -18.0,
    "gain_rider": False, "rider_target_dbfs": None, "rider_range_db": 4.0,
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
    for key, low, high in (("auto_gain_lufs", -36, -12), ("rider_target_dbfs", -45, -9), ("rider_range_db", 3, 6)):
        value = settings[key]
        if key == "rider_target_dbfs" and value is None:
            continue
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError("Choose a vocal processing target and range within the displayed limits.")
    return settings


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


def _write_small_room(path: Path) -> None:
    """Write a short, diffusely decaying stereo impulse response."""
    import numpy as np
    from scipy import signal

    time_seconds = np.arange(round(.19 * RATE)) / RATE
    attack = np.clip((time_seconds - .009) / .006, 0., 1.)
    release = np.clip((.19 - time_seconds) / .02, 0., 1.)
    envelope = attack * np.exp(-time_seconds / .041) * release
    rng = np.random.default_rng(6335)
    bandpass = signal.butter(2, (250, 5400), btype="bandpass", fs=RATE, output="sos")
    diffuse = signal.sosfilt(bandpass, rng.standard_normal((len(time_seconds), 2)), axis=0)
    diffuse *= envelope[:, None]
    # Use a low return, calibrated on the real vocal as well as a flat impulse.
    # The dry transient stays untouched because the response starts after it.
    diffuse *= .075 / np.linalg.norm(diffuse, axis=0)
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

    def __init__(self, home: Path, ffmpeg: str | None):
        self.home = Path(home).resolve()
        self.ffmpeg = ffmpeg
        self.uploads_path = self.home / "uploads"
        self.artifacts_path = self.home / "artifacts"
        self.work = self.home / "work"
        for directory in (self.uploads_path, self.artifacts_path, self.work):
            directory.mkdir(parents=True, exist_ok=True)
            if directory.resolve() != directory:
                raise RuntimeError("An Akustia workspace folder points outside the workspace.")
        self.engines = Engines(self.home, self.ffmpeg)
        self.database = self.home / "akustia.sqlite3"
        with closing(self._db()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, created_at TEXT, state TEXT)")
            db.execute("""CREATE TABLE IF NOT EXISTS uploads (
                id TEXT PRIMARY KEY, name TEXT, created_at TEXT, frames INTEGER NOT NULL
            )""")
            for identifier, raw in db.execute("SELECT id, state FROM jobs"):
                state = json.loads(raw)
                if state["status"] in {"queued", "running"}:
                    state.update(status="failed", phase="interrupted", progress=None, updated_at=_now(),
                                 message="Mymio closed before this job finished. Submit the job again.")
                    db.execute("UPDATE jobs SET state=? WHERE id=?", (json.dumps(state), identifier))
                if ID.fullmatch(identifier):
                    with suppress(OSError):
                        self._take_snapshot(identifier).unlink(missing_ok=True)
        self.queue = asyncio.Queue()
        self.runner: asyncio.Task | None = None
        self.stops: dict[str, Event] = {}
        self.closed = False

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
            result = db.execute("SELECT state FROM jobs WHERE id=?", (identifier,)).fetchone()
        if result is None:
            raise FileNotFoundError("This job does not exist.")
        return json.loads(result[0])

    def jobs(self) -> list[dict]:
        with closing(self._db()) as db:
            return [json.loads(row[0]) for row in db.execute("SELECT state FROM jobs ORDER BY created_at DESC LIMIT 100")]

    def catalog(self) -> dict:
        with closing(self._db()) as db:
            uploads = [{"id": identifier, "name": name, "duration": frames / RATE, "created_at": created}
                       for identifier, name, created, frames in db.execute(
                           "SELECT id, name, created_at, frames FROM uploads ORDER BY created_at DESC")]
        return {"engines": self.engines.catalog(), "uploads": uploads, "ffmpeg": bool(self.ffmpeg),
                "min_duration": MIN_GENERATION_DURATION, "max_duration": MAX_GENERATION_DURATION,
                "max_accent_source_duration": MAX_ACCENT_SOURCE_DURATION,
                "max_voice_reference_duration": SEED_REFERENCE_MAX_SECONDS,
                "modes": ["music", "vocals", "replace"], "quick_video": True}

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

    def _media(self, arguments: list, stop: Event, on_error: str, *, capture=False, timeout=180) -> str | None:
        _check(stop)
        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.")
        with TemporaryFile() as diagnostics:
            command = [self.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "info" if capture else "error",
                       "-y", *map(str, arguments)]
            flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                       stderr=diagnostics, **flags)
            started = time.monotonic()
            try:
                while process.poll() is None:
                    if stop.wait(.1):
                        raise Cancelled()
                    if time.monotonic() - started > timeout:
                        raise RuntimeError("Processing took too long. Try a shorter clip.")
                _check(stop)
                if process.returncode:
                    raise ValueError(on_error)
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

    def _enqueue(self, kind: str, run, *, engine: str | None = None, identifier: str | None = None,
                 vocal_restoration: str | None = None, vocal_processing: dict | None = None) -> dict:
        self._check_capacity()
        identifier = identifier or uuid4().hex
        state = {"id": identifier, "kind": kind, "status": "queued", "phase": "Queued",
                 "message": "Waiting for the audio worker.", "progress": None, "artifacts": [],
                 "created_at": _now()}
        if engine is not None:
            state["engine"] = engine
        if vocal_restoration is not None:
            state["vocal_restoration"] = vocal_restoration
        if vocal_processing is not None:
            state["vocal_processing"] = vocal_processing
        self._persist(state)
        stop = self.stops[identifier] = Event()
        self.queue.put_nowait((state, run, stop))
        if self.runner is None or self.runner.done():
            self.runner = asyncio.create_task(self._dispatch())
        return dict(state)

    async def setup(self, engine: str, device: str = "auto") -> dict:
        if engine not in ENGINE_NAMES:
            raise ValueError("Choose an available model.")
        if device not in DEVICES:
            raise ValueError("Choose a supported device for the model.")
        if any(item.get("engine") == engine and item["id"] in self.stops for item in self.jobs()):
            raise RuntimeError("This model already has a setup job.")

        def install(work, report, stop):
            self.engines.setup(engine, device, report, stop)
            return []

        return self._enqueue("setup", install, engine=engine)

    async def submit_video(self, images, mode, position, transition, upload_id, job_id, name):
        from . import quick_video

        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.")
        quick_video.validate(mode, position, transition, images)
        if upload_id and not (job_id or name):
            source = self._upload(upload_id)
        elif not upload_id and job_id and name and Path(name).suffix.lower() in (".mp3", ".wav"):
            source = self.asset(job_id, name)
        else:
            raise ValueError("Choose an MP3 or WAV track for your video.")

        def export(work, report, stop):
            report("Preparing video", 5, "Preparing the audio and images.")
            guide = work / "track.wav"
            frames = self._wav(source, guide, stop)
            report("Rendering video", None, "Rendering MP4. This can take a moment.")
            return quick_video.render(self._media, guide, frames / RATE, images,
                                      mode, position, transition, work, stop)

        return self._enqueue("video", export)

    async def submit(self, spec: dict, reference: Path | None = None, *, reference_language: str | None = None) -> dict:
        self._check_capacity()
        spec = dict(spec)
        kind = spec.get("kind")
        voice = spec.get("voice", "designed")
        if kind not in {"music", "vocals", "replace"}:
            raise ValueError("Choose Music, Vocals, or Replace vocals.")
        if voice not in {"designed", "profile"}:
            raise ValueError("Choose a designed voice or one from My Voices.")
        restoration = spec.get("vocal_restoration", "apollo")
        if not isinstance(restoration, str) or restoration not in RESTORATION_ENGINES:
            raise ValueError("Choose Apollo or StoRM for vocal restoration.")
        spec["vocal_restoration"] = restoration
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
        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.")
        if any((reference, spec.get("source_id"), spec.get("replacement_id"), voice == "profile")) and spec.get("rights_confirmed") is not True:
            raise ValueError("Confirm that you have permission to use the selected recording or voice.")
        source = self._upload(spec["source_id"]) if spec.get("source_id") else None
        replacement = self._upload(spec["replacement_id"]) if spec.get("replacement_id") else None
        if voice == "profile" and (reference is None or not reference.is_file()):
            raise ValueError("Choose an available recording from My Voices.")
        if kind == "replace":
            if source is None or (replacement is not None) == (voice == "profile"):
                raise ValueError("Choose a song and either a replacement vocal or a voice from My Voices.")
            if source == replacement:
                raise ValueError("Choose a separate isolated vocal recording.")
            if accent_conversion and _frames(source) > MAX_ACCENT_SOURCE_DURATION * RATE:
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
        spec["vocal_gain_db"] = _gain(spec, "vocal_gain_db")
        spec["backing_gain_db"] = _gain(spec, "backing_gain_db")
        required = []
        if source is None:
            required.append("ace-step")
        if kind == "replace" or (kind == "vocals" and source is None):
            required.append(SEPARATION_ENGINE)
        if voice == "profile":
            required.extend((FRCRN_ENGINE, restoration, "seed-vc-accent" if accent_conversion else "seed-vc"))
        ready = {engine["id"] for engine in self.engines.catalog() if engine["ready"]}
        missing = [ENGINE_NAMES[engine] for engine in required if engine not in ready]
        if missing:
            raise ValueError("Set up " + ", ".join(missing) + " before starting this job.")
        identifier = uuid4().hex
        snapshot = self._take_snapshot(identifier) if reference is not None else None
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
            return self._enqueue(kind, lambda work, report, stop:
                                 self._render(spec, work, snapshot, source, replacement, report, stop),
                                 identifier=identifier, vocal_restoration=restoration if voice == "profile" else None,
                                 vocal_processing=processing if voice == "profile" else None)
        except BaseException:
            if snapshot is not None:
                with suppress(OSError):
                    snapshot.unlink(missing_ok=True)
            raise

    async def cancel(self, job_id: str) -> dict:
        state = self._job(job_id)
        stop = self.stops.get(job_id)
        if stop is not None and state["status"] in {"queued", "running"}:
            stop.set()
        # Workers write the final status after the process has actually stopped.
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
                await asyncio.to_thread(self._execute, state, run, stop)
            finally:
                with suppress(OSError):
                    self._take_snapshot(identifier).unlink(missing_ok=True)
                self.stops.pop(identifier, None)
                self.queue.task_done()

    def _execute(self, state, run, stop):
        last = 0.0

        def report(stage: str, progress: int | None, detail: str, *, vocal_levels: dict | None = None) -> None:
            nonlocal last
            _check(stop)
            now = time.monotonic()
            if vocal_levels is not None:
                state["vocal_levels"] = vocal_levels
            if vocal_levels is not None or stage != state["phase"] or now - last >= .25:
                state.update(phase=stage, progress=progress, message=detail)
                self._persist(state)
                last = now

        output = self.artifacts_path / state["id"]
        moved = False
        try:
            _check(stop)
            state.update(status="running", phase="Starting", message="Preparing the audio workspace.")
            self._persist(state)
            with TemporaryDirectory(dir=self.work, prefix=state["id"] + "-") as directory:
                work = Path(directory)
                (work / "out").mkdir()
                names = run(work, report, stop)
                _check(stop)
                if names:
                    (work / "out").replace(output)
                    moved = True
                message = {"setup": "The model is ready.", "video": "Your video is ready."}.get(
                    state["kind"], "Your audio is ready.")
                state.update(status="completed", phase="Complete", progress=100, message=message,
                             artifacts=[{"name": name, "label": LABELS[name],
                                         "url": f'/api/akustia/jobs/{state["id"]}/assets/{name}'} for name in names])
                self._persist(state)
        except (Cancelled, InterruptedError):
            state.update(status="cancelled", phase="Cancelled", progress=None, message="The job was cancelled.")
            self._persist(state)
        except Exception as error:
            if moved:
                for name in names:
                    (output / name).unlink(missing_ok=True)
                output.rmdir()
            message = str(error) if isinstance(error, (RuntimeError, ValueError, FileNotFoundError)) else ""
            state.update(status="failed", phase="Failed", progress=None, artifacts=[],
                         message=message.strip()[:300] or "Akustia could not finish this job.")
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

    def prepare_conversion_vocal(self, source: Path, target: Path, stop: Event, *, reduce_room_tail: bool = True) -> dict:
        """Prepare a dry guide without trimming, resampling or moving any samples."""
        import numpy as np
        from scipy import signal

        _check(stop)
        frames = _frames(source)
        echo = _stable_echo(source, stop)
        fft = (signal.ShortTimeFFT(signal.windows.hann(1024, sym=False).astype("float32"), 384, RATE)
               if reduce_room_tail else None)
        # Apply the requested band limits before any model-based processing.
        low_cut = signal.butter(2, 95, btype="highpass", fs=RATE, output="sos")
        high_cut = signal.butter(2, 17000, btype="lowpass", fs=RATE, output="sos")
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
                audio = signal.sosfiltfilt(high_cut, audio, axis=0)
                audio = signal.sosfiltfilt(low_cut, audio, axis=0).astype("float32")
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
                                 settings: dict, stop: Event, report) -> dict:
        """Apply the selected stages in order and record the actual guide levels."""
        from .vocal_gain import apply_auto_gain, apply_gain_rider

        _check(stop)
        levels = {}
        with TemporaryDirectory(prefix="vocal-gain-", dir=target.parent) as scratch:
            guide = source
            if settings["auto_gain"]:
                report("Matching guide loudness", 0, "Measuring sustained loudness and applying a fixed gain.")
                adjusted = Path(scratch) / "auto-gain.wav"
                levels["auto_gain"] = apply_auto_gain(self, guide, adjusted, frames, settings["auto_gain_lufs"], stop)
                guide = adjusted
            if settings["gain_rider"]:
                report("Riding guide gain", 33, "Shaping phrase levels with smooth, bounded gain changes.")
                adjusted = Path(scratch) / "gain-rider.wav"
                levels["gain_rider"] = apply_gain_rider(self, guide, adjusted, frames, settings["rider_target_dbfs"],
                                                        settings["rider_range_db"], stop)
                guide = adjusted
            if settings["dynamics"]:
                report("Preparing guide dynamics", 66, "Catching peaks, levelling phrases and softening sibilance.")
                levels.update(self.prepare_swap_dynamics(guide, target, frames, reference, stop))
            else:
                if guide == source:
                    shutil.copyfile(guide, target)
                else:
                    self._wav(guide, target, stop, frames)
                levels["finished"] = self._vocal_levels(target, stop)
        _check(stop)
        return levels

    def finish_converted_vocal(self, source: Path, target: Path, frames: int, stop: Event,
                                reference_level: dict | None = None) -> dict:
        _check(stop)
        length = f"apad=whole_len={frames},atrim=end_sample={frames}"
        fade = min(RATE // 100, frames)
        normalization = _room_gain_option(self.ffmpeg)
        threshold = 10 ** (max(-30, min(-9, reference_level["lufs"] + 2)) / 20) if reference_level else .20
        definition = f"{VOCAL_EQ},{VOCAL_COMPRESSOR.format(threshold=threshold)}"
        peak_filter = "" if reference_level else VOCAL_PEAK_CONTROL + ","
        graph = (f"[0:a:0]aresample={RATE},aformat=channel_layouts=stereo,{definition},{length},asplit=2[dry][send];"
                 f"[send][1:a:0]afir=irfmt=input:{normalization}:minp=256:maxp=2048,"
                 f"afade=t=out:start_sample={frames - fade}:nb_samples={fade}[room];"
                 f"[dry][room]amix=inputs=2:duration=first:normalize=0,{peak_filter}{length}[finished]")
        with TemporaryDirectory(prefix="vocal-room-", dir=self.work) as scratch:
            ir = Path(scratch) / "small-room.wav"
            _write_small_room(ir)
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

    def _render(self, spec, work, reference, source, replacement, report, stop):
        out = work / "out"
        kind = spec["kind"]
        generated_vocals = kind == "vocals" and source is None
        assets = []
        levels = {}

        def meter(start, end, phase=None):
            def progress(stage, percent, detail):
                result = None if percent is None else round(start + (end - start) * max(0, min(100, percent)) / 100)
                report(phase or stage, result, detail)
            return progress

        if kind != "replace" and source is None:
            generated = work / "generated.wav"
            frames = round(spec["duration"] * RATE)
            report("Generating music", 2, "Creating a performance with the local model.")
            self.engines.music(spec, generated, meter(2, 88 if kind == "music" else 55), stop)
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
        if separate:
            report("Separating vocals", 5 if kind == "replace" else 57, "Isolating the vocals and instrumental.")
            vocal_source, backing_source = self.engines.separate(
                source, work / "stems", meter(6 if kind == "replace" else 58, 48 if kind == "replace" else 74), stop)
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
                vocal_source = out / ("original-vocals.wav" if reference is not None else "vocals.wav")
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
            cleaning, restored, dynamics, conversion, converted_end = (
                (50, 53, 62, 65, 89) if kind == "replace" else (76, 78, 83, 85, 94) if separate
                else (6, 14, 35, 40, 94)
            )
            if not separate:
                reference_level = self._vocal_levels(vocal_source, stop)
                if reference_level:
                    levels["guide_input"] = reference_level
                    report("Measuring guide vocal", 4, "Measured the uploaded vocal before processing.",
                           vocal_levels=levels.copy())
            report("Cleaning guide vocal", cleaning, "Cutting rumble and checking for repeat echoes.")
            dry_vocals = work / "dry-guide.wav"
            cleanup = self.prepare_conversion_vocal(vocal_source, dry_vocals, stop, reduce_room_tail=False)
            levels["echo_delay_ms"] = cleanup["echo_delay_ms"]
            cleaned = work / "frcrn-guide.wav"
            self.engines.clean_vocal(dry_vocals, cleaned, meter(cleaning + 1, restored, "Cleaning guide vocal"), stop)
            restoration = spec["vocal_restoration"]
            restored_guide = work / "restored-guide.wav"
            report("Restoring guide", restored, f"Running {RESTORATION_ENGINES[restoration]} on the cleaned vocal.")
            self.engines.restore_vocal(restoration, cleaned, restored_guide,
                                       meter(restored, dynamics, "Restoring guide"), stop)
            if _frames(restored_guide) != count:
                raise ValueError("The restored vocal did not match the song timing.")
            prepared = work / "swap-guide.wav"
            guide_levels = self.prepare_vocal_processing(restored_guide, prepared, count, reference_level,
                                                         spec["vocal_processing"], stop, meter(dynamics, conversion))
            if _frames(prepared) != count:
                raise ValueError("The prepared vocal did not match the song timing.")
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
            self.engines.convert(prepared, reference, converted, spec, meter(conversion, converted_end), stop)
            vocal_source = converted
        if replacement is not None or reference is not None:
            report("Finishing the vocal", 95, "Adding gentle EQ, compression, a touch of room reverb and peak control.")
            levels.update(self.finish_converted_vocal(vocal_source, out / "vocals.wav", count, stop, reference_level))
            if reference_level:
                report("Finishing the vocal", 97, "Applied the original vocal level and peak ceiling.",
                       vocal_levels=levels.copy())
        else:
            report("Exporting stems", 92, "Aligning the vocal to the source audio.")
            if vocal_source != out / "vocals.wav":
                self._wav(vocal_source, out / "vocals.wav", stop, count)
        if not separate:
            return ["vocals.wav"]
        report("Mixing", 98, "Combining the backing and vocal without changing the song length.")
        self._mix(out / "vocals.wav", out / "backing.wav", count, out / "mix.wav", spec, stop)
        return ["mix.wav", "vocals.wav", "backing.wav", *assets]
