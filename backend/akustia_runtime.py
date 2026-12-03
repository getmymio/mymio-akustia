"""Private Akustia workspace, owned jobs, and sample-aligned audio export."""

from __future__ import annotations

import asyncio
from array import array
from contextlib import closing, suppress
from datetime import datetime, timezone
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

from .adapters import Engines, VOCAL_LANGUAGES


RATE = 48000
MAX_DURATION = 600
MAX_UPLOAD = 200 * 1024 * 1024
MIN_GENERATION_DURATION = 10
MAX_GENERATION_DURATION = 180
ID = re.compile(r"[0-9a-f]{32}")
LABELS = {
    "mix.wav": "Full mix",
    "vocals.wav": "Vocals",
    "backing.wav": "Instrumental backing",
    "guide.wav": "Generated singing guide",
    "original-vocals.wav": "Original vocals",
}
ENGINE_NAMES = {"ace-step": "ACE-Step music", "demucs": "Demucs stem separation", "seed-vc": "Seed-VC voice conversion"}
DEVICES = frozenset({"auto", "cpu", "cuda", "vulkan"})
AUDIO_FORMATS = "aac,aiff,ape,asf,au,flac,m4a,matroska,mov,mp3,mp4,ogg,wav,wavpack,webm"


class Cancelled(Exception):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _check(stop: Event) -> None:
    if stop.is_set():
        raise Cancelled()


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
                "modes": ["music", "vocals", "replace"]}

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

    def _media(self, arguments: list, stop: Event, on_error: str) -> None:
        _check(stop)
        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.")
        with TemporaryFile() as diagnostics:
            command = [self.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", *map(str, arguments)]
            flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                       stderr=diagnostics, **flags)
            started = time.monotonic()
            try:
                while process.poll() is None:
                    if stop.wait(.1):
                        raise Cancelled()
                    if time.monotonic() - started > 180:
                        raise RuntimeError("Audio processing took too long. Try a shorter clip.")
                _check(stop)
                if process.returncode:
                    raise ValueError(on_error)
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

    def _enqueue(self, kind: str, run, *, engine: str | None = None, identifier: str | None = None) -> dict:
        self._check_capacity()
        identifier = identifier or uuid4().hex
        state = {"id": identifier, "kind": kind, "status": "queued", "phase": "Queued",
                 "message": "Waiting for the audio worker.", "progress": None, "artifacts": [],
                 "created_at": _now()}
        if engine is not None:
            state["engine"] = engine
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

    async def submit(self, spec: dict, reference: Path | None = None) -> dict:
        self._check_capacity()
        spec = dict(spec)
        kind = spec.get("kind")
        voice = spec.get("voice", "designed")
        if kind not in {"music", "vocals", "replace"}:
            raise ValueError("Choose Music, Vocals, or Replace vocals.")
        if voice not in {"designed", "profile"}:
            raise ValueError("Choose a designed voice or one from My Voices.")
        if spec.get("device", "auto") not in DEVICES:
            raise ValueError("Choose a supported processing device.")
        language = spec.get("language", "auto")
        if not isinstance(language, str) or (language != "auto" and language not in VOCAL_LANGUAGES):
            raise ValueError("Choose Auto or a supported singing language.")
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
            required.append("demucs")
        if voice == "profile":
            required.append("seed-vc")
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
                                 identifier=identifier)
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

        def report(stage: str, progress: int | None, detail: str) -> None:
            nonlocal last
            _check(stop)
            now = time.monotonic()
            if stage != state["phase"] or now - last >= .25:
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
                state.update(status="completed", phase="Complete", progress=100,
                             message="The model is ready." if state["kind"] == "setup" else "Your audio is ready.",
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

    def _render(self, spec, work, reference, source, replacement, report, stop):
        out = work / "out"
        kind = spec["kind"]
        generated_vocals = kind == "vocals" and source is None
        assets = []

        def meter(start, end):
            def progress(stage, percent, detail):
                result = None if percent is None else round(start + (end - start) * max(0, min(100, percent)) / 100)
                report(stage, result, detail)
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
                    self._wav(vocal_source, out / "original-vocals.wav", stop, count)
                    assets.append("original-vocals.wav")
        else:
            vocal_source = source
        if replacement is not None:
            vocal_source = replacement
        elif reference is not None:
            report("Converting the vocal", 51 if kind == "replace" else 75,
                   "Keeping the guide's performance and applying the selected voice.")
            converted = work / "converted.wav"
            self.engines.convert(vocal_source, reference, converted, spec,
                                 meter(52 if kind == "replace" else 75, 89), stop)
            vocal_source = converted
        report("Exporting stems", 92, "Aligning the vocal to the source audio.")
        if vocal_source != out / "vocals.wav":
            self._wav(vocal_source, out / "vocals.wav", stop, count)
        if not separate:
            return ["vocals.wav"]
        report("Mixing", 97, "Combining the backing and vocal without changing the song length.")
        self._mix(out / "vocals.wav", out / "backing.wav", count, out / "mix.wav", spec, stop)
        return ["mix.wav", "vocals.wav", "backing.wav", *assets]
