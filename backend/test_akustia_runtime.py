from __future__ import annotations

import asyncio
from array import array
import math
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch
import wave

from backend import akustia_runtime as sound


FFMPEG = shutil.which("ffmpeg") or os.environ.get("AKUSTIA_TEST_FFMPEG")


def note(path, seconds, frequency=330, *, amplitude=22000, starts_at=0):
    first = round(starts_at * sound.RATE)
    samples = array("h", (int(amplitude * math.sin(math.tau * i * frequency / sound.RATE)) if i >= first else 0
                          for i in range(round(sound.RATE * seconds))))
    with wave.open(str(path), "wb") as audio:
        audio.setparams((2, 2, sound.RATE, 0, "NONE", "not compressed"))
        channels = array("h", [0]) * (len(samples) * 2)
        channels[::2] = samples
        channels[1::2] = samples
        audio.writeframes(channels.tobytes())
    return path


class TestEngines:
    def __init__(self, home, ffmpeg):
        self.home = home
        self.ffmpeg = ffmpeg
        self.calls = []
        self.available = set(sound.ENGINE_NAMES)
        self.setup_started = Event()
        self.end_setup = Event()

    def catalog(self):
        return [{"id": name, "ready": name in self.available} for name in sound.ENGINE_NAMES]

    def setup(self, engine, device, report, stop):
        self.calls.append(("setup", engine, device))
        self.setup_started.set()
        report("Getting model", None, "Waiting on model files.")
        while not self.end_setup.wait(.02):
            if stop.is_set():
                raise InterruptedError()

    def music(self, spec, target, report, stop):
        self.calls.append(("music", spec["instrumental"], spec.get("language")))
        note(target, 1.25)

    def separate(self, source, directory, report, stop):
        self.calls.append(("separate", source))
        directory.mkdir()
        duration = sound._frames(source) / sound.RATE
        return note(directory / "song-vocal.wav", duration), note(directory / "song-backing.wav", duration)

    def convert(self, source, reference, target, spec, report, stop):
        self.calls.append(("convert", reference.parent == self.home / "work", reference.read_bytes()))
        note(target, .25, 430)


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(sound, "Engines", TestEngines))
        self.runtime = sound.Runtime(self.temp / "data", FFMPEG)

    async def asyncTearDown(self):
        await self.runtime.close()

    async def job_finished(self, job_id, expected):
        async def wait():
            while True:
                state = next(item for item in self.runtime.jobs() if item["id"] == job_id)
                if state["status"] in {"completed", "failed", "cancelled"}:
                    return state
                await asyncio.sleep(.025)

        state = await asyncio.wait_for(wait(), 12)
        self.assertEqual(state["status"], expected, state)
        return state

    async def test_cancellation_and_job_history(self):
        job = await self.runtime.setup("ace-step")
        self.assertTrue(await asyncio.to_thread(self.runtime.engines.setup_started.wait, 5))
        self.assertEqual(self.runtime.jobs()[0]["status"], "running")
        self.assertIsNone(self.runtime.jobs()[0]["progress"])
        queued = await self.runtime.setup("seed-vc", "cpu")
        self.assertEqual(queued["status"], "queued")
        self.assertEqual(self.runtime.engines.calls, [("setup", "ace-step", "auto")])
        with self.assertRaises(FileNotFoundError):
            self.runtime.asset(queued["id"], "mix.wav")
        with self.assertRaises(RuntimeError):
            await self.runtime.setup("seed-vc", "cpu")
        await self.runtime.cancel(queued["id"])
        self.runtime.engines.end_setup.set()
        await self.job_finished(job["id"], "completed")
        await self.job_finished(queued["id"], "cancelled")
        self.assertEqual(self.runtime.engines.calls, [("setup", "ace-step", "auto")])
        restored = sound.Runtime(self.runtime.home, FFMPEG)
        self.assertEqual([item["status"] for item in restored.jobs()], ["cancelled", "completed"])
        await restored.close()

    async def test_interrupted_history_has_recovery_instruction(self):
        original = {"id": "0" * 32, "created_at": sound._now(), "status": "running", "kind": "music"}
        self.runtime._persist(original)
        snapshot = self.runtime._take_snapshot(original["id"])
        snapshot.write_bytes(b"staged audio")
        restored = sound.Runtime(self.runtime.home, FFMPEG)
        state = restored.jobs()[0]
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["phase"], "interrupted")
        self.assertIn("Submit the job again", state["message"])
        self.assertFalse(snapshot.exists())
        await restored.close()

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_runtime_can_discover_ffmpeg_after_startup(self):
        self.runtime.set_ffmpeg(None)
        self.assertFalse(self.runtime.catalog()["ffmpeg"])
        self.runtime.set_ffmpeg(FFMPEG)
        self.assertEqual(self.runtime.engines.ffmpeg, FFMPEG)
        self.assertTrue(self.runtime.catalog()["ffmpeg"])
        job = await self.runtime.submit({"kind": "music", "prompt": "Ambient", "instrumental": True})
        await self.job_finished(job["id"], "completed")

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_profile_jobs_use_the_take_selected_before_waiting_and_clean_the_snapshot(self):
        guide = note(self.temp / "guide.wav", .5)
        ref = note(self.temp / "ref.wav", .5, 220)
        original = ref.read_bytes()
        upload = await asyncio.to_thread(self.runtime.import_upload, guide, "guide.wav")
        setup = await self.runtime.setup("ace-step")
        self.assertTrue(await asyncio.to_thread(self.runtime.engines.setup_started.wait, 5))
        request = {"kind": "vocals", "voice": "profile", "source_id": upload["id"], "rights_confirmed": True}
        keep = await self.runtime.submit(request, ref)
        discard = await self.runtime.submit(request, ref)
        note(ref, .5, 440)
        await self.runtime.cancel(discard["id"])
        self.runtime.engines.end_setup.set()
        await self.job_finished(setup["id"], "completed")
        await self.job_finished(keep["id"], "completed")
        await self.job_finished(discard["id"], "cancelled")
        await self.runtime.queue.join()
        self.assertEqual(self.runtime.engines.calls[-1], ("convert", True, original))
        self.assertEqual(list(self.runtime.work.iterdir()), [])

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_unavailable_models_leave_job_queue_clean(self):
        self.runtime.engines.available = {"ace-step"}
        with self.assertRaisesRegex(ValueError, "Set up Demucs"):
            await self.runtime.submit({"kind": "vocals", "lyrics": "Short example"})
        self.assertEqual(self.runtime.jobs(), [])

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_uploaded_vocal_preserves_song_length_and_limits_peaks(self):
        source = note(self.temp / "song.wav", 1.25)
        dry = note(self.temp / "dry.wav", .25)
        song = await asyncio.to_thread(self.runtime.import_upload, source, r"folder\My song.wav")
        vocal = await asyncio.to_thread(self.runtime.import_upload, dry, "Dry vocal.wav")
        self.assertEqual(song["name"], "My song.wav")
        self.assertEqual(song["duration"], 1.25)
        self.assertEqual([item["id"] for item in self.runtime.catalog()["uploads"]], [vocal["id"], song["id"]])
        with self.assertRaises(ValueError):
            await self.runtime.submit({"kind": "replace", "source_id": song["id"], "replacement_id": vocal["id"]})
        job = await self.runtime.submit({"kind": "replace", "source_id": song["id"], "replacement_id": vocal["id"],
                                         "rights_confirmed": True, "vocal_gain_db": 6, "backing_gain_db": 6})
        state = await self.job_finished(job["id"], "completed")
        self.assertEqual(state["progress"], 100)
        names = {"mix.wav", "vocals.wav", "backing.wav", "original-vocals.wav"}
        self.assertEqual(set(item["name"] for item in state["artifacts"]), names)
        for filename in names:
            self.assertEqual(sound._frames(self.runtime.asset(job["id"], filename)), 60000)
        with wave.open(str(self.runtime.asset(job["id"], "mix.wav")), "rb") as result:
            signal = array("h", result.readframes(result.getnframes()))
            self.assertLessEqual(max(map(abs, signal)), round(.94 * 32768))
        with wave.open(str(self.runtime.asset(job["id"], "vocals.wav")), "rb") as result:
            result.setpos(sound.RATE // 2)
            self.assertEqual(set(result.readframes(100)), {0})
        with self.assertRaises(FileNotFoundError):
            self.runtime.asset(job["id"], "../mix.wav")
        self.assertEqual([call[0] for call in self.runtime.engines.calls], ["separate"])

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_generated_music_and_both_vocal_paths(self):
        self.assertEqual(self.runtime.catalog()["min_duration"], 10)
        with self.assertRaisesRegex(ValueError, "supported singing language"):
            await self.runtime.submit({"kind": "music", "prompt": "Acoustic", "language": "Polish"})
        with self.assertRaisesRegex(ValueError, "between 10 and 180"):
            await self.runtime.submit({"kind": "music", "prompt": "Acoustic", "duration": 6})
        original = await self.runtime.submit({"kind": "music", "lyrics": "Sing clearly.", "duration": 10})
        self.assertEqual([item["name"] for item in (
            await self.job_finished(original["id"], "completed"))["artifacts"]], ["mix.wav"])
        self.assertEqual(sound._frames(self.runtime.asset(original["id"], "mix.wav")), 10 * sound.RATE)
        generated = await self.runtime.submit({"kind": "vocals", "lyrics": "Pójdę za tobą", "duration": 11, "language": "pl"})
        assets = (await self.job_finished(generated["id"], "completed"))["artifacts"]
        self.assertIn(("music", False, "pl"), self.runtime.engines.calls)
        self.assertEqual({item["name"] for item in assets}, {"mix.wav", "vocals.wav", "backing.wav", "guide.wav"})
        for item in assets:
            self.assertEqual(sound._frames(self.runtime.asset(generated["id"], item["name"])), 11 * sound.RATE)
        guide = note(self.temp / "guide.wav", .5)
        ref = note(self.temp / "ref.wav", .5, 220)
        upload = await asyncio.to_thread(self.runtime.import_upload, guide, "guide.wav")
        converted = await self.runtime.submit({"kind": "vocals", "voice": "profile", "source_id": upload["id"],
                                               "rights_confirmed": True}, ref)
        self.assertEqual([item["name"] for item in (
            await self.job_finished(converted["id"], "completed"))["artifacts"]], ["vocals.wav"])
        self.assertEqual(sound._frames(self.runtime.asset(converted["id"], "vocals.wav")), 24000)
        self.assertEqual(self.runtime.engines.calls[-1], ("convert", True, ref.read_bytes()))
        generated_with_voice = await self.runtime.submit(
            {"kind": "vocals", "voice": "profile", "lyrics": "Sing clearly.", "rights_confirmed": True}, ref)
        artifacts = (await self.job_finished(generated_with_voice["id"], "completed"))["artifacts"]
        self.assertEqual({item["name"] for item in artifacts}, set(sound.LABELS))

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_generated_vocals_use_a_shared_window_around_late_singing(self):
        def music(_spec, target, _report, _stop):
            note(target, 20, starts_at=12)

        def separate(source, directory, _report, _stop):
            # The desired window ends at 20s. Cutting to 10s before separation
            # would remove the synthetic singing entrance completely.
            self.assertEqual(sound._frames(source), 20 * sound.RATE)
            directory.mkdir()
            return (note(directory / "vocal.wav", 20, starts_at=12, amplitude=12000),
                    note(directory / "backing.wav", 20, starts_at=12, amplitude=6000))

        with patch.object(self.runtime.engines, "music", side_effect=music), \
             patch.object(self.runtime.engines, "separate", side_effect=separate):
            job = await self.runtime.submit({"kind": "vocals", "lyrics": "Late entrance", "duration": 10})
            row = await self.job_finished(job["id"], "completed")
        for item in row["artifacts"]:
            with wave.open(str(self.runtime.asset(job["id"], item["name"])), "rb") as audio:
                self.assertEqual(audio.getnframes(), 10 * sound.RATE)
                audio.setpos(2 * sound.RATE - 500)
                self.assertFalse(any(audio.readframes(500)))
                self.assertTrue(any(audio.readframes(500)))

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_generated_singing_with_only_separation_residue_fails_before_conversion(self):
        def separate(source, directory, _report, _stop):
            seconds = sound._frames(source) / sound.RATE
            directory.mkdir()
            return (note(directory / "residue.wav", seconds, amplitude=amplitude),
                    note(directory / "backing.wav", seconds))

        ref = note(self.temp / "ref.wav", .5)
        with patch.object(self.runtime.engines, "separate", side_effect=separate):
            for amplitude in (6, 250):
                with self.subTest(amplitude=amplitude):
                    job = await self.runtime.submit({"kind": "vocals", "voice": "profile", "lyrics": "Sing clearly.",
                                                     "rights_confirmed": True, "duration": 10}, ref)
                    row = await self.job_finished(job["id"], "failed")
                    self.assertIn("No clear singing", row["message"])
                    self.assertEqual(row["artifacts"], [])
        self.assertNotIn("convert", [call[0] for call in self.runtime.engines.calls])
        await self.runtime.queue.join()
        self.assertEqual(list(self.runtime.work.iterdir()), [])

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_playlist_cannot_be_imported_as_audio(self):
        voice = note(self.temp / "private.wav", .5)
        link = self.temp / "playlist.txt"
        link.write_text(f"ffconcat version 1.0\nfile '{voice.name}'\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "could not be decoded"):
            await asyncio.to_thread(self.runtime.import_upload, link, "masquerade.wav")
        self.assertEqual(self.runtime.catalog()["uploads"], [])

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_can_import_m4a_without_trusting_extension(self):
        voice = note(self.temp / "voice.wav", .5)
        encoded = self.temp / "audio-mime-agnostic"
        subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(voice),
                        "-c:a", "aac", "-f", "ipod", str(encoded)], check=True)
        upload = await asyncio.to_thread(self.runtime.import_upload, encoded, "phone-recording.m4a")
        self.assertEqual(upload["name"], "phone-recording.m4a")
        self.assertAlmostEqual(upload["duration"], .5, delta=.05)


if __name__ == "__main__":
    unittest.main()
