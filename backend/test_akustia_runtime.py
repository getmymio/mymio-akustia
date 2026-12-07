from __future__ import annotations

import asyncio
from array import array
from io import BytesIO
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

    def clean_vocal(self, source, target, report, stop):
        self.calls.append(("clean", source.name))
        shutil.copyfile(source, target)

    def restore_vocal(self, engine, source, target, report, stop):
        self.calls.append(("restore", engine, source.name))
        shutil.copyfile(source, target)

    def convert(self, source, reference, target, spec, report, stop):
        self.converted_guide = source.name, source.read_bytes()
        self.conversion_spec = dict(spec)
        self.calls.append(("convert", reference.parent == self.home / "work", reference.read_bytes()))
        note(target, .25, 430)


class VocalProcessingTests(unittest.TestCase):
    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    def test_all_optional_stages_can_be_bypassed_or_run_in_order(self):
        from backend import vocal_gain

        with TemporaryDirectory() as temporary:
            work = Path(temporary)
            app = sound.Runtime(work / "data", FFMPEG)
            stem = note(work / "restored.wav", .5)
            frames = sound._frames(stem)
            bypassed = work / "bypassed.wav"
            settings = sound._vocal_processing_settings({"dynamics": False})
            progress = []
            levels = app.prepare_vocal_processing(stem, bypassed, frames, None, settings, Event(),
                                                 lambda stage, *_: progress.append(stage))
            self.assertEqual(bypassed.read_bytes(), stem.read_bytes())
            self.assertEqual(progress, [])
            self.assertEqual(set(levels), {"finished"})

            def stage(app, path, target, *_):
                shutil.copyfile(path, target)
                return {"input": path.name}

            settings = sound._vocal_processing_settings({"auto_gain": True, "gain_rider": True})
            with (patch.object(vocal_gain, "apply_auto_gain", new=stage),
                  patch.object(vocal_gain, "apply_gain_rider", new=stage)):
                finished = work / "all-stages.wav"
                levels = app.prepare_vocal_processing(stem, finished, frames, None, settings, Event(),
                                                     lambda phase, *_: progress.append(phase))
            self.assertEqual(progress, ["Matching guide loudness", "Riding guide gain", "Preparing guide dynamics"])
            self.assertEqual(levels["auto_gain"]["input"], stem.name)
            self.assertEqual(levels["gain_rider"]["input"], "auto-gain.wav")
            self.assertIn("limiter_dbtp", levels)
            self.assertEqual(sound._frames(finished), frames)

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    def test_swap_dynamics_obeys_original_peak_when_loudness_target_is_unreachable(self):
        import numpy as np
        import soundfile as sf

        with TemporaryDirectory() as temporary:
            work = Path(temporary)
            app = sound.Runtime(work / "data", FFMPEG)
            rate = sound.RATE
            samples = np.arange(3 * rate)
            transient = rate * 2
            phrase = .24 * np.sin(math.tau * 330 * samples / rate)
            phrase[:rate // 4] = 0
            phrase[transient:transient + 10] += .65
            stem = work / "stem.wav"
            finished = work / "finished.wav"
            sf.write(stem, np.column_stack((phrase, .9 * phrase)), rate, subtype="PCM_16")
            reference = {"lufs": -9., "true_peak_dbtp": -5.}
            result = app.prepare_swap_dynamics(stem, finished, len(samples), reference, Event())
            after, _ = sf.read(finished)
            self.assertEqual(sound._frames(finished), len(samples))
            self.assertEqual(result["target_lufs"], reference["lufs"])
            self.assertLessEqual(result["finished"]["true_peak_dbtp"], -5.)
            self.assertLess(result["finished"]["lufs"], reference["lufs"])
            self.assertAlmostEqual(np.argmax(np.abs(after[:, 0])), transient, delta=20)

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    def test_swap_dynamics_calibrates_all_three_thresholds_from_reference_levels(self):
        import numpy as np
        import soundfile as sf

        with TemporaryDirectory() as temporary:
            work = Path(temporary)
            app = sound.Runtime(work / "data", FFMPEG)
            rate = sound.RATE
            frames = rate * 3
            time = np.arange(frames) / rate
            voice = .30 * np.sin(math.tau * 330 * time)
            for second in (2., 2.3, 2.6, 2.9):
                onset = round(second * rate)
                voice[onset:onset + rate // 100] *= 2.5
            stem = work / "stem.wav"
            sf.write(stem, np.column_stack((voice, .94 * voice)), rate, subtype="PCM_16")
            reference = app._vocal_levels(stem, Event())
            baseline = app.prepare_swap_dynamics(stem, work / "baseline.wav", frames, reference, Event())
            lower_peak = {**reference, "true_peak_dbtp": reference["true_peak_dbtp"] - 8}
            tighter = app.prepare_swap_dynamics(stem, work / "tighter.wav", frames, lower_peak, Event())
            lower_loudness = {**reference, "lufs": reference["lufs"] - 8}
            quieter = app.prepare_swap_dynamics(stem, work / "quieter.wav", frames, lower_loudness, Event())
            self.assertLess(tighter["peak_compressor_dbfs"], baseline["peak_compressor_dbfs"])
            self.assertLess(quieter["phrase_compressor_dbfs"], baseline["phrase_compressor_dbfs"])
            self.assertLessEqual(tighter["limiter_dbtp"], lower_peak["true_peak_dbtp"])

    def test_dry_sustained_note_is_not_detected_as_an_echo(self):
        with TemporaryDirectory() as temporary:
            sustained = note(Path(temporary) / "held-note.wav", 12, frequency=830)
            self.assertIsNone(sound._stable_echo(sustained, Event()))

    def test_cleanup_reduces_rumble_reverb_and_a_repeated_echo_without_moving_samples(self):
        import numpy as np
        from scipy import signal

        rate = sound.RATE
        frames = rate * 12
        delay = round(.211 * rate)
        early = round(.048 * rate)
        rng = np.random.default_rng(17)
        source = np.zeros(frames)
        for start in range(rate // 2, frames - rate // 2, rate // 2):
            length = int(rate * rng.uniform(.09, .16))
            source[start:start + length] = rng.normal(0, .22, length) * signal.windows.hann(length)
        source = signal.sosfilt(signal.butter(3, (440, 3600), btype="bandpass", fs=rate, output="sos"), source)
        wet = source.copy()
        wet[early:] += .29 * source[:-early]
        wet[delay:] += .38 * source[:-delay]
        wet += .032 * np.sin(math.tau * 24 * np.arange(frames) / rate)
        with TemporaryDirectory() as temporary:
            work = Path(temporary)
            original = work / "wet-guide.wav"
            cleaned = work / "dry-guide.wav"
            with wave.open(str(original), "wb") as wav:
                wav.setparams((2, 2, rate, 0, "NONE", "not compressed"))
                wav.writeframes(np.rint(np.repeat(wet, 2) * 32767).astype("<i2").tobytes())
            app = sound.Runtime(work / "data", FFMPEG)
            evidence = app.prepare_conversion_vocal(original, cleaned, Event())
            self.assertEqual(sound._frames(cleaned), frames)
            self.assertAlmostEqual(evidence["echo_delay_ms"], 211, delta=1)
            self.assertGreater(evidence["echo_subtraction_gain"], .16)
            with wave.open(str(cleaned)) as wav:
                take = np.frombuffer(wav.readframes(frames), dtype="<i2")[::2] / 32768.
        spectrum = abs(np.fft.rfft(take))
        self.assertLess(spectrum[24 * 12], .15 * abs(np.fft.rfft(wet)[24 * 12]))
        self.assertLess(abs(np.dot(take[delay:], source[:-delay])), .62 * abs(np.dot(wet[delay:], source[:-delay])))
        # Measure the reflection after a dry burst ends separately from the
        # overlapped part, where the direct note should keep most of its level.
        from scipy.ndimage import maximum_filter1d
        tail = maximum_filter1d(abs(source), size=rate // 50)[early:] < 1e-5
        self.assertLess(abs(np.dot(take[early:][tail], source[:-early][tail])),
                        .86 * abs(np.dot(wet[early:][tail], source[:-early][tail])))
        self.assertGreater(np.dot(take, source) / np.dot(source, source), .67)

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    def test_vocal_finish_controls_peaks_and_preserves_alignment(self):
        import numpy as np

        with TemporaryDirectory() as temporary:
            work = Path(temporary)
            rate = sound.RATE
            original = note(work / "original.wav", 1.25, amplitude=32000, starts_at=.25)
            finished = work / "finished.wav"
            app = sound.Runtime(work / "data", FFMPEG)
            app.finish_converted_vocal(original, finished, int(1.5 * rate), Event())
            with wave.open(str(finished)) as wav:
                processed = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")[::2].astype(np.int32)
            self.assertEqual(len(processed), int(1.5 * rate))
            self.assertLessEqual(abs(processed).max(), 29501)
            self.assertAlmostEqual(np.flatnonzero(np.abs(processed) > 4096)[0], rate // 4, delta=rate // 100)

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    def test_room_reverb_is_short_diffuse_and_keeps_the_dry_onset_aligned(self):
        import numpy as np

        with TemporaryDirectory() as temporary:
            work = Path(temporary)
            rate = sound.RATE
            frames, onset = rate, rate // 4
            original, dry, finished = (work / name for name in ("impulse.wav", "dry.wav", "finished.wav"))
            impulse = np.zeros((frames, 2), dtype="<i2")
            impulse[onset] = 12000
            with wave.open(str(original), "wb") as wav:
                wav.setparams((2, 2, rate, 0, "NONE", "not compressed"))
                wav.writeframes(impulse.tobytes())
            app = sound.Runtime(work / "data", FFMPEG)
            app._media(["-i", original, "-af", f"{sound.VOCAL_DEFINITION},{sound.VOCAL_PEAK_CONTROL}",
                        "-c:a", "pcm_s16le", dry], Event(), "The dry comparison could not be created.")
            app.finish_converted_vocal(original, finished, frames, Event())
            self.assertEqual(sound._frames(finished), frames)
            with wave.open(str(dry)) as wav:
                direct = np.frombuffer(wav.readframes(frames), dtype="<i2").reshape(-1, 2).astype(np.float32)
            with wave.open(str(finished)) as wav:
                mixed = np.frombuffer(wav.readframes(frames), dtype="<i2").reshape(-1, 2).astype(np.float32)
            room = mixed - direct
            self.assertLessEqual(np.max(np.abs(room[:onset + rate // 125])), 2.)
            self.assertLessEqual(np.max(np.abs(room[onset + rate // 5:])), 2.)
            energy_fraction = np.sum(room ** 2, axis=0) / np.sum(direct ** 2, axis=0)
            self.assertTrue(np.all((.0038 < energy_fraction) & (energy_fraction < .0074)), energy_fraction)
            self.assertLess(np.max(np.abs(room)) / np.max(np.abs(direct)), .010)
            self.assertLess(abs(np.corrcoef(room.T)[0, 1]), .25)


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
        self.assertEqual(self.runtime.engines.converted_guide[0], "swap-guide.wav")
        self.assertEqual(list(self.runtime.work.iterdir()), [])

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_unavailable_models_leave_job_queue_clean(self):
        self.runtime.engines.available = {"ace-step"}
        with self.assertRaisesRegex(ValueError, "Set up BS-RoFormer"):
            await self.runtime.submit({"kind": "vocals", "lyrics": "Short example"})
        self.assertEqual(self.runtime.jobs(), [])

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_polish_accent_requires_its_own_model_and_reuses_stem_processing(self):
        source = note(self.temp / "song.wav", .5)
        reference = note(self.temp / "my-voice.wav", .5, 220)
        upload = await asyncio.to_thread(self.runtime.import_upload, source, "song.wav")
        request = {"kind": "replace", "voice": "profile", "source_id": upload["id"],
                   "rights_confirmed": True, "language": "pl", "accent_conversion": True}
        self.runtime.engines.available = {sound.SEPARATION_ENGINE, sound.FRCRN_ENGINE, "apollo", "seed-vc"}
        with self.assertRaisesRegex(ValueError, "Set up Seed-VC Polish accent conversion"):
            await self.runtime.submit(request, reference, reference_language="pl")
        self.assertEqual(self.runtime.jobs(), [])

        self.runtime.engines.available = {sound.SEPARATION_ENGINE, sound.FRCRN_ENGINE, "storm", "seed-vc-accent"}
        with self.assertRaisesRegex(ValueError, r"Set up Apollo \(Fast\)"):
            await self.runtime.submit(request, reference, reference_language="pl")
        request["vocal_restoration"] = "storm"
        with self.assertRaisesRegex(ValueError, "Set up Seed-VC voice conversion"):
            await self.runtime.submit({**request, "accent_conversion": False}, reference)
        self.assertEqual(self.runtime.catalog()["max_accent_source_duration"], 30)
        job = await self.runtime.submit(request, reference, reference_language="pl_PL")
        state = await self.job_finished(job["id"], "completed")
        self.assertEqual(state["vocal_restoration"], "storm")
        self.assertIn(("restore", "storm", "frcrn-guide.wav"), self.runtime.engines.calls)
        self.assertEqual(self.runtime.engines.converted_guide[0], "swap-guide.wav")
        self.assertIs(self.runtime.engines.conversion_spec["accent_conversion"], True)
        self.assertEqual(self.runtime.engines.conversion_spec["language"], "pl")
        self.assertEqual({asset["name"] for asset in state["artifacts"]},
                         {"mix.wav", "vocals.wav", "backing.wav", "original-vocals.wav"})
        for asset in state["artifacts"]:
            self.assertEqual(sound._frames(self.runtime.asset(job["id"], asset["name"])), sound.RATE // 2)

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_polish_accent_rejects_unsupported_inputs_before_queueing(self):
        reference = note(self.temp / "my-voice.wav", .5)
        long_song = self.temp / "long-song.wav"
        with wave.open(str(long_song), "wb") as wav:
            wav.setparams((2, 2, sound.RATE, 0, "NONE", "not compressed"))
            wav.writeframes(bytes((30 * sound.RATE + 1) * 4))
        upload = await asyncio.to_thread(self.runtime.import_upload, long_song, "long-song.wav")
        request = {"kind": "replace", "voice": "profile", "source_id": upload["id"],
                   "rights_confirmed": True, "language": "pl", "accent_conversion": True}
        cases = (
            ({"accent_conversion": "true"}, "pl", "Choose whether"),
            ({"kind": "vocals"}, "pl", "requires Replace vocals"),
            ({"voice": "designed"}, "pl", "requires Replace vocals"),
            ({"replacement_id": upload["id"]}, "pl", "requires Replace vocals"),
            ({"language": "auto"}, "pl", "Choose Polish"),
            ({"language": "en"}, "pl", "Choose Polish"),
            ({"reference_language": "pl"}, None, "recording with Polish"),
            ({}, "en", "recording with Polish"),
            ({"semitone_shift": 2}, "pl", "Set pitch shift to zero"),
            ({"rights_confirmed": False}, "pl", "Confirm that you have permission"),
            ({}, "pl-PL", "no longer than 30 seconds"),
        )
        for overrides, selected_language, error in cases:
            with self.subTest(overrides=overrides, selected_language=selected_language):
                with self.assertRaisesRegex(ValueError, error):
                    await self.runtime.submit({**request, **overrides}, reference, reference_language=selected_language)
        self.assertEqual(self.runtime.jobs(), [])
        self.assertEqual(list(self.runtime.work.iterdir()), [])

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
    async def test_profile_replacement_cleans_the_guide_and_finishes_the_vocal_by_default(self):
        import numpy as np

        rate = sound.RATE
        frames = int(1.25 * rate)
        original_song = note(self.temp / "song.wav", 1.25)
        reference = note(self.temp / "my-voice.wav", .5, 220)
        upload = await asyncio.to_thread(self.runtime.import_upload, original_song, "Song.wav")
        separate = self.runtime.engines.separate
        convert = self.runtime.engines.convert
        persist = self.runtime._persist
        phases = []

        def separate_with_rumble(*args):
            import soundfile as sf

            vocals, backing = separate(*args)
            time = np.arange(frames) / rate
            audio = .18 * np.sin(math.tau * 24 * time) + .4 * np.sin(math.tau * 330 * time)
            sf.write(vocals, np.column_stack((audio, audio)), rate, subtype="PCM_16")
            return vocals, backing

        def convert_loud_take(source, take, target, spec, reporter, stop):
            convert(source, take, target, spec, reporter, stop)
            note(target, .25, 430, amplitude=32000, starts_at=.05)

        def remember_phase(state):
            phases.append(state["phase"])
            persist(state)

        with (patch.object(self.runtime.engines, "separate", new=separate_with_rumble),
              patch.object(self.runtime.engines, "convert", new=convert_loud_take),
              patch.object(self.runtime, "_persist", new=remember_phase)):
            job = await self.runtime.submit({"kind": "replace", "voice": "profile", "source_id": upload["id"],
                                             "rights_confirmed": True}, reference)
            state = await self.job_finished(job["id"], "completed")
            await self.runtime.queue.join()

        self.assertEqual(self.runtime.engines.calls[-1], ("convert", True, reference.read_bytes()))
        expected_phases = ("Separating vocals", "Measuring separated vocal", "Cleaning guide vocal",
                           "Restoring guide", "Preparing guide dynamics", "Converting the vocal",
                           "Finishing the vocal", "Mixing")
        stages = [phases.index(phase) for phase in expected_phases]
        self.assertEqual(stages, sorted(stages))
        names = {"mix.wav", "vocals.wav", "backing.wav", "original-vocals.wav"}
        self.assertEqual({part["name"] for part in state["artifacts"]}, names)
        paths = {name: self.runtime.asset(job["id"], name) for name in names}
        self.assertTrue(all(sound._frames(path) == frames for path in paths.values()))

        guide_name, guide = self.runtime.engines.converted_guide
        self.assertEqual(guide_name, "swap-guide.wav")
        self.assertEqual(self.runtime.engines.calls[-3:-1],
                         [("clean", "dry-guide.wav"), ("restore", "apollo", "frcrn-guide.wav")])
        levels = state["vocal_levels"]
        self.assertEqual(levels["separated"], self.runtime._vocal_levels(paths["original-vocals.wav"], Event()))
        self.assertEqual(levels["target_lufs"], levels["separated"]["lufs"])
        self.assertLessEqual(levels["pre_swap"]["true_peak_dbtp"], levels["peak_ceiling_dbtp"])
        self.assertLessEqual(levels["pre_swap_thresholds"]["limiter_dbtp"], levels["peak_ceiling_dbtp"])
        self.assertLess(levels["pre_swap_thresholds"]["phrase_compressor_dbfs"],
                        levels["pre_swap_thresholds"]["peak_compressor_dbfs"])
        self.assertLessEqual(levels["finished"]["true_peak_dbtp"], levels["peak_ceiling_dbtp"])
        with wave.open(BytesIO(guide), "rb") as cleaned, wave.open(str(paths["original-vocals.wav"]), "rb") as raw:
            self.assertEqual(cleaned.getnframes(), frames)
            cleaned_samples = np.frombuffer(cleaned.readframes(frames), dtype="<i2").astype(np.float32)
            original_samples = np.frombuffer(raw.readframes(frames), dtype="<i2").astype(np.float32)
            clean_hum = abs(np.fft.rfft(cleaned_samples[::2])[30])
            original_hum = abs(np.fft.rfft(original_samples[::2])[30])
            self.assertLess(clean_hum, .10 * original_hum)
        with wave.open(str(paths["backing.wav"]), "rb") as backing, wave.open(str(original_song), "rb") as before:
            self.assertEqual(backing.readframes(frames), before.readframes(frames))
        with wave.open(str(paths["vocals.wav"]), "rb") as finished:
            shaped = np.frombuffer(finished.readframes(frames), dtype="<i2").reshape(-1, 2).astype(np.int32)
        self.assertLessEqual(np.abs(shaped).max(), 29501)
        self.assertAlmostEqual(np.flatnonzero(np.abs(shaped[:, 0]) > .15 * np.abs(shaped).max())[0],
                               rate // 20, delta=rate // 100)
        tail = shaped[int(.27 * rate):int(.35 * rate)]
        self.assertGreater(np.abs(tail[:, 0] - tail[:, 1]).max(), 3)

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
        self.assertEqual({item["name"] for item in artifacts},
                         {"mix.wav", "vocals.wav", "backing.wav", "guide.wav", "original-vocals.wav"})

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
