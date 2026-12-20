from __future__ import annotations

import asyncio
from array import array
from contextlib import closing, contextmanager
from io import BytesIO
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch
import wave

import soundfile as sf

from backend import akustia_runtime as sound


FFMPEG = shutil.which("ffmpeg") or os.environ.get("AKUSTIA_TEST_FFMPEG")
DEFAULT_PREVIEWS = ["vocal-stage-high-pass.wav", "vocal-stage-dereverb.wav", "vocal-stage-denoise.wav",
                    "vocal-stage-low-pass.wav", "vocal-stage-restoration.wav"]
CONVERSION_PREVIEWS = ["vocal-stage-dynamics.flac", "vocal-stage-converted.flac", "dry-vocals.wav"]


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
        note(target, spec["duration"] if spec.get("kind") == "music" else 1.25)

    def separate(self, source, directory, report, stop):
        self.calls.append(("separate", source))
        directory.mkdir()
        duration = sound._frames(source) / sound.RATE
        return note(directory / "song-vocal.wav", duration), note(directory / "song-backing.wav", duration)

    def dereverb_vocal(self, source, target, report, stop):
        self.calls.append(("dereverb", source.name))
        shutil.copyfile(source, target)

    def enhance_vocal(self, source, target, report, stop):
        self.calls.append(("enhance", source.name))
        shutil.copyfile(source, target)

    def restore_vocal(self, engine, source, target, report, stop):
        self.calls.append(("restore", engine, source.name))
        shutil.copyfile(source, target)

    def convert(self, source, reference, target, spec, report, stop):
        self.converted_guide = source.name, source.read_bytes()
        self.conversion_spec = dict(spec)
        self.calls.append(("convert", reference.parent == self.home / "work", reference.read_bytes()))
        note(target, sound._frames(source) / sound.RATE, 430)


@contextmanager
def dsp_workspace():
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        app = sound.Runtime(root / "data", FFMPEG)
        try:
            yield root, app
        finally:
            asyncio.run(app.close())


class VocalProcessingTests(unittest.TestCase):
    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    def test_all_optional_stages_can_be_bypassed_or_run_in_order(self):
        from backend import vocal_gain

        with dsp_workspace() as (work, app):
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

        with dsp_workspace() as (work, app):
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

        with dsp_workspace() as (work, app):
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
        with dsp_workspace() as (work, app):
            original = work / "wet-guide.wav"
            cleaned = work / "dry-guide.wav"
            with wave.open(str(original), "wb") as wav:
                wav.setparams((2, 2, rate, 0, "NONE", "not compressed"))
                wav.writeframes(np.rint(np.repeat(wet, 2) * 32767).astype("<i2").tobytes())
            evidence = app.prepare_conversion_vocal(original, cleaned, Event())
            self.assertEqual(sound._frames(cleaned), frames)
            self.assertAlmostEqual(evidence["echo_delay_ms"], 211, delta=1)
            self.assertGreater(evidence["echo_subtraction_gain"], .16)
            take = sf.read(cleaned, dtype="float64")[0][:, 0]
        spectrum = abs(np.fft.rfft(take))
        self.assertLess(spectrum[24 * 12], .15 * abs(np.fft.rfft(wet)[24 * 12]))
        self.assertLess(abs(np.dot(take[delay:], source[:-delay])), .62 * abs(np.dot(wet[delay:], source[:-delay])))
        # Measure the reflection after a dry burst ends separately from the
        # overlapped part, where the direct note should keep most of its level.
        from scipy.ndimage import maximum_filter1d
        tail = maximum_filter1d(abs(source), size=rate // 50)[early:] < 1e-5
        self.assertLess(abs(np.dot(take[early:][tail], source[:-early][tail])),
                        .87 * abs(np.dot(wet[early:][tail], source[:-early][tail])))
        self.assertGreater(np.dot(take, source) / np.dot(source, source), .67)

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    def test_vocal_finish_controls_peaks_and_preserves_alignment(self):
        import numpy as np

        with dsp_workspace() as (work, app):
            rate = sound.RATE
            original = note(work / "original.wav", 1.25, amplitude=32000, starts_at=.25)
            finished = work / "finished.wav"
            app.finish_converted_vocal(original, finished, int(1.5 * rate), Event())
            processed = sf.read(finished, dtype="int32")[0][:, 0] / 65536
            self.assertEqual(len(processed), int(1.5 * rate))
            self.assertLessEqual(abs(processed).max(), 29501)
            self.assertAlmostEqual(np.flatnonzero(np.abs(processed) > 4096)[0], rate // 4, delta=rate // 100)

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    def test_room_reverb_is_short_diffuse_and_keeps_the_dry_onset_aligned(self):
        import numpy as np

        with dsp_workspace() as (work, app):
            rate = sound.RATE
            frames, onset = rate, rate // 4
            original, dry, finished = (work / name for name in ("impulse.wav", "dry.wav", "finished.wav"))
            impulse = np.zeros((frames, 2), dtype="<i2")
            impulse[onset] = 12000
            with wave.open(str(original), "wb") as wav:
                wav.setparams((2, 2, rate, 0, "NONE", "not compressed"))
                wav.writeframes(impulse.tobytes())
            app._media(["-i", original, "-af", f"{sound.VOCAL_DEFINITION},{sound.VOCAL_PEAK_CONTROL}",
                        "-c:a", "pcm_s16le", dry], Event(), "The dry comparison could not be created.")
            app.finish_converted_vocal(original, finished, frames, Event())
            self.assertEqual(sound._frames(finished), frames)
            direct = sf.read(dry, dtype="float32")[0] * 32768
            mixed = sf.read(finished, dtype="float32")[0] * 32768
            room = mixed - direct
            self.assertLessEqual(np.max(np.abs(room[:onset + rate // 125])), 2.)
            self.assertLessEqual(np.max(np.abs(room[onset + rate // 5:])), 2.)
            energy_fraction = np.sum(room ** 2, axis=0) / np.sum(direct ** 2, axis=0)
            self.assertTrue(np.all((.0038 < energy_fraction) & (energy_fraction < .0074)), energy_fraction)
            self.assertLess(np.max(np.abs(room)) / np.max(np.abs(direct)), .010)
            self.assertLess(abs(np.corrcoef(room.T)[0, 1]), .25)


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_render_history_search_finds_older_versions_and_includes_video_ancestors(self):
        def save(identifier, kind, title, created, **links):
            job = {"id": identifier, "kind": kind, "version_name": title, "created_at": created,
                   "status": "completed", "artifacts": [], **links}
            self.runtime._persist(job)

        song, export, edit = ("1" * 32, "2" * 32, "3" * 32)
        save(song, "music", "Łódź reprise", "2026-01-01T12:00:00Z")
        save(export, "video", "Landscape cut", "2026-01-02T12:00:00Z", parent_job_id=song, song_job_id=song)
        save(edit, "video", "Short intro", "2026-01-03T12:00:00Z", parent_job_id=export, song_job_id=song,
             assignment={"video_options": {"trim_only": True}})
        for index in range(101):
            save(f"{index + 100:032x}", "music", "Another render", "2026-01-04T12:00:00Z")
        self.assertNotIn(edit, {job["id"] for job in self.runtime.job_page()["jobs"]})
        result = self.runtime.job_page(query="lodz short")
        self.assertEqual(result["match_ids"], [edit])
        self.assertEqual({job["id"] for job in result["jobs"]}, {song, export, edit})
        self.assertIsNone(result["next_cursor"])

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_crop_retry_uses_the_saved_original_video(self):
        from backend import quick_video

        parent = "b" * 32
        folder = self.runtime.artifacts_path / parent
        folder.mkdir()
        original = folder / "quick-video.mp4"
        original.write_bytes(b"full frame and original soundtrack")
        self.runtime._persist({"id": parent, "kind": "video", "status": "completed", "created_at": sound._now(),
                               "artifacts": [self.runtime._result_link(parent, original.name)]})
        crop = {"x": .25, "y": 0, "width": .5, "height": 1}

        def crop_media(_media, source, area, work, _stop, **_kwargs):
            self.assertEqual(source.read_bytes(), b"full frame and original soundtrack")
            self.assertEqual(area, crop)
            target = work / "out" / "quick-video.mp4"
            target.write_bytes(b"cropped frame and original soundtrack")
            return [target.name]

        with patch.object(quick_video, "render_crop", side_effect=crop_media):
            job = await self.runtime.submit_video_crop(parent, crop, version_name="New crop")
            completed = await self.job_finished(job["id"], "completed")
            self.assertEqual(completed["parent_job_id"], parent)
            self.assertEqual(completed["assignment"]["video_options"]["crop"], crop)
            self.assertEqual(original.read_bytes(), b"full frame and original soundtrack")
            original.unlink()
            retry = await self.runtime.recover_job(job["id"], False)
            await self.job_finished(retry["id"], "completed")
            self.assertEqual(self.runtime.asset(retry["id"], original.name).read_bytes(), b"cropped frame and original soundtrack")

    async def test_storage_cleanup_keeps_used_and_linked_uploads(self):
        entries = [await asyncio.to_thread(self.runtime.import_upload, note(self.temp / f"import-{index}.wav", .15),
                                          f"import-{index}.wav") for index in range(3)]
        old = "2000-01-01T00:00:00+00:00"
        with closing(self.runtime._db()) as db, db:
            db.execute("UPDATE uploads SET created_at=?", (old,))
        self.runtime._upload(entries[1]["id"])
        self.runtime._persist({"id": "f" * 32, "kind": "replace", "status": "completed", "created_at": old,
                               "assignment": {"source": {"upload_id": entries[2]["id"]}}})
        self.assertEqual(self.runtime.workspace_storage()["unused_imports"], 1)
        self.assertEqual(self.runtime.workspace_storage(cleanup=True)["removed_imports"], 1)
        with self.assertRaises(FileNotFoundError):
            self.runtime.uploaded_audio(entries[0]["id"])
        for entry in entries[1:]:
            self.assertTrue(self.runtime.uploaded_audio(entry["id"]).is_file())

    async def test_storage_clears_only_selected_category_and_keeps_retry_when_nothing_was_removed(self):
        identifier = "f" * 32
        state = {"id": identifier, "kind": "music", "status": "completed", "created_at": "2026-12-13",
                 "retry_available": True, "resume_stage": "generated"}
        self.runtime._persist(state)
        folder = self.runtime._recovery_folder(identifier)
        folder.mkdir()
        for name in ("generated.wav", "generated-metadata.json", "recipe.json"):
            (folder / name).write_bytes(b"fixture")
        output = folder / "dry-result" / "mix.wav"
        output.parent.mkdir()
        output.write_bytes(b"retained")
        self.assertEqual(self.runtime.retry_storage(identifier)["checkpoints"],
                         {"count": 2, "bytes": 14, "reclaimable_bytes": 14})
        self.assertEqual(self.runtime.forget_retry_inputs(identifier)["removed"], 0)
        self.assertTrue(self.runtime._job(identifier)["retry_available"])
        self.assertEqual(self.runtime.forget_retry_inputs(identifier, category="checkpoints")["removed_bytes"], 14)
        self.assertTrue(self.runtime._job(identifier)["retry_available"])
        self.assertIsNone(self.runtime._job(identifier)["resume_stage"])
        self.assertEqual(output.read_bytes(), b"retained")
        self.assertTrue((folder / "recipe.json").exists())
        (folder / "reference-guide.wav").write_bytes(b"source")
        self.assertEqual(self.runtime.forget_retry_inputs(identifier)["removed"], 1)
        self.assertFalse(self.runtime._job(identifier)["retry_available"])

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_queued_youtube_import_reuses_the_same_acquisition_on_retry(self):
        source = note(self.temp / "fixture-youtube.wav", .5)
        loads = []
        selection = {"url": "https://www.youtube.com/watch?v=DQ5WqbM6ybY", "start": 2.0, "end": 2.5}

        def loader(folder, report, stop):
            loads.append(folder)
            report("Downloading YouTube audio", 60, "Downloading YouTube audio.")
            return source, {"title": "Fixture audio", "start": 2.0, "end": 2.5}

        self.runtime.youtube_loader = lambda _selection: loader
        job = self.runtime.submit_youtube_upload(selection, loader)
        first = await self.job_finished(job["id"], "completed")
        retry = await self.runtime.recover_job(job["id"], False)
        second = await self.job_finished(retry["id"], "completed")
        self.assertEqual(len(loads), 1)
        self.assertEqual(first["imported_audio"], second["imported_audio"])

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_audio_precision_survives_import_preview_and_compatible_export(self):
        import numpy as np

        source = self.temp / "precision.wav"
        samples = np.tile([16384, -32768], (sound.RATE, 1)).astype(np.int32)
        sf.write(source, samples, sound.RATE, subtype="PCM_24", format="WAVEX")
        upload = await asyncio.to_thread(self.runtime.import_upload, source, source.name)
        canonical = self.runtime._upload(upload["id"])
        preview = self.temp / "preview.flac"
        compatible = self.temp / "compatible.wav"
        stop = Event()
        await asyncio.to_thread(self.runtime._preview, canonical, preview, len(samples), stop)
        await asyncio.to_thread(self.runtime.export_pcm16, preview, compatible, stop)

        for path in (canonical, preview):
            self.assertEqual(sf.info(path).subtype, "PCM_24")
            np.testing.assert_array_equal(sf.read(path, dtype="int32")[0], samples)
        self.assertEqual(sf.info(compatible).subtype, "PCM_16")
        self.assertEqual(sound._frames(compatible), len(samples))

    def test_render_budget_accounts_for_singer_stems_and_reports_resource_failures(self):
        from types import SimpleNamespace

        state = {"kind": "split", "assignment": {"duration": 60, "singer_split": {"singers": 3}}}
        with patch.object(shutil, "disk_usage", return_value=SimpleNamespace(free=600 * 1024**2)):
            with self.assertRaises(sound.WorkerFailure) as error:
                self.runtime._render_budget(state)
            self.assertEqual(error.exception.reason, "disk_space")
        with patch.object(shutil, "disk_usage", return_value=SimpleNamespace(free=1024**3)), \
             patch.object(self.runtime, "available_host_memory", return_value=500 * 1024**2):
            with self.assertRaises(sound.WorkerFailure) as error:
                self.runtime._render_budget(state)
            self.assertEqual(error.exception.reason, "memory")
            self.assertGreater(state["resources"]["scratch_budget_bytes"], 600 * 1024**2)

    async def asyncSetUp(self):
        self.temp = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(sound, "Engines", TestEngines))
        self.runtime = sound.Runtime(self.temp / "data", FFMPEG)

    async def asyncTearDown(self):
        await self.runtime.close()

    def test_old_fast_retries_restore_the_effective_steps_across_nested_settings(self):
        for profile, expected in [("compact", 8), ("base", 20)]:
            settings = {"music_profile": profile, "steps": 20}
            options = {"inference": {"steps": 20}}
            receipt = {"inference": {"steps": 20}}
            self.runtime._restore_music_steps(settings, options, receipt)
            for row in (settings, options["inference"], receipt["inference"]):
                self.assertEqual(row["steps"], expected)

    async def test_synthesis_restart_keeps_the_lyrics_plan_only_before_diffusion(self):
        original, retry, fresh = [self.temp / name for name in ("source", "retry", "restart")]
        for directory in (original, retry, fresh):
            directory.mkdir()
        for filename in ("recipe.json", "lyrics-plan.json", "generated.wav", "generated-metadata.json"):
            (original / filename).write_bytes(b"data")
        failure = {"status": "failed", "kind": "music", "failed_stage": "synthesis"}
        self.assertTrue(self.runtime._can_restart_stage(failure, original))
        self.assertEqual(self.runtime._restart_files(original, retry, "synthesis"), "lyrics")
        self.assertEqual([item.name for item in retry.iterdir()], ["lyrics-plan.json"])
        self.assertIsNone(self.runtime._restart_files(original, fresh, "arrangement"))
        self.assertFalse((fresh / "lyrics-plan.json").exists())

    async def test_youtube_upload_is_reusable_and_retains_its_original_video_clock(self):
        source = note(self.temp / "download.wav", 2)
        selection = {"url": "https://www.youtube.com/watch?v=DQ5WqbM6ybY", "start": 23.5, "end": 25.5}
        observed = []

        def load(work, stop):
            observed.append(work)
            self.assertFalse(stop.is_set())
            return source, {"title": "Example video", "start": 23.5, "end": 25.5, "video_duration": 30}

        first = self.runtime.import_youtube_upload(selection, load, Event())
        again = self.runtime.import_youtube_upload(selection, load, Event())
        self.assertEqual(first, again)
        self.assertEqual(len(observed), 1)
        self.assertFalse(observed[0].exists())
        self.assertEqual(first["origin"], {"kind": "youtube", **selection, "video_duration": 30,
                                          "duration": 2, "title": "Example video"})
        self.assertEqual(sound._frames(self.runtime.uploaded_audio(first["id"])), 2 * sound.RATE)
        _, labels = self.runtime._transform_inputs([{"upload_id": first["id"], "role": "style_reference"}])
        self.assertEqual(labels[0]["origin"], first["origin"])
        self.assertEqual(self.runtime._upload_details(first["id"])["origin"], first["origin"])
        cancelled = Event()
        cancelled.set()
        with self.assertRaises(InterruptedError):
            self.runtime.import_youtube_upload(selection, load, cancelled)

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

    async def test_lyric_timing_uses_dry_vocal_and_reuses_recognition_for_edits(self):
        identifier = "d" * 32
        directory = self.runtime.artifacts_path / identifier
        directory.mkdir()
        names = ["mix.wav", "dry-vocals.wav", "vocals.wav", "backing.wav"]
        self.runtime._persist({"id": identifier, "status": "completed", "kind": "replace",
                               "created_at": "2026-12-10T00:00:00Z",
                               "artifacts": [{"name": name} for name in names]})
        for name in names:
            note(directory / name, 4)
        self.assertTrue(self.runtime.video_sources()["mixes"][0]["hasVocals"])
        sources = []

        def transcribe(path, work, duration, report, stop):
            sources.append(path)
            self.assertEqual(duration, 4)
            return {"language": "pl", "cues": [{"words": [
                {"text": "Czesc", "start": 1, "end": 1.5},
                {"text": "swiecie", "start": 1.5, "end": 2.2},
            ]}]}

        async def align(text):
            job = await self.runtime.submit_lyric_timing(identifier, "mix.wav", text, "pl",
                                                        transcribe, "whisper-base")
            await self.job_finished(job["id"], "completed")
            return self.runtime.lyric_timing_status(job["id"])

        first = await align("Cześć, świecie!")
        edited = await align("Cześć, świecie?")
        self.assertEqual(sources, [directory / "dry-vocals.wav"])
        self.assertEqual(first["lines"][0]["start"], 1)
        self.assertEqual(first["lines"][0]["text"], "Cześć, świecie!")
        self.assertEqual(edited["lines"][0]["text"], "Cześć, świecie?")
        self.assertEqual(edited["matched_words"], 2)
        with self.assertRaisesRegex(ValueError, "full mix or isolated vocals"):
            await self.runtime.submit_lyric_timing(identifier, "backing.wav", "", "pl",
                                                   transcribe, "whisper-base")

    async def test_lyric_video_retry_preserves_reactive_effects_reviewed_lyrics_and_marker(self):
        from backend import quick_video

        self.runtime.set_ffmpeg("fixture-ffmpeg")
        upload_id = "a" * 32
        note(self.temp / "soundtrack.wav", 4)
        lyrics = {"lines": [{"text": "Zażółć gęślą", "start": 1, "end": 2.5, "effect": "karaoke"}],
                  "style": {"effect": "fade"}}
        cover = b"\xff\xd8\xff"
        marker = b"\x89PNG\r\n\x1a\n"
        rendered = []

        def render(_media, _source, _duration, _images, _mode, _position, _transition, work, _stop, **options):
            self.assertTrue(callable(options.pop("report")))
            self.assertIs(options.pop("verify"), quick_video._verify_video)
            rendered.append(options)
            (work / "out" / "quick-video.mp4").write_bytes(b"verified by the mocked renderer")
            return ["quick-video.mp4"]

        with patch.object(self.runtime, "_upload", return_value=self.temp / "soundtrack.wav"), \
                patch.object(self.runtime, "_wav", return_value=4 * sound.RATE), \
                patch.object(quick_video, "render", side_effect=render):
            job = await self.runtime.submit_video([cover], "artwork", "bottom-left", "cut", upload_id,
                                                 None, None, lyrics=lyrics, lyric_marker=marker,
                                                 motion="audio-reactive", audio_motion_strength=75,
                                                 visualizer="bars", visualizer_palette="mint", visualizer_position="upper")
            first = await self.job_finished(job["id"], "completed")
            options = first["assignment"]["video_options"]
            self.assertEqual(options["lyric_lines"], 1)
            self.assertEqual(options["audio_motion_strength"], 75)
            self.assertEqual(options["visualizer_palette"], "mint")
            self.assertEqual(options["visualizer_position"], "upper")
            retry = await self.runtime.recover_job(job["id"], False)
            await self.job_finished(retry["id"], "completed")

        self.assertEqual(rendered[0], rendered[1])
        self.assertEqual(rendered[0]["lyric_marker"], marker)
        self.assertEqual(rendered[0]["lyrics"]["lines"][0]["text"], lyrics["lines"][0]["text"])

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_quick_video_bounces_a_transparent_image_and_reuses_motion_on_retry(self):
        from backend import quick_video
        import numpy as np

        logo = self.temp / "logo.png"
        subprocess.run([
            FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "lavfi",
            "-i", "color=red:s=80x50,format=rgba,pad=100:60:10:5:color=white@0",
            "-frames:v", "1", "-threads:v", "1", str(logo),
        ], check=True, capture_output=True)
        track = note(self.temp / "song.wav", 2.75)
        upload = self.runtime.import_upload(track, "Song.wav")
        settings = {"motion": "bounce", "motion_speed": "fast", "bounce_size": 20,
                    "background": "#204060", "aspect": "square"}
        version = await self.runtime.submit_video([logo.read_bytes()], "artwork", "bottom-left", "cut",
                                                  upload["id"], None, None, image_names=["Logo.png"],
                                                  version_name="Bouncing logo", **settings)
        self.assertEqual(version["version_name"], "Bouncing logo")
        options = version["render_details"]["processing"]["video_options"]
        self.assertEqual({key: options[key] for key in settings}, settings)
        self.assertEqual(options["image_names"], ["Logo.png"])
        result = await self.job_finished(version["id"], "completed")
        video = self.runtime.asset(result["id"], "quick-video.mp4")
        center_x = []
        center_y = []
        width, height = quick_video.ASPECTS["square"]
        for second in (0, 1.4, 2.5):
            output = subprocess.check_output([
                FFMPEG, "-hide_banner", "-loglevel", "error", "-ss", str(second), "-i", str(video),
                "-map", "0:v:0", "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
            ])
            rgb = np.frombuffer(output, dtype=np.uint8).reshape(height, width, 3)
            y, x = np.where((rgb[:, :, 0] > 175) & (rgb[:, :, 1] < 75) & (rgb[:, :, 2] < 75))
            self.assertGreater(len(x), 8000)
            self.assertGreater(float(np.mean(rgb[y.min() - 3:y.min(), x.min():x.max(), 2])), 70)
            center_x.append(float(np.mean(x)))
            center_y.append(float(np.mean(y)))
        self.assertGreater(center_x[1], center_x[0] + 450)
        self.assertGreater(center_x[1], center_x[2] + 350)
        self.assertGreater(center_y[1], center_y[0] + 350)
        self.assertGreater(center_y[1], center_y[2] + 80)

        with patch.object(quick_video, "render", return_value=[]) as render:
            repeat = await self.runtime.recover_job(version["id"], resume=False)
            await self.job_finished(repeat["id"], "completed")
            replayed = dict(render.call_args.kwargs)
            self.assertTrue(callable(replayed.pop("report")))
            self.assertIs(replayed.pop("verify"), quick_video._verify_video)
            self.assertEqual(replayed, {**quick_video.DEFAULTS, **settings})
            self.assertEqual(render.call_args.args[3], [logo.read_bytes()])

    def test_quick_video_rejects_unbounded_motion_inputs(self):
        from backend import quick_video

        for settings in ({"motion": "warp"}, {"motion_speed": "0.1"}, {"bounce_size": 99},
                         {"bounce_size": True}, {"background": "#123;null"}, {"aspect": "4k"}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                quick_video.validate("artwork", "bottom-left", "cut", [quick_video.PNG], **settings)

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
        waiting_render = self.runtime._enqueue("music", lambda *_: [])
        positions = {item["id"]: item.get("queue_position") for item in self.runtime.job_page()["jobs"]}
        self.assertEqual(positions[queued["id"]], 1)
        self.assertEqual(positions[waiting_render["id"]], 2)
        cancelled = await self.runtime.cancel(queued["id"])
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertEqual(self.runtime._job(job["id"])["status"], "running")
        positions = {item["id"]: item.get("queue_position") for item in self.runtime.job_page()["jobs"]}
        self.assertEqual(positions[waiting_render["id"]], 1)
        await self.runtime.cancel(waiting_render["id"])
        self.runtime.engines.end_setup.set()
        await self.job_finished(job["id"], "completed")
        await self.job_finished(queued["id"], "cancelled")
        self.assertEqual(self.runtime.engines.calls, [("setup", "ace-step", "auto")])
        await self.runtime.close()
        restored = sound.Runtime(self.runtime.home, FFMPEG)
        self.assertEqual([item["status"] for item in restored.jobs()], ["cancelled", "cancelled", "completed"])
        await restored.close()

    async def test_render_history_keeps_active_jobs_and_loads_older_rows_with_equal_timestamps(self):
        created = "2026-12-10T00:00:00.000000+00:00"
        for index in range(103):
            identifier = f"{index:032x}"
            job = {"id": identifier, "created_at": created, "kind": "music", "status": "completed"}
            if index == 0:
                job["status"] = "running"
            if index == 102:
                job["song_job_id"] = f"{1:032x}"
            self.runtime._persist(job)
        first = self.runtime.job_page()
        self.assertTrue(first["queue_positions_available"])
        self.assertEqual(first["next_cursor"], f"{3:032x}")
        self.assertEqual(len(first["jobs"]), 102)
        rows = {row["id"]: row for row in first["jobs"]}
        self.assertFalse(rows["0" * 32]["can_cancel"])
        self.assertIn(f"{1:032x}", rows)
        older = self.runtime.job_page(first["next_cursor"])
        self.assertIsNone(older["next_cursor"])
        self.assertEqual([row["id"] for row in older["jobs"]], [f"{index:032x}" for index in (2, 1, 0)])

    async def test_interrupted_history_has_recovery_instruction(self):
        original = {"id": "0" * 32, "created_at": sound._now(), "status": "running", "kind": "music"}
        self.runtime._persist(original)
        snapshot = self.runtime._take_snapshot(original["id"])
        snapshot.write_bytes(b"staged audio")
        with self.assertRaises(sound.WorkerFailure) as error:
            sound.Runtime(self.runtime.home, FFMPEG)
        self.assertEqual(error.exception.reason, "workspace_busy")
        self.assertEqual(self.runtime._job(original["id"])["status"], "running")
        await self.runtime.close()
        restored = sound.Runtime(self.runtime.home, FFMPEG)
        state = restored.jobs()[0]
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["phase"], "interrupted")
        self.assertIn("Submit the job again", state["message"])
        self.assertFalse(snapshot.exists())
        await restored.close()

    async def test_restart_reconciles_an_audio_render_saved_before_the_database_commit(self):
        import sqlite3

        persist = self.runtime._persist

        def unavailable_at_commit(state):
            if state["status"] == "completed":
                raise sqlite3.OperationalError("fixture stopped before commit")
            persist(state)

        def render(work, report, stop):
            note(work / "out" / "mix.wav", .15)
            return ["mix.wav"]

        with patch.object(self.runtime, "_persist", side_effect=unavailable_at_commit):
            job = self.runtime._enqueue("music", render)
            await asyncio.wait_for(self.runtime.queue.join(), 5)
        self.assertEqual(self.runtime._job(job["id"])["status"], "running")
        await self.runtime.close()
        restored = sound.Runtime(self.runtime.home, FFMPEG)
        try:
            self.assertEqual(restored._job(job["id"])["status"], "completed")
            self.assertEqual(sound._frames(restored.asset(job["id"], "mix.wav")), round(.15 * sound.RATE))
            self.assertFalse(restored.interrupted)
        finally:
            await restored.close()

    def test_video_sources_find_paged_mixes_and_exclude_nonplayable_artifacts(self):
        created = "2026-12-10T00:00:00.000000+00:00"
        root_id = f"{1:032x}"
        for index in range(1, 26):
            identifier = f"{index:032x}"
            stem = "vocals.wav" if index == 24 else "mix.wav"
            job = {"id": identifier, "created_at": created,
                   "kind": "vocals" if index == 1 else "remix",
                   "status": "running" if index == 25 else "completed",
                   "artifacts": [{"name": stem}]}
            if index == 1:
                job["assignment"] = {"source": {"file_name": "Łódź chorus.wav"}}
            else:
                job["song_job_id"] = root_id
            if index == 23:
                job["version_name"] = "Bright mix"
            self.runtime._persist(job)
            if index != 22:
                folder = self.runtime.artifacts_path / identifier
                folder.mkdir()
                note(folder / stem, 1)
        first = self.runtime.video_sources()
        self.assertEqual(len(first["mixes"]), 20)
        self.assertEqual(first["mixes"][0], {"jobId": f"{23:032x}", "name": "mix.wav", "label": "Bright mix",
                                             "source": "Łódź chorus.wav", "createdAt": created, "duration": 1,
                                             "hasVocals": False})
        older = self.runtime.video_sources(before=first["nextCursor"])
        self.assertEqual([entry["jobId"] for entry in older["mixes"]], [f"{2:032x}", root_id])
        self.assertIsNone(older["nextCursor"])
        self.assertEqual(self.runtime.video_sources("łódź bright")["mixes"], first["mixes"][:1])

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_shutdown_keeps_queue_for_next_start(self):
        await self.runtime.setup("ace-step")
        self.assertTrue(await asyncio.to_thread(self.runtime.engines.setup_started.wait, 5))
        render = await self.runtime.submit({"kind": "music", "prompt": "Quiet strings", "instrumental": True})
        await self.runtime.close()
        self.assertTrue(self.runtime._job(render["id"])["requeue_on_start"])

        restored = sound.Runtime(self.runtime.home, FFMPEG)
        restored.engines.end_setup.set()
        try:
            await restored.recover_interrupted(None)
            await asyncio.wait_for(restored.queue.join(), 10)
            attempts = [item for item in restored.jobs() if item.get("parent_job_id") == render["id"]]
            self.assertEqual([(item["status"], item["recovery_action"]) for item in attempts], [("completed", "retry")])
            self.assertNotIn("requeue_on_start", restored._job(render["id"]))
        finally:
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
        with self.assertRaisesRegex(ValueError, "Set up Vocal separation"):
            await self.runtime.submit({"kind": "vocals", "lyrics": "Short example"})
        self.assertEqual(self.runtime.jobs(), [])

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_polish_accent_requires_its_own_model_and_reuses_stem_processing(self):
        source = note(self.temp / "song.wav", .5)
        reference = note(self.temp / "my-voice.wav", .5, 220)
        upload = await asyncio.to_thread(self.runtime.import_upload, source, "song.wav")
        request = {"kind": "replace", "voice": "profile", "source_id": upload["id"],
                   "rights_confirmed": True, "language": "pl", "accent_conversion": True}
        self.runtime.engines.available = {sound.SEPARATION_ENGINE, sound.DEREVERB_ENGINE, sound.ENHANCEMENT_ENGINE,
                                          sound.DEFAULT_RESTORATION, "seed-vc"}
        with self.assertRaisesRegex(ValueError, "Set up Polish accent conversion"):
            await self.runtime.submit(request, reference, reference_language="pl")
        self.assertEqual(self.runtime.jobs(), [])

        self.runtime.engines.available = {sound.SEPARATION_ENGINE, sound.DEREVERB_ENGINE, sound.ENHANCEMENT_ENGINE,
                                          "storm", "seed-vc-accent"}
        with self.assertRaisesRegex(ValueError, "Set up Restore missing detail"):
            await self.runtime.submit(request, reference, reference_language="pl")
        request["vocal_restoration"] = "storm"
        with self.assertRaisesRegex(ValueError, "Set up Voice swap"):
            await self.runtime.submit({**request, "accent_conversion": False}, reference)
        self.assertEqual(self.runtime.catalog()["max_accent_source_duration"], 30)
        job = await self.runtime.submit(request, reference, reference_language="pl_PL")
        state = await self.job_finished(job["id"], "completed")
        self.assertEqual(state["vocal_restoration"], "storm")
        self.assertIn(("restore", "storm", "vocal-stage-low-pass.wav"), self.runtime.engines.calls)
        self.assertEqual(self.runtime.engines.converted_guide[0], "swap-guide.wav")
        self.assertIs(self.runtime.engines.conversion_spec["accent_conversion"], True)
        self.assertEqual(self.runtime.engines.conversion_spec["language"], "pl")
        self.assertEqual({asset["name"] for asset in state["artifacts"]},
                         {"mix.wav", "vocals.wav", "backing.wav", "original-vocals.wav",
                          *DEFAULT_PREVIEWS, *CONVERSION_PREVIEWS})
        for asset in state["artifacts"]:
            self.assertEqual(self.runtime.waveform(job["id"], asset["name"])["duration"], .5)

        full_source = self.temp / "long-accent.wav"
        with wave.open(str(source), "rb") as original, wave.open(str(full_source), "wb") as extended:
            extended.setparams(original.getparams())
            extended.writeframes(bytes(31 * sound.RATE * 4))
            extended.writeframes(original.readframes(original.getnframes()))
        staged = await asyncio.to_thread(self.runtime.import_upload, full_source, "long-accent.wav")
        excerpt = {"start": 31, "end": 31.5}
        short = await self.runtime.submit({**request, "source_id": staged["id"], "accent_excerpt": excerpt},
                                          reference, reference_language="pl")
        state = await self.job_finished(short["id"], "completed")
        self.assertEqual(state["assignment"]["accent_excerpt"], excerpt)
        self.assertEqual(self.runtime.waveform(short["id"], "mix.wav")["duration"], .5)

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
        names = {"mix.wav", "vocals.wav", "backing.wav", "original-vocals.wav", "vocal-stage-converted.flac",
                 "dry-vocals.wav"}
        self.assertEqual(set(item["name"] for item in state["artifacts"]), names)
        for filename in names:
            self.assertEqual(self.runtime.waveform(job['id'], filename)['duration'], 1.25)
        with sf.SoundFile(self.runtime.asset(job["id"], "mix.wav")) as result:
            self.assertLessEqual(abs(result.read()).max(), .94 + 2 ** -23)
        with sf.SoundFile(self.runtime.asset(job["id"], "vocals.wav")) as result:
            result.seek(sound.RATE // 2)
            self.assertFalse(result.read(100).any())
        with self.assertRaises(FileNotFoundError):
            self.runtime.asset(job["id"], "../mix.wav")
        self.assertEqual([call[0] for call in self.runtime.engines.calls], ["separate"])

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_remix_reuses_pitch_and_restarts_after_failed_mixing(self):
        source = note(self.temp / "song.wav", 1.25)
        vocal = note(self.temp / "replacement.wav", .25, 420)
        song = await asyncio.to_thread(self.runtime.import_upload, source, "Song.wav")
        replacement = await asyncio.to_thread(self.runtime.import_upload, vocal, "Replacement.wav")

        def shift(guide, reference, target, settings, report, stop):
            self.assertIsNone(reference)
            self.assertEqual(settings, {"mode": "manual", "semitones": 3})
            shutil.copyfile(guide, target)
            return settings

        with patch.object(self.runtime.engines, "shift_pitch", side_effect=shift, create=True) as pitch:
            job = await self.runtime.submit({"kind": "replace", "source_id": song["id"],
                                             "replacement_id": replacement["id"], "rights_confirmed": True,
                                             "mix_pitch": 3})
            await self.job_finished(job["id"], "completed")
            mix = {"vocal_gain_db": -12, "backing_gain_db": -8, "vocal_reverb": "spacy",
                   "vocal_eq_compression": "aggressive", "mix_pitch": 3}
            with patch.object(self.runtime, "_mix", side_effect=ValueError("Test failure during mixing")):
                remix = await self.runtime.submit_remix(job["id"], mix, version_name="Second mix")
                failure = await self.job_finished(remix["id"], "failed")
            self.assertEqual(failure["failed_stage"], "Mixing")
            self.assertEqual(failure["resume_stage"], "mix_finished")
            with patch.object(self.runtime, "finish_converted_vocal", side_effect=AssertionError("Already finished")):
                retry = await self.runtime.recover_job(remix["id"], False, restart_stage=True)
                finished = await self.job_finished(retry["id"], "completed")
                level_only = await self.runtime.submit_remix(finished["id"], {**mix, "backing_gain_db": -15})
                await self.job_finished(level_only["id"], "completed")
            self.assertEqual(finished["mix_settings"], mix)
            self.assertEqual(finished["song_job_id"], job["id"])
            self.assertEqual(finished["parent_job_id"], remix["id"])
            self.assertEqual(finished["recovery_action"], "stage")
            self.assertEqual(finished["version_name"], "Second mix")
            self.assertEqual(pitch.call_count, 1)

        self.assertEqual([call[0] for call in self.runtime.engines.calls], ["separate"])
        for name in ("dry-vocals.wav", "mix-pitched-vocals.wav", "backing.wav"):
            self.assertEqual(self.runtime.asset(finished["id"], name).read_bytes(),
                             self.runtime.asset(job["id"], name).read_bytes())
        self.assertNotEqual(self.runtime.asset(finished["id"], "mix.wav").read_bytes(),
                            self.runtime.asset(job["id"], "mix.wav").read_bytes())

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_pre_swap_pitch_reuses_preparation_and_remix_preserves_the_replacement_lineage(self):
        original_song = note(self.temp / "song.wav", 1.25)
        reference = note(self.temp / "voice.wav", .5)
        upload = await asyncio.to_thread(self.runtime.import_upload, original_song, "Song.wav")
        engines = self.runtime.engines
        shifts = []

        def shift(guide, pitch_reference, target, options, report, stop):
            self.assertEqual(guide.name, "swap-guide.wav")
            self.assertIsNone(pitch_reference)
            shifts.append(options["semitones"])
            note(target, sound._frames(guide) / sound.RATE, 440 + options["semitones"] * 10)
            return options

        saved_voice_job = {"kind": "replace", "voice": "profile", "source_id": upload["id"],
                           "rights_confirmed": True, "pre_swap_pitch": 3}
        voice = {"profile_id": "singer-1", "profile_name": "Lead", "recording_id": "voice-1",
                 "recording_label": "Soft take", "language": "pl", "emotion": "calm",
                 "origin": {"kind": "upload", "start": 3, "end": 4, "url": str(reference)}}
        with patch.object(engines, "shift_pitch", side_effect=shift, create=True):
            original = await self.runtime.submit(saved_voice_job, reference, voice_details=voice)
            details = original["render_details"]
            self.assertEqual(details["source"]["file_name"], "Song.wav")
            self.assertEqual(details["source"]["duration"], 1.25)
            self.assertEqual(details["voices"][0]["reference"]["recording_label"], "Soft take")
            self.assertEqual(details["voices"][0]["reference"]["origin"], {"kind": "upload", "start": 3, "end": 4})
            self.assertNotIn(str(self.temp), json.dumps(details))
            original_result = await self.job_finished(original["id"], "completed")
            self.assertTrue(original_result["pre_swap_pitch_editable"])
            self.assertEqual(engines.converted_guide[0], "guide-pitched.wav")
            self.assertTrue(self.runtime.asset(original["id"], "vocal-stage-pre-swap-pitch.flac").is_file())
            unchanged = await self.runtime.submit_pre_swap_pitch(
                original["id"], 3, {"backing_gain_db": -6, "vocal_reverb": "light"}
            )
            await self.job_finished(unchanged["id"], "completed")
            self.assertEqual(unchanged["kind"], "remix")
            remix_details = unchanged["render_details"]
            self.assertEqual(remix_details["source"], details["source"])
            self.assertEqual(remix_details["input"]["job_id"], original["id"])
            self.assertEqual(remix_details["input"]["stem"], "dry-vocals.wav")
            self.assertEqual(remix_details["processing"]["mix_settings"]["backing_gain_db"], -6)
            self.assertEqual(remix_details["processing"]["pre_swap_pitch"], 3)
            self.assertEqual(remix_details["voices"], [{**details["voices"][0], "mode": "reused"}])
            self.assertEqual(shifts, [3])
            self.assertEqual([call[0] for call in engines.calls], ["separate", "dereverb", "enhance", "restore", "convert"])

            engines.calls.clear()
            engines.available = {sound.pitch_shift.ENGINE, "seed-vc"}
            self.runtime._upload(upload["id"]).unlink()
            changed = await self.runtime.submit_pre_swap_pitch(
                unchanged["id"], -2, {"vocal_gain_db": 2}, "Lower voice"
            )
            changed_result = await self.job_finished(changed["id"], "completed")
            self.assertEqual(changed_result["rerun_from"], "pre_swap_pitch")
            self.assertEqual(changed_result["parent_job_id"], unchanged["id"])
            self.assertEqual(changed_result["song_job_id"], original["id"])
            self.assertEqual(changed_result["pre_swap_pitch"], -2)
            self.assertEqual(changed_result["mix_settings"]["backing_gain_db"], -6)
            self.assertEqual(changed_result["mix_settings"]["vocal_reverb"], "light")
            self.assertEqual(changed_result["mix_settings"]["vocal_gain_db"], 2)
            self.assertEqual(changed_result["render_details"]["source"], details["source"])
            self.assertEqual(changed_result["render_details"]["processing"]["pre_swap_pitch"], -2)
            self.assertEqual(changed_result["render_details"]["voices"], details["voices"])
            self.assertEqual(shifts, [3, -2])
            self.assertEqual([call[0] for call in engines.calls], ["convert"])
            for name in ("backing.wav", "original-vocals.wav", "vocal-stage-restoration.wav"):
                self.assertEqual(self.runtime.asset(changed["id"], name).read_bytes(),
                                 self.runtime.asset(original["id"], name).read_bytes())

            raw = await self.runtime.submit_remix(changed["id"], {}, stem="original-vocals.wav")
            self.assertEqual(raw["render_details"]["voices"], [{"mode": "original"}])
            self.assertNotIn("pre_swap_pitch", raw["render_details"]["processing"])
            self.assertFalse(any(raw["render_details"]["processing"]["vocal_stages"].values()))
            await self.job_finished(raw["id"], "completed")
            with self.assertRaisesRegex(ValueError, "Choose a completed voice replacement"):
                await self.runtime.submit_pre_swap_pitch(raw["id"], 2, {})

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
            note(target, sound._frames(source) / sound.RATE, 430, amplitude=32000, starts_at=.05)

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
        expected_phases = ("Separating vocals", "Measuring separated vocal", "High-pass filter",
                           "Restoring guide", "Preparing guide dynamics", "Converting the vocal",
                           "Finishing the vocal", "Mixing")
        stages = [phases.index(phase) for phase in expected_phases]
        self.assertEqual(stages, sorted(stages))
        names = {"mix.wav", "vocals.wav", "backing.wav", "original-vocals.wav", *DEFAULT_PREVIEWS, *CONVERSION_PREVIEWS}
        self.assertEqual({part["name"] for part in state["artifacts"]}, names)
        paths = {name: self.runtime.asset(job["id"], name) for name in names}
        for name in paths:
            self.assertEqual(self.runtime.waveform(job['id'], name)['duration'], frames / rate)

        guide_name, guide = self.runtime.engines.converted_guide
        self.assertEqual(guide_name, "swap-guide.wav")
        self.assertEqual(self.runtime.engines.calls[-4:-1],
                         [("dereverb", "vocal-stage-high-pass.wav"), ("enhance", "vocal-stage-dereverb.wav"),
                          ("restore", "mossformer-sr", "vocal-stage-low-pass.wav")])
        levels = state["vocal_levels"]
        self.assertEqual(levels["separated"], self.runtime._vocal_levels(paths["original-vocals.wav"], Event()))
        self.assertEqual(levels["target_lufs"], levels["separated"]["lufs"])
        self.assertLessEqual(levels["pre_swap"]["true_peak_dbtp"], levels["peak_ceiling_dbtp"])
        self.assertLessEqual(levels["pre_swap_thresholds"]["limiter_dbtp"], levels["peak_ceiling_dbtp"])
        self.assertLess(levels["pre_swap_thresholds"]["phrase_compressor_dbfs"],
                        levels["pre_swap_thresholds"]["peak_compressor_dbfs"])
        self.assertLessEqual(levels["finished"]["true_peak_dbtp"], levels["peak_ceiling_dbtp"])
        with sf.SoundFile(BytesIO(guide)) as cleaned, sf.SoundFile(paths["original-vocals.wav"]) as raw:
            self.assertEqual(cleaned.frames, frames)
            clean_hum = abs(np.fft.rfft(cleaned.read(dtype="float32")[:, 0])[30])
            original_hum = abs(np.fft.rfft(raw.read(dtype="float32")[:, 0])[30])
            self.assertLess(clean_hum, .10 * original_hum)
        np.testing.assert_array_equal(sf.read(paths["backing.wav"], dtype="int32")[0],
                                      sf.read(original_song, dtype="int32")[0])
        shaped = sf.read(paths["vocals.wav"], dtype="float32")[0] * 32768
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
        self.assertEqual({item["name"] for item in assets},
                         {"mix.wav", "vocals.wav", "backing.wav", "guide.wav", "dry-vocals.wav"})
        for item in assets:
            self.assertEqual(sound._frames(self.runtime.asset(generated["id"], item["name"])), 11 * sound.RATE)
        guide = note(self.temp / "guide.wav", .5)
        ref = note(self.temp / "ref.wav", .5, 220)
        upload = await asyncio.to_thread(self.runtime.import_upload, guide, "guide.wav")
        converted = await self.runtime.submit({"kind": "vocals", "voice": "profile", "source_id": upload["id"],
                                               "rights_confirmed": True}, ref)
        self.assertEqual([item["name"] for item in (
            await self.job_finished(converted["id"], "completed"))["artifacts"]],
                         ["vocals.wav", "vocal-stage-input.wav", *DEFAULT_PREVIEWS, *CONVERSION_PREVIEWS])
        self.assertEqual(sound._frames(self.runtime.asset(converted["id"], "vocals.wav")), 24000)
        self.assertEqual(self.runtime.engines.calls[-1], ("convert", True, ref.read_bytes()))
        solo = await self.runtime.submit_remix(converted["id"], {"vocal_gain_db": -10, "vocal_reverb": "light"})
        solo_result = await self.job_finished(solo["id"], "completed")
        self.assertEqual({part["name"] for part in solo_result["artifacts"]}, {"vocals.wav", "dry-vocals.wav"})
        self.assertEqual(sound._frames(self.runtime.asset(solo["id"], "vocals.wav")), 24000)
        generated_with_voice = await self.runtime.submit(
            {"kind": "vocals", "voice": "profile", "lyrics": "Sing clearly.", "rights_confirmed": True}, ref)
        artifacts = (await self.job_finished(generated_with_voice["id"], "completed"))["artifacts"]
        self.assertEqual({item["name"] for item in artifacts},
                         {"mix.wav", "vocals.wav", "backing.wav", "guide.wav", "original-vocals.wav",
                          *DEFAULT_PREVIEWS, *CONVERSION_PREVIEWS})

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_music_does_not_publish_a_truncated_render_or_a_silent_preview(self):
        spec = {"kind": "music", "prompt": "Acoustic", "duration": 10}
        with self.assertRaisesRegex(ValueError, "Add words to sing"):
            await self.runtime.submit({**spec, "lyrics": "[Verse]\n[Instrumental]"})
        with self.assertRaisesRegex(ValueError, "Enter a musical prompt"):
            await self.runtime.submit({**spec, "instrumental": True, "prompt": "", "lyrics": "Ignored words"})

        for duration, start, expected in ((2, 0, "stopped before the requested length"),
                                          (11, 10.25, "silent or distorted music")):
            with self.subTest(duration=duration), patch.object(
                    self.runtime.engines, "music",
                    side_effect=lambda _spec, target, *_: note(target, duration, starts_at=start)):
                job = await self.runtime.submit(spec)
                state = await self.job_finished(job["id"], "failed")
                self.assertIn(expected, state["message"])
                self.assertEqual(state.get("artifacts") or [], [])
                self.assertFalse(state.get("resume_stage"))

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_music_export_preserves_complete_audio_and_fades_before_padding_only_a_short_tail(self):
        import numpy as np

        spec = {"kind": "music", "prompt": "Acoustic", "duration": 10}
        exact = note(self.temp / "exact.wav", 10)
        with patch.object(self.runtime.engines, "music", side_effect=lambda _spec, target, *_: shutil.copyfile(exact, target)):
            job = await self.runtime.submit(spec)
            await self.job_finished(job["id"], "completed")
            self.assertEqual(self.runtime.asset(job["id"], "mix.wav").read_bytes(), exact.read_bytes())

        shorter = note(self.temp / "shorter.wav", 9.8)
        with patch.object(self.runtime.engines, "music", side_effect=lambda _spec, target, *_: shutil.copyfile(shorter, target)):
            job = await self.runtime.submit(spec)
            await self.job_finished(job["id"], "completed")
        with sf.SoundFile(self.runtime.asset(job["id"], "mix.wav")) as mix:
            self.assertEqual(mix.frames, 10 * sound.RATE)
            mix.seek(round(9.75 * sound.RATE))
            samples = mix.read(round(.25 * sound.RATE)) * 32768
        end = sound.RATE // 20
        self.assertGreater(np.abs(samples[:240]).max(), 1000)
        self.assertLess(np.abs(samples[end - 24:end]).max(), 500)
        self.assertFalse(samples[end:].any())

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_split_jobs_use_mono_for_analysis_and_keep_stereo_outputs(self):
        source = note(self.temp / "duet.wav", 1, 300)
        upload = await asyncio.to_thread(self.runtime.import_upload, source, "duet.wav")
        engines = self.runtime.engines
        engines.available = {"singer-split"}
        def analyze(mono, _target, options, _report, _stop):
            self.assertEqual(options["clustering"], "hierarchical")
            with wave.open(str(mono), "rb") as wav:
                self.assertEqual((wav.getframerate(), wav.getnchannels()), (16000, 1))
            return [(0.05, 0.45, "a"), (0.4, 0.85, "b")]

        disabled = {key: False for key in ("low_pass", "high_pass", "dereverb", "denoise", "restore")}
        base = {"kind": "split", "source_id": upload["id"], "rights_confirmed": True, "vocal_stages": disabled}
        with self.assertRaisesRegex(ValueError, "required audio tools"):
            await self.runtime.submit(base)
        with patch.object(engines, "analyze_singers", side_effect=analyze, create=True):
            for isolated in (True, False):
                if not isolated:
                    engines.available.add(sound.SEPARATION_ENGINE)
                job = await self.runtime.submit({**base, "singer_split": {"singers": 2, "isolated": isolated}})
                row = await self.job_finished(job["id"], "completed")
                names = [part["name"] for part in row["artifacts"]]
                extras = ["vocal-stage-input.wav"] if isolated else ["original-vocals.wav", "backing.wav"]
                self.assertEqual(names, ["singer-01.wav", "singer-02.wav", "singers-shared.wav", *extras])
                self.assertEqual(row["singer_analysis"]["overlap"], {"sections": 1, "seconds": .05})
                self.assertEqual(row["singer_analysis"]["exported_singers"], 2)
                for name in names:
                    with sf.SoundFile(self.runtime.asset(job["id"], name)) as wav:
                        self.assertEqual((wav.frames, wav.channels), (sound.RATE, 2))


    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_split_replacement_automatically_measures_unprocessed_assigned_turns(self):
        from backend import vocal_gain

        source = note(self.temp / "duet.wav", 1, amplitude=8000)
        take = note(self.temp / "take.wav", 1, frequency=430)
        upload = await asyncio.to_thread(self.runtime.import_upload, source, "duet.wav")
        stages = {key: key == "denoise" for key in ("low_pass", "high_pass", "dereverb", "denoise", "restore")}
        engines = self.runtime.engines

        def cleanup(_source, target, _report, _stop):
            note(target, 1, amplitude=3000)

        with (patch.object(engines, "analyze_singers", return_value=[(.25, .75, "singer")], create=True),
              patch.object(engines, "enhance_vocal", side_effect=cleanup)):
            split = await self.runtime.submit({"kind": "split", "source_id": upload["id"], "rights_confirmed": True,
                                               "vocal_stages": stages, "singer_split": {"isolated": True}})
            await self.job_finished(split["id"], "completed")

        analyze = vocal_gain.analyze_vocal_gain
        gain_settings = {"auto_gain": True, "auto_gain_mode": "automatic", "gain_rider": True,
                         "gain_rider_mode": "automatic", "dynamics": False}

        def verify(app, guide, frames, stop, **settings):
            length = sound.RATE // 4
            with wave.open(str(guide)) as wav, wave.open(str(source)) as wav_source:
                wav_source.setpos(length)
                self.assertFalse(any(wav.readframes(length)))
                self.assertEqual(wav.readframes(length * 2), wav_source.readframes(length * 2))
                self.assertFalse(any(wav.readframes(length)))
            return analyze(app, guide, frames, stop, **settings)

        with patch.object(vocal_gain, "analyze_vocal_gain", side_effect=verify) as measured:
            render = await self.runtime.submit_singer_replacement(split["id"], {"singer-01.wav": take},
                                                                 processing_settings=gain_settings)
            completed = await self.job_finished(render["id"], "completed")
        self.assertEqual(measured.call_count, 1)
        self.assertEqual(completed["assignment"]["vocal_processing"]["gain_rider_mode"], "automatic")

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_pitch_preview_uses_a_finished_singer_and_keeps_its_duration(self):
        source = note(self.temp / "duet.wav", 1, 196)
        reference = note(self.temp / "higher.wav", 1, 247)
        upload = await asyncio.to_thread(self.runtime.import_upload, source, "duet.wav")
        engines = self.runtime.engines

        def detect(*_):
            return [(0.1, 0.9, "singer")]

        def shift(guide, take, output, settings, report, stop):
            self.assertEqual(settings["mode"], "match")
            self.assertEqual(sound._frames(take), sound.RATE)
            shutil.copyfile(guide, output)
            return {"semitones": 4.0, "source_hz": 196, "reference_hz": 247}

        stages = dict.fromkeys(("low_pass", "high_pass", "dereverb", "denoise", "restore"), False)
        with patch.object(engines, "analyze_singers", side_effect=detect, create=True):
            split = await self.runtime.submit({"kind": "split", "source_id": upload["id"], "rights_confirmed": True,
                                               "singer_split": {"isolated": True}, "vocal_stages": stages})
            await self.job_finished(split["id"], "completed")
        with self.assertRaisesRegex(ValueError, "individual singer"):
            await self.runtime.submit_pitch(split["id"], "backing.wav", {"mode": "manual"})
        with patch.object(engines, "shift_pitch", side_effect=shift, create=True):
            job = await self.runtime.submit_pitch(split["id"], "singer-01.wav", {"mode": "match"}, reference)
            row = await self.job_finished(job["id"], "completed")
        self.assertEqual(row["pitch_result"]["semitones"], 4.0)
        self.assertEqual([part["name"] for part in row["artifacts"]], ["pitch-adjusted.wav"])
        self.assertEqual(sound._frames(self.runtime.asset(job["id"], "pitch-adjusted.wav")), sound.RATE)

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_pitch_can_match_a_saved_vocal_and_retry_without_its_source_render(self):
        import soundfile as sf

        source = note(self.temp / "guide.wav", 1, 196)
        reference = note(self.temp / "higher.wav", .5, 247)

        def publish(work, report, stop):
            shutil.copyfile(source, work / "out/vocals.wav")
            shutil.copyfile(source, work / "out/backing.wav")
            audio, rate = sf.read(reference)
            sf.write(work / "out/vocal-stage-converted.flac", audio, rate)
            return ["vocals.wav", "backing.wav", "vocal-stage-converted.flac"]

        result = self.runtime._enqueue("replace", publish)
        identifier = result["id"]
        await self.job_finished(identifier, "completed")
        with self.assertRaisesRegex(ValueError, "different vocal"):
            await self.runtime.submit_pitch(identifier, "vocals.wav", {"mode": "match"},
                                            reference_result={"job_id": identifier, "name": "vocals.wav"})
        with self.assertRaisesRegex(ValueError, "isolated vocal"):
            await self.runtime.submit_pitch(identifier, "vocals.wav", {"mode": "match"},
                                            reference_result={"job_id": identifier, "name": "backing.wav"})

        def shift(guide, take, output, settings, report, stop):
            self.assertEqual(sound._frames(take), sound.RATE // 2)
            shutil.copyfile(guide, output)
            return {"semitones": 4.0}

        name = "vocal-stage-converted.flac"
        with patch.object(self.runtime.engines, "shift_pitch", side_effect=shift, create=True) as converted:
            job = await self.runtime.submit_pitch(identifier, "vocals.wav", {"mode": "match"},
                                                  reference_result={"job_id": identifier, "name": name})
            row = await self.job_finished(job["id"], "completed")
            self.assertEqual(row["assignment"]["source"]["name"], name)
            self.assertEqual(row["assignment"]["source"]["job_id"], identifier)
            self.runtime.asset(identifier, name).unlink()
            retry = await self.runtime.recover_job(job["id"], False)
            await self.job_finished(retry["id"], "completed")
            self.assertEqual(converted.call_count, 2)

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_whole_pitch_result_can_be_mixed_with_its_original_backing(self):
        source = note(self.temp / "whole-vocal.wav", 1, 260)
        backing = note(self.temp / "instrumental.wav", 1, 370)
        settings = sound._mix_settings({"vocal_eq_compression": "light", "vocal_reverb": "spacy"})

        def publish(work, report, stop):
            shutil.copyfile(source, work / "out/vocals.wav")
            shutil.copyfile(backing, work / "out/backing.wav")
            shutil.copyfile(source, work / "out/replacement-singer-01.wav")
            return ["vocals.wav", "backing.wav", "replacement-singer-01.wav"]

        song = self.runtime._enqueue("replace", publish, mix_settings=settings)
        await self.job_finished(song["id"], "completed")

        def shift(guide, take, output, settings, report, stop):
            shutil.copyfile(guide, output)
            return {"semitones": 2.0}

        with patch.object(self.runtime.engines, "shift_pitch", side_effect=shift, create=True):
            solo = await self.runtime.submit_pitch(song["id"], "replacement-singer-01.wav", {"semitones": 2})
            edited = await self.runtime.submit_pitch(song["id"], "vocals.wav", {"semitones": 2})
            await self.job_finished(solo["id"], "completed")
            await self.job_finished(edited["id"], "completed")
        with self.assertRaisesRegex(ValueError, "whole vocal track"):
            await self.runtime.submit_remix(solo["id"], settings, "pitch-adjusted.wav")
        remix = await self.runtime.submit_remix(edited["id"], {**settings, "backing_gain_db": -7.0}, "pitch-adjusted.wav")
        row = await self.job_finished(remix["id"], "completed")
        self.assertEqual(row["assignment"]["source_job"], edited["id"])
        self.assertEqual(self.runtime.asset(remix["id"], "backing.wav").read_bytes(), backing.read_bytes())
        self.assertEqual(self.runtime.asset(remix["id"], "vocals.wav").read_bytes(),
                         self.runtime.asset(edited["id"], "pitch-adjusted.wav").read_bytes())

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_split_failure_preserves_stage_and_logs_worker_stderr(self):
        from backend.adapters import _run

        reference = note(self.temp / "vocal.wav", .5)
        upload = await asyncio.to_thread(self.runtime.import_upload, reference, "vocal.wav")

        def restore(engine, source, target, report, stop):
            report("restoration", None, "Original audio was kept in sections without a usable restoration crossover.")
            report("restoration", 50, "Restoring section.")
            _run([sys.executable, "-c", "raise MemoryError('test allocator reason')"],
                 cwd=source.parent, env=os.environ.copy(), stop=stop, label="Private model name")

        stages = dict.fromkeys(("low_pass", "high_pass", "dereverb", "denoise", "restore"), True)
        with (patch.object(self.runtime.engines, "restore_vocal", side_effect=restore),
              self.assertLogs(sound.logger, "ERROR") as private):
            job = await self.runtime.submit({"kind": "split", "source_id": upload["id"],
                                             "rights_confirmed": True, "singer_split": {"isolated": True},
                                             "vocal_stages": stages})
            row = await self.job_finished(job["id"], "failed")
        self.assertEqual(row["failed_stage"], "Restoring guide")
        self.assertEqual(row["failure"], {"reason": "memory", "exit_code": 1})
        self.assertIn("test allocator reason", private.output[0])
        self.assertNotIn("test allocator reason", str(row))
        self.assertEqual([line["phase"] for line in row["stage_log"]],
                         ["Queued", "Starting", "High-pass filter", "Removing stereo reverb",
                          "Reducing vocal noise", "Low-pass filter", "Restoring guide", "Failed"])
        restoration = row["stage_log"][-2]
        self.assertEqual(restoration["issues"], ["restoration_preserved"])
        self.assertLessEqual(restoration["at"], restoration["ended_at"])

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_resolved_youtube_source_survives_retry_from_saved_audio(self):
        source = note(self.temp / "download.wav", 1)
        selection = {"url": "https://www.youtube.com/watch?v=abcdefghijk"}
        info = {"title": "Title at download", "start": 12, "end": 13, "video_duration": 20}
        settings = {"kind": "split", "rights_confirmed": True, "singer_split": {"isolated": True},
                    "vocal_stages": dict.fromkeys(("high_pass", "low_pass", "dereverb", "denoise", "restore"), False)}
        with patch.object(self.runtime.engines, "analyze_singers", return_value=[(0, 1, "a")], create=True):
            queued = await self.runtime.submit(settings, source_loader=lambda *_: (source, info),
                                               youtube_details=selection)
            first = await self.job_finished(queued["id"], "completed")
            recipe = self.runtime._recovery_folder(queued["id"]) / "recipe.json"
            saved = json.loads(recipe.read_text(encoding="utf-8"))
            self.assertEqual(saved["youtube"], selection)
            self.assertEqual(saved["youtube_metadata"], {**info, "duration": 1})
            retry = await self.runtime.recover_job(queued["id"], False)
            self.assertEqual(retry["render_details"]["source"], first["render_details"]["source"])
            repeated = await self.job_finished(retry["id"], "completed")
            self.assertEqual(repeated["render_details"]["source"]["youtube"], {**selection, **info, "duration": 1})

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_prepares_a_download_then_replaces_only_the_chosen_singer(self):
        source = note(self.temp / "song.wav", 1, 300)
        take = note(self.temp / "reference.wav", 1, 420)
        engines = self.runtime.engines

        def loader(directory, report, stop):
            engines.calls.append(("download",))
            return source, {"title": "Polish duet", "start": 9, "end": 10, "video_duration": 30,
                            "private_path": str(source)}

        def analyze(mono, _target, options, _report, _stop):
            engines.calls.append(("split",))
            return [(0, 0.45, "a"), (0.5, 0.9, "b")]

        with patch.object(engines, "analyze_singers", side_effect=analyze, create=True):
            youtube = {"url": "https://www.youtube.com/watch?v=abcdefghijk"}
            job = await self.runtime.submit({"kind": "split", "rights_confirmed": True}, source_loader=loader,
                                            youtube_details=youtube)
            self.assertEqual(job["render_details"]["source"], {"type": "youtube", "youtube": youtube})
            split = await self.job_finished(job["id"], "completed")
        origin = split["render_details"]["source"]
        self.assertEqual(origin["youtube"], {**youtube, "title": "Polish duet", "start": 9, "end": 10,
                                             "video_duration": 30, "duration": 1.0})
        self.assertEqual([part["name"] for part in split["artifacts"]][-5:], DEFAULT_PREVIEWS)
        self.assertEqual([item[0] for item in engines.calls],
                         ["download", "separate", "dereverb", "enhance", "restore", "split"])

        def shift(guide, target_take, output, settings, report, stop):
            self.assertEqual(settings["mode"], "match")
            self.assertEqual(sound._frames(target_take), sound.RATE)
            shutil.copyfile(guide, output)
            engines.calls.append(("shift",))
            return {"semitones": 2.0}

        with patch.object(engines, "shift_pitch", side_effect=shift, create=True):
            replaced = await self.runtime.submit_singer_replacement(
                job["id"], {"singer-01.wav": take}, {"singer-01.wav": {"mode": "match"}},
                voice_details={"singer-01.wav": {"profile_name": "Singer Ada", "recording_label": "Bright"}})
            row = await self.job_finished(replaced["id"], "completed")
        self.assertEqual([item[0] for item in engines.calls][-2:], ["shift", "convert"])
        row = await self.job_finished(replaced["id"], "completed")
        self.assertEqual([part["name"] for part in row["artifacts"]],
                         ["vocals.wav", "mix.wav", "backing.wav", "prepared-singer-01.flac", "pitched-singer-01.flac",
                          "converted-singer-01.flac", "replacement-singer-01.wav", "dry-vocals.wav"])
        self.assertEqual((row["parent_job_id"], row["song_job_id"]), (job["id"], job["id"]))
        preview = self.runtime.waveform(row["id"], "pitched-singer-01.flac")
        self.assertEqual(preview["duration"], 1)
        self.assertEqual(len(preview["peaks"]), 768)
        self.assertTrue(any(low < 0 < high for low, high in preview["peaks"]))
        with self.assertRaises(FileNotFoundError):
            self.runtime.waveform(job["id"], "pitched-singer-01.flac")
        self.assertEqual([item[0] for item in engines.calls].count("convert"), 1)
        replacement = self.runtime.asset(replaced["id"], "replacement-singer-01.wav")
        with sf.SoundFile(replacement) as wav:
            self.assertTrue(wav.read(sound.RATE // 5).any())
            wav.seek(sound.RATE // 2)
            self.assertFalse(wav.read(sound.RATE // 2).any())
        with sf.SoundFile(self.runtime.asset(replaced["id"], "vocals.wav")) as wav:
            self.assertEqual(wav.frames, sound.RATE)
            wav.seek(3 * sound.RATE // 4)
            self.assertTrue(wav.read(1000).any())

        before = [call[0] for call in engines.calls].count("convert")
        next_version = await self.runtime.submit_singer_replacement(
            split["id"], {"singer-02.wav": take}, base_version_id=replaced["id"],
            voice_details={"singer-02.wav": {"profile_name": "Singer Ola", "recording_label": "Low"}},
        )
        edited = await self.job_finished(next_version["id"], "completed")
        reused = self.runtime.asset(edited["id"], "replacement-singer-01.wav")
        self.assertEqual(reused.read_bytes(), replacement.read_bytes())
        self.assertEqual([call[0] for call in engines.calls].count("convert"), before + 1)
        self.assertEqual(edited["parent_job_id"], replaced["id"])
        self.assertEqual(edited["assignment"]["reused_stems"], ["singer-01.wav"])
        self.assertEqual(edited["assignment"]["base_version_id"], replaced["id"])
        self.assertEqual(edited["render_details"]["source"], origin)
        self.assertEqual(edited["render_details"]["processing"]["vocal_restoration"], sound.DEFAULT_RESTORATION)
        voices = {voice["stem"]: voice for voice in edited["render_details"]["voices"]}
        first, second = (voices[stem] for stem in ("singer-01.wav", "singer-02.wav"))
        self.assertEqual(voices["singers-shared.wav"]["mode"], "original")
        self.assertEqual((first["mode"], first["reference"]["profile_name"]), ("reused", "Singer Ada"))
        self.assertEqual(first["pitch"]["mode"], "match")
        self.assertEqual((second["mode"], second["reference"]["profile_name"]), ("replaced", "Singer Ola"))
        retry = await self.runtime.recover_job(edited["id"], False)
        repeated = await self.job_finished(retry["id"], "completed")
        self.assertEqual(repeated["assignment"], edited["assignment"])
        self.assertEqual(repeated["render_details"]["source"], origin)
        self.assertEqual(repeated["render_details"]["voices"], edited["render_details"]["voices"])
        self.assertEqual(self.runtime.asset(repeated["id"], "replacement-singer-01.wav").read_bytes(),
                         replacement.read_bytes())
        with self.assertRaisesRegex(ValueError, "completed vocal replacement"):
            await self.runtime.submit_singer_replacement(split["id"], {"singer-02.wav": take},
                                                         base_version_id=split["id"])


    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_reuses_pitch_adjusted_shared_vocals_and_reruns_from_checkpoints(self):
        source = note(self.temp / "song.wav", 1, 300)
        take = note(self.temp / "reference.wav", 1, 420)
        uploaded = await asyncio.to_thread(self.runtime.import_upload, source, "song.wav")
        engines = self.runtime.engines

        def analyze(mono, target, options, report, stop):
            engines.calls.append(("analysis", options["min_turn"]))
            return []

        def shift(guide, target, output, settings, report, stop):
            note(output, 1, 560)
            return {"semitones": 3}

        def prepare(guide, output, *args):
            shutil.copyfile(guide, output)

        with patch.object(engines, "analyze_singers", side_effect=analyze, create=True):
            queued = await self.runtime.submit({"kind": "split", "source_id": uploaded["id"], "rights_confirmed": True})
            split = await self.job_finished(queued["id"], "completed")
            self.assertIn("singers-shared.wav", {part["name"] for part in split["artifacts"]})
            engines.calls.clear()
            rerun = await self.runtime.rerun_split(split["id"], "analysis", {"min_turn": .05},
                                                   version_name="Short lines")
            self.assertEqual(rerun["version_name"], "Short lines")
            self.runtime.rename_version(rerun["id"], "  Keep   the ad-libs  ")
            analyzed = await self.job_finished(rerun["id"], "completed")
            self.assertEqual(analyzed["version_name"], "Keep the ad-libs")
            self.assertEqual(engines.calls, [("analysis", .05)])
            self.assertEqual(analyzed["song_job_id"], split["id"])
            engines.calls.clear()
            rerun = await self.runtime.rerun_split(analyzed["id"], "restoration", {}, "apollo")
            restored = await self.job_finished(rerun["id"], "completed")
            self.assertEqual(engines.calls, [("restore", "apollo", "vocal-stage-low-pass.wav"), ("analysis", .05)])
            self.assertEqual(restored["parent_job_id"], analyzed["id"])
            self.assertEqual(restored["song_job_id"], split["id"])
            engines.calls.clear()
            rerun = await self.runtime.rerun_split(restored["id"], "restoration", {})
            disabled = await self.job_finished(rerun["id"], "completed")
            self.assertFalse(disabled["vocal_stages"]["restore"])
            self.assertNotIn("vocal-stage-restoration.wav", {part["name"] for part in disabled["artifacts"]})
            self.assertEqual(engines.calls, [("analysis", .05)])

        with patch.object(engines, "shift_pitch", side_effect=shift, create=True):
            queued = await self.runtime.submit_pitch(restored["id"], "singers-shared.wav", {"semitones": 3})
            pitch = await self.job_finished(queued["id"], "completed")
        self.assertEqual(pitch["pitch_origin"], {"split_id": restored["id"], "stem": "singers-shared.wav"})
        assignment = {"singers-shared.wav": take}
        pitch_source = {"singers-shared.wav": pitch["id"]}
        with self.assertRaisesRegex(ValueError, "exact vocal track"):
            await self.runtime.submit_singer_replacement(split["id"], assignment, pitch_sources=pitch_source)
        with patch.object(self.runtime, "prepare_vocal_processing", side_effect=prepare):
            queued = await self.runtime.submit_singer_replacement(restored["id"], assignment, pitch_sources=pitch_source)
            replacement = await self.job_finished(queued["id"], "completed")
        self.assertEqual(self.runtime.engines.converted_guide[1],
                         self.runtime.asset(pitch["id"], "pitch-adjusted.wav").read_bytes())
        self.assertIn("replacement-singers-shared.wav", {item["name"] for item in replacement["artifacts"]})
        versions = self.runtime.versions(restored["id"])
        self.assertEqual([item["id"] for item in versions],
                         [split["id"], analyzed["id"], restored["id"], disabled["id"], pitch["id"], replacement["id"]])
        self.runtime.rename_version(analyzed["id"], "")
        self.assertEqual(self.runtime.versions(split["id"])[1]["version_name"], "")

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_resume_reuses_saved_vocal_and_retry_repeats_preparation(self):
        source = note(self.temp / "source.wav", 1)
        take = note(self.temp / "take.wav", 1, 420)
        upload = await asyncio.to_thread(self.runtime.import_upload, source, "source.wav")
        engines = self.runtime.engines
        with patch.object(engines, "analyze_singers", return_value=[(0, 1, "a")], create=True):
            split = await self.runtime.submit({"kind": "split", "source_id": upload["id"], "rights_confirmed": True,
                                               "singer_split": {"isolated": True}})
            await self.job_finished(split["id"], "completed")
        prepare = self.runtime.prepare_vocal_processing
        with patch.object(self.runtime, "prepare_vocal_processing", wraps=prepare) as preparation:
            with patch.object(engines, "convert", side_effect=TimeoutError("conversion stalled")):
                job = await self.runtime.submit_singer_replacement(
                    split["id"], {"singer-01.wav": take},
                    voice_details={"singer-01.wav": {"profile_name": "Main artist", "recording_label": "Take A"}},
                )
                failed = await self.job_finished(job["id"], "failed")
            self.assertEqual(failed["resume_stage"], "prepared")
            self.assertTrue(failed["retry_available"])
            resumed = await self.runtime.recover_job(job["id"], True)
            completed = await self.job_finished(resumed["id"], "completed")
            self.assertEqual(completed["parent_job_id"], job["id"])
            self.assertEqual(completed["recovery_action"], "resume")
            self.assertEqual(preparation.call_count, 1)
            restarted = await self.runtime.recover_job(job["id"], False)
            completed = await self.job_finished(restarted["id"], "completed")
            self.assertEqual(completed["recovery_action"], "retry")
            self.assertEqual(preparation.call_count, 2)
            await self.runtime.queue.join()
            self.assertTrue(completed["retry_available"])
            self.assertEqual(completed["assignment"]["assignments"][0]["voice_reference"]["recording_label"], "Take A")
            self.assertNotIn(str(self.temp), str(completed["assignment"]))
            take.unlink()
            redone = await self.runtime.recover_job(completed["id"], False)
            result = await self.job_finished(redone["id"], "completed")
            self.assertEqual(result["assignment"], completed["assignment"])
            self.assertEqual(result["parent_job_id"], completed["id"])

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_resume_skips_an_already_converted_singer_section(self):
        source = note(self.temp / "long.wav", 34)
        take = note(self.temp / "take.wav", 1, 420)
        upload = await asyncio.to_thread(self.runtime.import_upload, source, "long.wav")
        engines = self.runtime.engines
        stages = dict.fromkeys(("low_pass", "high_pass", "dereverb", "denoise", "restore"), False)
        with patch.object(engines, "analyze_singers", return_value=[(1, 3, "a"), (21, 24, "a")], create=True):
            split = await self.runtime.submit({"kind": "split", "source_id": upload["id"], "rights_confirmed": True,
                                               "singer_split": {"isolated": True}, "vocal_stages": stages})
            await self.job_finished(split["id"], "completed")
        calls = []

        def convert(guide, _reference, target, _spec, _report, _stop):
            calls.append(guide.name)
            if calls == ["guide-part-01.wav", "guide-part-02.wav"]:
                raise TimeoutError("conversion interrupted")
            shutil.copyfile(guide, target)

        with patch.object(engines, "convert", side_effect=convert):
            job = await self.runtime.submit_singer_replacement(split["id"], {"singer-01.wav": take})
            failed = await self.job_finished(job["id"], "failed")
            self.assertEqual(failed["resume_stage"], "section")
            resumed = await self.runtime.recover_job(job["id"], True)
            result = await self.job_finished(resumed["id"], "completed")
        self.assertEqual(calls, ["guide-part-01.wav", "guide-part-02.wav", "guide-part-02.wav"])
        self.assertEqual(self.runtime.waveform(result["id"], "replacement-singer-01.wav")["duration"], 34)

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_single_track_resume_reuses_completed_vocal_sections(self):
        source = note(self.temp / "single.wav", 35)
        take = note(self.temp / "take.wav", 1, 420)
        upload = await asyncio.to_thread(self.runtime.import_upload, source, "single.wav")
        stages = dict.fromkeys(("low_pass", "high_pass", "dereverb", "denoise", "restore"), False)
        calls = []

        def convert(guide, _take, output, _spec, _report, _stop):
            calls.append(guide.name)
            if len(calls) == 2:
                raise TimeoutError("second section interrupted")
            shutil.copyfile(guide, output)

        with patch.object(self.runtime.engines, "convert", side_effect=convert):
            job = await self.runtime.submit({"kind": "vocals", "voice": "profile",
                                             "source_id": upload["id"], "rights_confirmed": True,
                                             "vocal_stages": stages}, take)
            failed = await self.job_finished(job["id"], "failed")
            self.assertEqual(failed["resume_stage"], "section")
            resumed = await self.runtime.recover_job(job["id"], True)
            result = await self.job_finished(resumed["id"], "completed")
        self.assertEqual(calls, ["guide-part-01.wav", "guide-part-02.wav", "guide-part-02.wav"])
        self.assertEqual(self.runtime.waveform(result["id"], "vocals.wav")["duration"], 35)
        with patch.object(self.runtime.engines, "convert", side_effect=convert):
            restarted = await self.runtime.recover_job(job["id"], False, restart_stage=True)
            self.assertEqual(restarted["recovery_action"], "stage")
            self.assertEqual(restarted["resume_stage"], "prepared")
            await self.job_finished(restarted["id"], "completed")
        self.assertEqual(calls[-2:], ["guide-part-01.wav", "guide-part-02.wav"])

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    async def test_skipping_models_runs_only_selected_stage_and_voice_swap(self):
        import numpy as np

        guide = note(self.temp / "high-tone.wav", .5, 21000)
        reference = note(self.temp / "reference.wav", .5, 300)
        upload = await asyncio.to_thread(self.runtime.import_upload, guide, "high-tone.wav")
        self.runtime.engines.available = {"seed-vc"}
        stages = {"high_pass": False, "dereverb": False, "denoise": False, "low_pass": True, "restore": False}
        job = await self.runtime.submit({"kind": "vocals", "voice": "profile", "source_id": upload["id"],
                                         "rights_confirmed": True, "vocal_stages": stages}, reference)
        result = await self.job_finished(job["id"], "completed")
        self.assertEqual(result["vocal_stages"], stages)
        self.assertNotIn("vocal_restoration", result)
        self.assertEqual([item["name"] for item in result["artifacts"]],
                         ["vocals.wav", "vocal-stage-input.wav", "vocal-stage-low-pass.wav", *CONVERSION_PREVIEWS])
        self.assertEqual([call[0] for call in self.runtime.engines.calls], ["convert"])

        def level(filename):
            with sf.SoundFile(self.runtime.asset(job["id"], filename)) as wav:
                self.assertEqual(wav.frames, 24000)
                samples = wav.read(dtype="float64")
                return np.std(samples[500:-500])

        self.assertLess(level("vocal-stage-low-pass.wav"), .10 * level("vocal-stage-input.wav"))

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
            with sf.SoundFile(self.runtime.asset(job["id"], item["name"])) as audio:
                self.assertEqual(audio.frames, 10 * sound.RATE)
                audio.seek(2 * sound.RATE - 500)
                # Inter-sample peak control may leave sub-audible resampling
                # residue just ahead of this exact digital onset.
                preroll = audio.read(500) * 32768
                if item["name"] in {"vocals.wav", "mix.wav"}:
                    self.assertLess(abs(preroll).max(), 12)
                else:
                    self.assertFalse(preroll.any())
                self.assertTrue(audio.read(500).any())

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
