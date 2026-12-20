import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from backend import akustia_runtime as sound
from backend import test_akustia_runtime as fixtures


@unittest.skipUnless(fixtures.FFMPEG, "requires FFmpeg")
class LinkedAudioTests(unittest.IsolatedAsyncioTestCase):
    job_finished = fixtures.RuntimeTests.job_finished

    async def asyncSetUp(self):
        self.workspace = Path(self.enterContext(TemporaryDirectory()))
        self.runtime = sound.Runtime(self.workspace, fixtures.FFMPEG)
        self.runtime.engines = fixtures.TestEngines(self.workspace, fixtures.FFMPEG)

    async def asyncTearDown(self):
        await self.runtime.close()

    async def rendered_audio(self, *, vocal_gain=0, backing_gain=0, amplitude=6000):
        settings = {"vocal_gain_db": vocal_gain, "backing_gain_db": backing_gain}

        def render(work, report, stop):
            out = work / "out"
            vocal = fixtures.note(out / "vocals.wav", 1.2, 340, amplitude=amplitude)
            backing = fixtures.note(out / "backing.wav", 1.2, 462, amplitude=amplitude)
            self.runtime._mix(vocal, backing, 57600, out / "mix.wav", settings, stop)
            samples, rate = sf.read(vocal)
            sf.write(out / "vocal-stage-converted.flac", samples, rate)
            return ["mix.wav", "vocals.wav", "backing.wav", "vocal-stage-converted.flac"]

        job = self.runtime._enqueue("replace", render, version_name="Recorded song", mix_settings=settings)
        return await self.job_finished(job["id"], "completed")

    async def test_saved_mix_and_vocal_reuse_without_upload_or_reseparation(self):
        parent = await self.rendered_audio()
        source = {"job_id": parent["id"], "name": "mix.wav"}
        correction = {"job_id": parent["id"], "name": "vocal-stage-converted.flac"}
        self.runtime.engines.available.discard(sound.SEPARATION_ENGINE)

        picks = self.runtime.video_sources(purpose="vocal")["mixes"]
        self.assertEqual({item["name"] for item in picks}, {"vocals.wav", correction["name"]})
        mix = self.runtime.video_sources("recorded", purpose="mix")["mixes"][0]
        self.assertTrue(mix["hasReusableStems"])

        request = {"kind": "replace", "rights_confirmed": True, "source_result": source,
                   "replacement_result": correction}
        finished = await self.runtime.submit(request)
        result = await self.job_finished(finished["id"], "completed")
        self.assertEqual(result["parent_job_id"], parent["id"])
        self.assertEqual(result["assignment"]["replacement"]["name"], correction["name"])
        self.assertEqual(sound._frames(self.runtime.asset(result["id"], "backing.wav")), 57600)
        self.assertFalse(any(call[0] == "separate" for call in self.runtime.engines.calls))
        # The recipe snapshots the exact sources, even if a parent artifact goes away.
        self.runtime.asset(parent["id"], correction["name"]).unlink()
        self.runtime.asset(parent["id"], "backing.wav").unlink()
        retry = await self.runtime.recover_job(result["id"], resume=False)
        await self.job_finished(retry["id"], "completed")

    async def test_saved_mix_split_keeps_backing_and_isolation_validation(self):
        job = await self.rendered_audio()
        mix = {"job_id": job["id"], "name": "mix.wav"}
        with self.assertRaisesRegex(ValueError, "isolated vocal"):
            self.runtime._immutable_audio_result(mix, vocal=True)
        self.runtime.engines.available.discard(sound.SEPARATION_ENGINE)
        stages = dict.fromkeys(("low_pass", "high_pass", "dereverb", "denoise", "restore"), False)
        with patch.object(self.runtime.engines, "analyze_singers", return_value=[(.1, .8, "a")], create=True):
            split = await self.runtime.submit({"kind": "split", "source_result": mix, "rights_confirmed": True,
                                               "vocal_stages": stages})
            result = await self.job_finished(split["id"], "completed")
        self.assertIn("backing.wav", {part["name"] for part in result["artifacts"]})
        self.assertEqual(result["assignment"]["source"]["name"], "mix.wav")
        self.assertFalse(any(call[0] == "separate" for call in self.runtime.engines.calls))

    async def test_selected_mix_handoff_preserves_verified_stem_gains(self):
        parent = await self.rendered_audio(vocal_gain=6, backing_gain=-6)
        original = self.runtime.asset(parent["id"], "mix.wav")
        selection = {"job_id": parent["id"], "name": "mix.wav"}
        stems = self.runtime._linked_mix_stems(selection, original)
        recovery = self.workspace / "snapshot"
        recovery.mkdir()
        vocal, backing = self.runtime._save_linked_stems(recovery, stems, original)
        np.testing.assert_allclose(sf.read(original)[0], sf.read(vocal)[0] + sf.read(backing)[0], atol=3e-7)
        self.assertEqual(self.runtime._linked_mix_stems(selection, original, recovery)[2], (0., 0.))

    async def test_limited_mix_is_not_presented_as_exact_reusable_stems(self):
        parent = await self.rendered_audio(vocal_gain=6, backing_gain=6, amplitude=16000)
        selection = {"job_id": parent["id"], "name": "mix.wav"}
        self.assertIsNone(self.runtime._linked_mix_stems(selection, self.runtime.asset(parent["id"], "mix.wav")))

    async def test_vocal_finishing_reuses_exact_audio_only(self):
        recovery = self.workspace / "checkpoint"
        render = self.workspace / "render"
        recovery.mkdir()
        (render / "out").mkdir(parents=True)
        dry = fixtures.note(self.workspace / "guide.wav", 1)
        settings = sound._mix_settings({})
        stop = Event()

        def finish():
            self.runtime._finish_mix_vocal(dry, 48000, render, recovery, settings, lambda *_a, **_k: None, stop)
            return (render / "out" / "vocals.wav").read_bytes()

        with patch.object(self.runtime, "finish_converted_vocal", wraps=self.runtime.finish_converted_vocal) as worker:
            original = await asyncio.to_thread(finish)
            self.assertEqual(await asyncio.to_thread(finish), original)
            self.assertEqual(worker.call_count, 1)
            fixtures.note(dry, 1, 440)
            changed = await asyncio.to_thread(finish)
            self.assertNotEqual(changed, original)
            self.assertEqual(worker.call_count, 2)
            # Replace the cached output with audio of the same length.
            replacement = fixtures.note(self.workspace / "wrong.wav", 1, 610, amplitude=1000)
            replacement.replace(recovery / "mix-finished-vocals.wav")
            self.assertEqual(await asyncio.to_thread(finish), changed)
            self.assertEqual(worker.call_count, 3)

    async def test_opt_in_echo_stage_keeps_the_input_without_a_stable_echo(self):
        directory = self.workspace / "echo"
        directory.mkdir()
        source = fixtures.note(self.workspace / "clean.wav", 1)
        report = lambda *_a, **_k: None
        stages, restoration = self.runtime._preparation_settings({"vocal_stages": {
            "echo": True, "high_pass": False, "dereverb": False, "denoise": False, "low_pass": False, "restore": False,
        }})
        previews = []
        result = await asyncio.to_thread(self.runtime._prepare_stages, source, directory, 48000, stages, restoration,
                                         8, 60, report, Event(), previews)
        self.assertEqual(previews, ["vocal-stage-echo.wav"])
        self.assertEqual(source.read_bytes(), result.read_bytes())

    async def test_accent_verification_flags_missing_words_for_comparison(self):
        original, output = (fixtures.note(self.workspace / f"{name}.wav", 1) for name in ("source", "output"))

        def recognize(path, _folder, _duration, _report, _stop):
            words = ["jeden", "dwa", "trzy", "cztery"] if path == original else ["jeden", "dwa"]
            return {"cues": [{"words": [{"text": word, "probability": .9, "start": index / 5, "end": (index + 1) / 5}
                                        for index, word in enumerate(words)]}]}

        self.runtime.lyric_recognizer = lambda _language: (recognize, "sample-local")
        receipt = await asyncio.to_thread(self.runtime._check_accent_words, original, output, self.workspace, Event())
        self.assertEqual(receipt["status"], "review")
        self.assertEqual(receipt["word_retention"], .5)

    async def test_accompaniment_reuses_saved_input_vocal_and_keeps_generated_backing(self):
        parent = await self.rendered_audio()

        def instrumental(source, target, recipe, work, report, stop):
            self.assertEqual(source.read_bytes(), self.runtime.asset(parent["id"], "vocals.wav").read_bytes())
            fixtures.note(target, recipe["duration"], 240)
            return {}

        with patch.object(self.runtime.engines, "transform_music", side_effect=instrumental, create=True):
            result = await self.runtime.submit_transform(
                "vocal2bgm", [{"job_id": parent["id"], "name": "mix.wav"}],
                {"prompt": "Slow piano", "extract_vocals": True, "output_mode": "mix", "bpm": 100, "keyscale": "C major"})
            finished = await self.job_finished(result["id"], "completed")
        self.assertEqual(finished["parent_job_id"], parent["id"])
        self.assertEqual({part["name"] for part in finished["artifacts"]}, {"mix.wav", "vocals.wav", "backing.wav"})
        self.assertEqual(sum(call[0] == "separate" for call in self.runtime.engines.calls), 1)

    async def test_accompaniment_stages_run_only_when_needed(self):
        parent = await self.rendered_audio()
        vocal = self.runtime.asset(parent["id"], "vocals.wav")
        self.runtime.engines.available.discard(sound.SEPARATION_ENGINE)
        base = {"prompt": "Slow piano", "output_mode": "mix", "bpm": 100, "keyscale": "C major"}
        stem = {"job_id": parent["id"], "name": "vocals.wav"}
        mix = {"job_id": parent["id"], "name": "mix.wav"}

        def instrumental(source, target, recipe, work, report, stop):
            self.assertEqual(source.read_bytes(), vocal.read_bytes())
            fixtures.note(target, recipe["duration"], 240)
            return {}

        with patch.object(self.runtime.engines, "transform_music", side_effect=instrumental, create=True):
            for source, isolate in ((stem, False), (mix, True)):
                job = await self.runtime.submit_transform("vocal2bgm", [source], {**base, "extract_vocals": isolate})
                result = await self.job_finished(job["id"], "completed")
                self.assertFalse(result["assignment"]["backing_cleanup_applied"])
                self.assertIn("backing.wav", {asset["name"] for asset in result["artifacts"]})
        self.assertFalse(any(call[0] == "separate" for call in self.runtime.engines.calls))
        with self.assertRaisesRegex(ValueError, "Set up"):
            await self.runtime.submit_transform("vocal2bgm", [stem], {
                **base, "extract_vocals": False, "backing_cleanup": "on",
            })

    async def test_create_with_a_saved_reference_uses_selected_profile_defaults(self):
        parent = await self.rendered_audio()
        def select(spec):
            self.assertEqual(spec["music_profile"], "xl-sft")
            return {"profile": "xl-sft", "max_seconds": 240, "steps": 24, "guidance_scale": 3.5}

        with patch.object(self.runtime.engines, "validate_music_profile", side_effect=select, create=True):
            job = await self.runtime.submit({
                "kind": "music", "prompt": "Acoustic fiddle", "duration": 10, "instrumental": True,
                "conditioning": {"inference": {"music_profile": "xl-sft"}, "references": [
                    {"job_id": parent["id"], "name": "backing.wav", "role": "style_reference",
                     "weight": .5},
                ]},
            })
            result = await self.job_finished(job["id"], "completed")
        self.assertEqual(result["transform_details"]["steps"], 24)
        self.assertEqual(result["transform_details"]["guidance_scale"], 3.5)
        self.assertEqual(result["assignment"]["style_references"][0]["job_id"], parent["id"])
