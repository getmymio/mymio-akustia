from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import soundfile as sf

from backend import akustia_runtime as sound
from backend import test_akustia_runtime as fixtures


class TransformEngines(fixtures.TestEngines):
    fail_next_split = False

    def transform_music(self, source, target, recipe, work, report, stop):
        self.calls.append(("transform", recipe["kind"], recipe["seed"]))
        fixtures.note(target, recipe["duration"], 187, amplitude=9000)
        return {"method": "instrumental_guide" if recipe["kind"] == "vocal2bgm" else recipe["kind"],
                "device": "cpu", "seed": recipe["seed"], "steps": recipe.get("steps", 8)}

    def separate(self, source, directory, report, stop):
        if self.fail_next_split:
            self.fail_next_split = False
            raise RuntimeError("The test stopped during separation.")
        return super().separate(source, directory, report, stop)


@unittest.skipUnless(fixtures.FFMPEG, "requires FFmpeg")
class MusicTransformJobsTests(unittest.IsolatedAsyncioTestCase):
    job_finished = fixtures.RuntimeTests.job_finished

    async def asyncSetUp(self):
        self.temp = Path(self.enterContext(TemporaryDirectory()))
        self.runtime = sound.Runtime(self.temp / "data", fixtures.FFMPEG)
        self.runtime.engines = TransformEngines(self.temp, fixtures.FFMPEG)

    async def asyncTearDown(self):
        await self.runtime.close()

    def upload(self, name, pitch):
        path = fixtures.note(self.temp / name, 4, pitch, amplitude=9000)
        return {"upload_id": self.runtime.import_upload(path, name)["id"]}

    async def test_transform_jobs_publish_audio_and_reuse_finished_results(self):
        first, second = self.upload("lead.wav", 300), self.upload("second.wav", 470)
        mashup = await self.runtime.submit_transform("mashup", [first, {**second, "weight": 0.4}],
                                                     {"prompt": "Brushes and strings", "seed": 0})
        mixed = await self.job_finished(mashup["id"], "completed")
        self.assertEqual([audio["name"] for audio in mixed["artifacts"]], ["mix.wav", "mashup-guide.wav"])
        self.assertEqual(mixed["assignment"]["seed"], 0)
        cover = await self.runtime.submit_transform("cover", [{"job_id": mixed["id"], "name": "mix.wav"}],
                                                    {"prompt": "Acoustic guitar"})
        covered = await self.job_finished(cover["id"], "completed")
        self.assertEqual(covered["parent_job_id"], mixed["id"])
        repaint = await self.runtime.submit_transform("repaint", [first],
                                                      {"prompt": "Add hand percussion", "start_time": 1, "end_time": 3})
        edited = await self.job_finished(repaint["id"], "completed")
        before, _ = sf.read(self.runtime.asset(edited["id"], "repaint-original.wav"), dtype="int16")
        after, rate = sf.read(self.runtime.asset(edited["id"], "mix.wav"), dtype="int16")
        self.assertTrue((before[:rate] == after[:rate]).all())
        self.assertTrue((before[3 * rate:] == after[3 * rate:]).all())
        self.assertTrue((before[rate:3 * rate] != after[rate:3 * rate]).any())
        self.assertTrue(self.runtime.waveform(edited["id"], "mix.wav"))

    async def test_backing_resume_reuses_native_audio_and_is_available_to_video(self):
        source = self.upload("acapella.wav", 300)
        self.runtime.engines.fail_next_split = True
        job = await self.runtime.submit_transform("vocal2bgm", [source],
                                                  {"prompt": "Quiet jazz quartet", "output_mode": "backing",
                                                   "extract_vocals": False})
        failed = await self.job_finished(job["id"], "failed")
        self.assertEqual(failed["resume_stage"], "generated")
        self.assertFalse(failed["can_restart_stage"])
        self.runtime._upload(source["upload_id"]).unlink()
        retried = await self.runtime.recover_job(job["id"], resume=True)
        finished = await self.job_finished(retried["id"], "completed")
        self.assertEqual(finished["assignment"]["seed"], failed["assignment"]["seed"])
        self.assertEqual(finished["parent_job_id"], job["id"])
        self.assertEqual(finished["recovery_action"], "resume")
        self.assertEqual([audio["name"] for audio in finished["artifacts"]], ["backing.wav"])
        previous_record = {**failed, "can_restart_stage": True}
        self.runtime._persist(previous_record)
        legacy = await self.runtime.recover_job(job["id"], resume=False, restart_stage=True)
        legacy_finished = await self.job_finished(legacy["id"], "completed")
        self.assertEqual(legacy_finished["recovery_action"], "resume")
        self.assertEqual(sum(call[0] == "transform" for call in self.runtime.engines.calls), 1)
        self.assertTrue(any(mix["jobId"] == retried["id"] and mix["name"] == "backing.wav"
                            for mix in self.runtime.video_sources()["mixes"]))

    async def test_approved_song_expansion_reuses_words_and_tags_only_for_the_original_draft(self):
        controls = {"rewrite_mode": "ace_expand", "musical": {"language": "pl"}}
        draft = "[Verse]\nCichy las"
        expansion = {"caption": "Soft piano", "lyrics": draft + "\nŚpi już świat", "tags": ["folk"],
                     "provider": {"kind": "ace_expand"}}
        accepted = self.runtime.preview_conditioning("music", "Piano", draft, controls, remember=True,
                                                      defaults={"duration_seconds": 10}, rewrite_result=expansion)
        self.assertEqual(accepted["rewrite_state"], "expanded")
        spec = {"kind": "music", "prompt": "Piano", "lyrics": draft, "language": "pl", "duration": 10,
                "conditioning": {**controls, "approved_preview": accepted["preview_id"]}}
        with self.assertRaisesRegex(ValueError, "earlier approval expired or the inputs changed"):
            await self.runtime.submit({**spec, "lyrics": "A different draft"})
        job = await self.runtime.submit(spec, rewrite_result={**expansion, "lyrics": "Ignore this second rewrite"})
        finished = await self.job_finished(job["id"], "completed")
        assignment = finished["assignment"]
        receipt = assignment["conditioning_receipt"]
        self.assertEqual(receipt["original"], {"prompt": "Piano", "lyrics": draft})
        self.assertEqual(receipt["tags"], accepted["tags"])
        self.assertEqual(assignment["lyrics"], expansion["lyrics"])
        self.assertEqual(assignment["seed"], accepted["inference"]["seed"])

    async def test_approved_music_and_remix_preparation_preserves_the_accepted_caption_and_seed(self):
        controls = {"rewrite_mode": "ace_format", "musical": {"language": "pl"}}
        accepted = self.runtime.preview_conditioning("music", "Draft", "", controls, remember=True,
                                                      defaults={"duration_seconds": 10},
                                                      rewrite_result={"caption": "Approved fiddle arrangement"})
        spec = {"kind": "music", "prompt": "Draft", "language": "pl", "duration": 10,
                "conditioning": {**controls, "approved_preview": accepted["preview_id"]}}
        with self.assertRaisesRegex(ValueError, "earlier approval expired or the inputs changed"):
            await self.runtime.submit({**spec, "prompt": "New draft"})
        job = await self.runtime.submit(spec, rewrite_result={"caption": "A different rewrite"})
        finished = await self.job_finished(job["id"], "completed")
        prepared = finished["assignment"]["conditioning_receipt"]
        self.assertEqual(prepared["caption"], "Approved fiddle arrangement")
        self.assertEqual(prepared["inference"]["seed"], accepted["inference"]["seed"])

        sources = [self.upload("approved-guide.wav", 360)]
        settings = {"prompt": "Draft", "start_time": 1, "end_time": 2}
        preview = self.runtime.preview_conditioning("repaint", "Draft", "", {**controls, "references": sources},
                                                     settings=settings, remember=True,
                                                     rewrite_result={"caption": "Add quiet drums"})
        job = await self.runtime.submit_transform("repaint", sources, settings,
            conditioning={**controls, "approved_preview": preview["preview_id"]})
        finished = await self.job_finished(job["id"], "completed")
        self.assertEqual(finished["assignment"]["conditioning_receipt"]["caption"], "Add quiet drums")
        self.assertEqual(finished["assignment"]["seed"], preview["inference"]["seed"])
