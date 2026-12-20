import asyncio
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from backend import akustia_runtime as sound
from backend.test_akustia_runtime import FFMPEG, TestEngines as FixtureEngines, note


SINGLE = "singer-01.wav"
SECOND = "singer-02.wav"
ORIGINAL = "singers-original.wav"
BYPASS_STAGES = dict.fromkeys(("high_pass", "dereverb", "denoise", "low_pass", "restore"), False)


def mask(source, action, start, end, target=None):
    result = {"source": source, "action": action, "start": start, "end": end}
    if target is not None:
        result["target"] = target
    return result


@unittest.skipUnless(FFMPEG, "requires FFmpeg")
class VocalMaskWorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(sound, "Engines", FixtureEngines))
        self.runtime = sound.Runtime(self.root / "workspace", FFMPEG)
        self.addAsyncCleanup(self.runtime.close)
        self.guide = note(self.root / "guide.wav", 5, 220)
        self.upload = await asyncio.to_thread(self.runtime.import_upload, self.guide, self.guide.name)

    async def wait_for(self, queued):
        await asyncio.wait_for(self.runtime.queue.join(), timeout=30)
        result = self.runtime._job(queued["id"])
        self.assertEqual(result["status"], "completed", result)
        return result

    async def prepare(self, *, single):
        specification = {"kind": "split", "source_id": self.upload["id"], "rights_confirmed": True,
                         "prepare_only": single, "singer_split": {"isolated": True},
                         "vocal_stages": BYPASS_STAGES}
        return await self.wait_for(await self.runtime.submit(specification))

    def read(self, job, stem, start, end):
        with sf.SoundFile(self.runtime.asset(job["id"], stem)) as audio:
            self.assertEqual((audio.frames, audio.samplerate, audio.channels), (5 * sound.RATE, sound.RATE, 2))
            audio.seek(round(start * sound.RATE))
            return audio.read(round((end - start) * sound.RATE), dtype="float64")

    def peak(self, job, stem, start, end):
        return np.max(np.abs(self.read(job, stem, start, end)))

    def frequency(self, job, stem, start, end):
        samples = self.read(job, stem, start, end)[:, 0]
        magnitude = abs(np.fft.rfft(samples * np.hanning(len(samples))))
        return np.fft.rfftfreq(len(samples), 1 / sound.RATE)[np.argmax(magnitude)]

    async def test_masks_preserve_original_mute_and_route_with_versioned_outputs(self):
        engines = self.runtime.engines
        engines.available.remove("singer-split")
        parent = await self.prepare(single=True)
        snapshot = self.runtime.asset(parent["id"], SINGLE).read_bytes()
        edits = [mask(SINGLE, "keep", .35, 1.4), mask(SINGLE, "mute", 1.7, 2.5),
                 mask(SINGLE, "move", 2.9, 3.8, "new:High harmony")]
        revision = await self.wait_for(await self.runtime.submit_vocal_masks(parent["id"], edits,
                                                                               version_name="Vocal edit"))
        self.assertEqual(revision["parent_job_id"], parent["id"])
        self.assertEqual(revision["version_name"], "Vocal edit")
        self.assertEqual(revision["assignment"]["vocal_mask_requests"], edits)
        self.assertEqual(self.runtime.asset(parent["id"], SINGLE).read_bytes(), snapshot)
        self.assertTrue(np.array_equal(self.read(parent, SINGLE, .6, 1), self.read(revision, ORIGINAL, .6, 1)))
        self.assertTrue(np.array_equal(self.read(parent, SINGLE, 3.1, 3.6), self.read(revision, SECOND, 3.1, 3.6)))
        for stem in (SINGLE, SECOND, ORIGINAL):
            self.assertEqual(self.peak(revision, stem, 1.9, 2.3), 0)
        self.assertEqual(self.peak(revision, SINGLE, .6, 1), 0)
        self.assertEqual(self.peak(revision, SINGLE, 3.1, 3.6), 0)
        self.assertGreater(self.peak(revision, SINGLE, 4, 4.5), .4)
        self.assertEqual(self.peak(revision, SECOND, 4, 4.5), 0)

        with self.assertRaises(ValueError):
            await self.runtime.submit_vocal_masks(parent["id"],
                                                  [mask(SINGLE, "keep", .5, 1.2), mask(SINGLE, "mute", .9, 1.4)])
        with self.assertRaises(ValueError):
            await self.runtime.submit_vocal_masks(parent["id"], [mask(SINGLE, "move", 2, 2.5, SINGLE)])

        next_edit = [mask(SECOND, "mute", 3.2, 3.5)]
        updated = await self.wait_for(await self.runtime.submit_vocal_masks(revision["id"], next_edit))
        self.assertEqual(updated["parent_job_id"], revision["id"])
        self.assertEqual(self.peak(updated, SECOND, 3.3, 3.4), 0)
        self.assertGreater(self.peak(revision, SECOND, 3.3, 3.4), .4)
        self.assertTrue(np.array_equal(self.read(revision, ORIGINAL, .6, 1), self.read(updated, ORIGINAL, .6, 1)))

    async def test_move_to_existing_track_can_be_converted_without_changing_kept_vocals(self):
        engines = self.runtime.engines
        with patch.object(engines, "analyze_singers", return_value=[(0, 2.5, "a"), (2.5, 5, "b")], create=True):
            parent = await self.prepare(single=False)
        edits = [mask(SINGLE, "keep", .3, 1), mask(SINGLE, "move", 1.1, 2, SECOND)]
        revision = await self.wait_for(await self.runtime.submit_vocal_masks(parent["id"], edits))
        self.assertEqual(self.peak(revision, SINGLE, 1.3, 1.8), 0)
        self.assertGreater(self.peak(revision, SECOND, 1.3, 1.8), .4)
        self.assertGreater(self.peak(revision, SECOND, 3, 4), .4)

        take = note(self.root / "reference.wav", 2, 330)

        def shift(source, reference, output, options, report, stop):
            self.assertEqual(options["semitones"], 3)
            shutil.copyfile(source, output)
            return {"semitones": 3}

        with patch.object(engines, "shift_pitch", side_effect=shift, create=True) as pitch:
            queued = await self.runtime.submit_singer_replacement(
                revision["id"], {SECOND: take}, {SECOND: {"mode": "manual", "semitones": 3}},
                processing_settings={"dynamics": False},
            )
            replacement = await self.wait_for(queued)
        pitch.assert_called_once()
        self.assertAlmostEqual(self.frequency(replacement, "vocals.wav", .5, .9), 220, delta=4)
        self.assertAlmostEqual(self.frequency(replacement, "vocals.wav", 1.3, 1.8), 430, delta=4)

        queued = await self.runtime.submit_remix(replacement["id"], {"vocal_reverb": "light"}, "dry-vocals.wav")
        remix = await self.wait_for(queued)
        self.assertAlmostEqual(self.frequency(remix, "vocals.wav", .5, .9), 220, delta=4)
        self.assertTrue(np.array_equal(self.read(revision, ORIGINAL, .5, .9), self.read(remix, ORIGINAL, .5, .9)))

    async def test_pitch_only_rerender_does_not_require_voice_swap_or_fill_muted_audio(self):
        engines = self.runtime.engines
        engines.available.remove("seed-vc")
        prepared = await self.prepare(single=True)
        edits = [mask(SINGLE, "keep", .3, 1), mask(SINGLE, "mute", 1.4, 2),
                 mask(SINGLE, "move", 2.3, 3.5, "new:Lifted")]
        revision = await self.wait_for(await self.runtime.submit_vocal_masks(prepared["id"], edits))

        def shift(source, reference, output, options, report, stop):
            self.assertIsNone(reference)
            self.assertEqual(options, {"mode": "manual", "semitones": 3.0})
            note(output, 5, 330)
            return {"semitones": 3}

        with patch.object(engines, "shift_pitch", side_effect=shift, create=True) as pitch:
            queued = await self.runtime.submit_singer_replacement(revision["id"], {SECOND: None},
                                                                  {SECOND: {"mode": "manual", "semitones": 3}})
            result = await self.wait_for(queued)
        pitch.assert_called_once()
        self.assertFalse(any(call[0] == "convert" for call in engines.calls))
        self.assertAlmostEqual(self.frequency(result, "vocals.wav", .5, .9), 220, delta=4)
        self.assertAlmostEqual(self.frequency(result, "vocals.wav", 2.6, 3.3), 330, delta=4)
        self.assertEqual(self.peak(result, "vocals.wav", 1.6, 1.8), 0)
        self.assertEqual(self.peak(result, f"replacement-{SECOND}", 1.6, 1.8), 0)
        self.assertEqual(self.peak(result, f"replacement-{SECOND}", 4, 4.5), 0)
