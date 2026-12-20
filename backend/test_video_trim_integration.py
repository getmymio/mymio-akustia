import asyncio
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from backend import akustia_runtime as sound, quick_video
from backend.test_akustia_runtime import FFMPEG


@unittest.skipUnless(FFMPEG, "requires FFmpeg")
class VideoTrimWorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(quick_video.ASPECTS, {"landscape": (320, 180)}))
        self.runtime = sound.Runtime(self.root / "workspace", FFMPEG)
        self.addAsyncCleanup(self.runtime.close)
        self.images = [self.cover(color) for color in ("red", "blue")]
        segments = [(2, 220), (1, 330), (1, 550), (2, 660)]
        samples = np.concatenate([
            .35 * np.sin(2 * np.pi * frequency * np.arange(seconds * sound.RATE) / sound.RATE)
            for seconds, frequency in segments
        ])
        guide = self.root / "soundtrack.wav"
        sf.write(guide, np.column_stack((samples, samples)), sound.RATE, subtype="PCM_16")
        self.upload = self.runtime.import_upload(guide, guide.name)

    def ffmpeg(self, *arguments):
        return subprocess.check_output([FFMPEG, "-hide_banner", "-loglevel", "error", *map(str, arguments)],
                                       timeout=25)

    def cover(self, color):
        return self.ffmpeg("-f", "lavfi", "-i", f"color={color}:s=320x180", "-frames:v", 1,
                           "-threads:v", 1, "-c:v", "png", "-f", "image2pipe", "-")

    async def completed(self, job):
        await asyncio.wait_for(self.runtime.queue.join(), timeout=30)
        result = self.runtime._job(job["id"])
        self.assertEqual(result["status"], "completed", result)
        return result

    async def video(self, **options):
        return await self.completed(await self.runtime.submit_video(
            self.images, "artwork", "bottom-left", "cut", self.upload["id"], None, None, **options))

    def assert_sample(self, path, second, *, color, tone):
        pixels = np.frombuffer(self.ffmpeg("-ss", second, "-i", path, "-map", "0:v:0", "-frames:v", 1,
                                          "-pix_fmt", "rgb24", "-f", "rawvideo", "-"), dtype=np.uint8)
        rgb = pixels.reshape(180, 320, 3)[90, 160]
        self.assertGreater(rgb[color], 230, rgb)
        self.assertLess(rgb[2 - color], 25, rgb)
        audio = np.frombuffer(self.ffmpeg("-ss", second, "-i", path, "-map", "0:a:0", "-t", .12,
                                         "-ar", sound.RATE, "-ac", 1, "-f", "f32le", "-"),
                              dtype=np.float32)
        self.assertGreaterEqual(len(audio), round(.10 * sound.RATE))
        peak = np.argmax(np.abs(np.fft.rfft(audio * np.hanning(len(audio)))))
        self.assertAlmostEqual(peak * sound.RATE / len(audio), tone, delta=9)

    def assert_trimmed(self, job, duration, first_time, last_time):
        path = self.runtime.asset(job["id"], "quick-video.mp4")
        info = quick_video.inspect_video(self.runtime._media, path, Event())
        self.assertEqual((info["width"], info["height"]), (320, 180))
        self.assertAlmostEqual(info["duration"], duration, delta=1 / quick_video.FPS + .015)
        self.assert_sample(path, first_time, color=0, tone=330)
        self.assert_sample(path, last_time, color=2, tone=550)
        return path

    async def test_initial_trim_uses_source_timeline_and_is_saved_for_retry(self):
        selection = {"start": 2, "end": 4}
        first = await self.video(trim=selection, version_name="Initial selection")
        self.assertEqual(first["version_name"], "Initial selection")
        self.assertEqual(first["assignment"]["video_options"]["trim"], selection)
        self.assert_trimmed(first, 2, .25, 1.5)

        retry = await self.completed(await self.runtime.recover_job(first["id"], False))
        self.assertEqual(retry["parent_job_id"], first["id"])
        self.assertEqual(retry["assignment"]["video_options"]["trim"], selection)
        self.assert_trimmed(retry, 2, .25, 1.5)

    async def test_finished_trim_writes_a_downloadable_child_and_can_retry_from_snapshot(self):
        original = await self.video()
        path = self.runtime.asset(original["id"], "quick-video.mp4")
        original_contents = path.read_bytes()
        selection = {"start": 2.5, "end": 3.5}
        edited = await self.completed(await self.runtime.submit_video_trim(
            original["id"], selection, version_name="Tighter opening and ending"))
        self.assertEqual(edited["parent_job_id"], original["id"])
        self.assertEqual(edited["version_name"], "Tighter opening and ending")
        self.assertEqual(edited["assignment"]["video_options"]["trim"], selection)
        self.assertEqual(path.read_bytes(), original_contents)
        self.assert_trimmed(edited, 1, .10, .65)

        path.unlink()
        retry = await self.completed(await self.runtime.recover_job(edited["id"], False))
        self.assertEqual(retry["parent_job_id"], edited["id"])
        self.assertEqual(retry["assignment"]["video_options"]["trim"], selection)
        self.assert_trimmed(retry, 1, .10, .65)

    async def test_combined_finished_edit_renders_one_cropped_and_trimmed_child(self):
        original = await self.video()
        path = self.runtime.asset(original["id"], "quick-video.mp4")
        original_contents = path.read_bytes()
        crop = {"x": .25, "y": 0, "width": .5, "height": 1}
        trim = {"start": 2, "end": 4}
        edited = await self.completed(await self.runtime.submit_video_edit(
            original["id"], crop=crop, trim=trim, version_name="Portrait excerpt"))
        self.assertEqual(edited["parent_job_id"], original["id"])
        self.assertEqual(edited["assignment"]["video_options"], {"edit_only": True, "crop": crop, "trim": trim})
        self.assertEqual(path.read_bytes(), original_contents)

        path.unlink()
        retry = await self.completed(await self.runtime.recover_job(edited["id"], False))
        self.assertEqual(retry["parent_job_id"], edited["id"])
        self.assertEqual(retry["assignment"]["video_options"], edited["assignment"]["video_options"])
        for job in (edited, retry):
            mp4 = self.runtime.asset(job["id"], "quick-video.mp4")
            info = quick_video.inspect_video(self.runtime._media, mp4, Event())
            self.assertEqual((info["width"], info["height"]), (160, 180))
            self.assertAlmostEqual(info["duration"], 2, delta=1 / quick_video.FPS + .015)
