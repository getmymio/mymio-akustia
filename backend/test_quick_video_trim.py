import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from backend import quick_video


FFMPEG = shutil.which("ffmpeg") or os.environ.get("AKUSTIA_TEST_FFMPEG")


class VideoTrimTests(unittest.TestCase):
    def test_normalize_trim_retains_seconds_and_ignores_full_range(self):
        self.assertIsNone(quick_video.normalize_trim(None, 10))
        self.assertIsNone(quick_video.normalize_trim({"start": 0, "end": 10}, 10))
        self.assertEqual(quick_video.normalize_trim({"start": 2.123, "end": 10.004}, 10),
                         {"start": 2.123, "end": 10.0})
        self.assertEqual(quick_video.normalize_trim({"start": 0, "end": 4.743}, 10),
                         {"start": 0.0, "end": 4.743})

    def test_normalize_trim_rejects_invalid_or_empty_range(self):
        valid = {"start": 1, "end": 2}
        for trim in ({}, {**valid, "start": -1}, {**valid, "end": 10.01},
                     {**valid, "start": True}, {**valid, "end": float("nan")},
                     {**valid, "start": "1"}, {**valid, "end": 1},
                     {**valid, "end": 1.01}):
            with self.subTest(trim=trim), self.assertRaises(ValueError):
                quick_video.normalize_trim(trim, 10)

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    def test_initial_trim_keeps_lyric_timing_with_spatial_crop_and_fractional_audio(self):
        import numpy as np
        import soundfile as sf

        work = Path(self.enterContext(TemporaryDirectory(prefix="Akustia trim "))).resolve()
        (work / "out").mkdir()
        self.enterContext(patch.dict(quick_video.ASPECTS, landscape=(320, 180)))
        source = work / "track.wav"
        times = np.arange(96_000) / 48_000
        samples = np.where(times < .47, .22 * np.sin(330 * 2 * np.pi * times),
                           .22 * np.sin(880 * 2 * np.pi * times))
        sf.write(source, np.column_stack((samples, samples)), 48_000, subtype="PCM_24")

        def run(arguments, *, capture=False, timeout=30, cwd=None, progress=None):
            result = subprocess.run(
                [FFMPEG, "-hide_banner", "-loglevel", "info" if capture else "error", "-y", *map(str, arguments)],
                capture_output=True, cwd=cwd, timeout=timeout,
            )
            diagnostics = result.stderr.decode("utf-8", errors="replace")
            self.assertEqual(result.returncode, 0, diagnostics)
            return diagnostics if capture else result.stdout

        def media(arguments, _stop, _error, **options):
            return run(arguments, **options)

        artwork = work / "background.png"
        run(["-f", "lavfi", "-i", "color=navy:s=320x180", "-frames:v", "1", "-threads:v", "1", artwork])
        lyrics = {"lines": [{"text": "Trim in time", "start": .49, "end": 1.05}],
                  "style": {"effect": "none", "position": "upper", "font_size": 8}}
        render = quick_video.render(media, source, 2, [artwork.read_bytes()], "artwork", "bottom-right", "cut",
                                    work, Event(), verify=quick_video._verify_video, lyrics=lyrics,
                                    crop={"x": .125, "y": 0, "width": .75, "height": 1},
                                    trim={"start": .532, "end": 1.357})
        self.assertEqual(render, ["quick-video.mp4"])
        video = work / "out" / render[0]
        self.assertEqual(quick_video.inspect_video(media, video, Event()), {
            "width": 240, "height": 180, "duration": .83,
        })

        def visible_lyric_pixels(timestamp):
            rgb = run(["-ss", timestamp, "-i", video, "-an", "-frames:v", "1", "-threads:v", "1",
                       "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            pixels = np.frombuffer(rgb, np.uint8).reshape((180, 240, 3))
            return np.count_nonzero(np.all(pixels[:90] > 180, axis=2))

        self.assertGreater(visible_lyric_pixels(0), 30)
        self.assertEqual(visible_lyric_pixels(.66), 0)
        pcm = np.frombuffer(run(["-i", video, "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]), "<i2")
        self.assertAlmostEqual(len(pcm) / 16_000, .825, delta=.025)
        signal = np.abs(np.fft.rfft(pcm[320:3520] * np.hanning(3200)))
        self.assertAlmostEqual(np.argmax(signal) * 5, 880, delta=5)
