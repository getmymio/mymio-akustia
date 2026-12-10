import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch
import wave

from backend import quick_video
from backend.quick_video_reactive import AudioFrames, BANDS, WAVEFORM_POINTS, write_visualizer


FFMPEG = shutil.which("ffmpeg") or os.environ.get("AKUSTIA_TEST_FFMPEG")


class ReactiveVideoTests(unittest.TestCase):
    def test_visualization_without_artwork_requires_a_color_and_active_effect(self):
        args = ("artwork", "top-left", "cut", [])
        for palette in ("spectrum", "aurora", "ember"):
            with self.subTest(palette=palette):
                quick_video.validate(*args, background_only=True, visualizer="waveform", visualizer_palette=palette)
        for settings in ({}, {"background_only": True},
                         {"background_only": True, "visualizer": "bars", "motion": "audio-reactive"},
                         {"background_only": True, "visualizer": "spectrum"},
                         {"background_only": True, "visualizer": "bars", "visualizer_palette": "0xffffff"},
                         {"background_only": True, "visualizer": "bars", "visualizer_position": "left"},
                         {"background_only": True, "visualizer": "bars", "audio_motion_strength": 101}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                quick_video.validate(*args, **settings)

    def test_shape_colors_and_opacity_follow_local_audio_levels_in_one_frame(self):
        work = Path(self.enterContext(TemporaryDirectory()))
        values = [0., 0., -.25, 0., .6, 0., -1.]
        wave = values + [0.] * (WAVEFORM_POINTS - len(values))
        bands = [0., .25, .6, 1.] * (BANDS // 4)
        signal = AudioFrames([.2], [wave], [bands])
        for kind in ("waveform", "bars", "circle"):
            with self.subTest(kind=kind):
                path = work / f"{kind}.ass"
                write_visualizer(path, signal, kind, "spectrum", "middle", 1920, 1080, 0, 1, 24, Event())
                shapes = [line for line in path.read_text(encoding="ascii").splitlines()
                          if line.startswith("Dialogue: 1,")]
                self.assertEqual(len(shapes), 4)
                self.assertIn(r"\1c&Haf4554&\1a&HA3&", shapes[0])
                self.assertIn(r"\1c&He98538&\1a&H77&", shapes[1])
                self.assertIn(r"\1c&H5e79ff&\1a&H00&", shapes[-1])

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    def test_audio_drives_the_artwork_and_each_visualizer_without_changing_the_track(self):
        import numpy as np

        work = Path(self.enterContext(TemporaryDirectory(prefix="Akustia audio video "))).resolve()
        (work / "out").mkdir()
        width, height = 360, 360
        self.enterContext(patch.dict(quick_video.ASPECTS, square=(width, height)))
        source = work / "source.wav"
        seconds = np.arange(48_000 * 3) / 48_000
        tone = sum(amplitude * np.sin(frequency * 2 * np.pi * seconds)
                   for amplitude, frequency in ((.31, 440), (.14, 110), (.12, 1150), (.08, 4200)))
        samples = np.where((seconds >= .66) & (seconds < 1.52), tone, 0)
        stereo = np.column_stack((samples, samples))
        with wave.open(str(source), "wb") as writer:
            writer.setparams((2, 2, 48_000, 0, "NONE", "not compressed"))
            writer.writeframes((stereo * 32767).astype("<i2").tobytes())

        def run(*arguments, cwd=None, timeout=25):
            result = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *map(str, arguments)],
                                    capture_output=True, cwd=cwd, timeout=timeout)
            self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", errors="replace"))
            return result.stdout

        def media(arguments, _stop, _error, **options):
            run(*arguments, **options)

        target = work / "out" / "quick-video.mp4"
        picture = work / "picture.png"
        run("-f", "lavfi", "-i", "color=0x111111:s=120x120,drawbox=35:26:49:36:0xff2540:t=fill",
            "-frames:v", "1", "-threads:v", "1", picture)
        artwork = picture.read_bytes()

        def render(images, **options):
            quick_video.render(media, source, 3, images, options.pop("mode", "artwork"), "top-left",
                               options.pop("transition", "cut"), work, Event(), aspect="square", **options)

        def pixels(timestamp):
            raw = run("-ss", timestamp, "-i", target, "-frames:v", "1", "-an",
                      "-threads:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
            return np.frombuffer(raw, dtype=np.uint8).astype(np.int16).reshape((height, width, 3))

        def accent(frame):
            red, _, blue = np.moveaxis(frame, -1, 0)
            return (blue > 32) & (blue > red + 7)

        def art_box(frame):
            y, x = np.where((frame[:, :, 0] > 170) & (frame[:, :, 1] < 95) & (frame[:, :, 2] < 110))
            return y.min(), x.max() - x.min()

        render([artwork], motion="audio-reactive", audio_motion_strength=100, visualizer="waveform")
        silent, loud, settled = (pixels(timestamp) for timestamp in (.4, 1.28, 2.6))
        self.assertLess(art_box(loud)[0], art_box(silent)[0] - 9)
        self.assertGreater(art_box(loud)[1], art_box(silent)[1])
        self.assertEqual(art_box(silent), art_box(settled))
        waveform_rows = slice(250, 296)
        self.assertGreater(np.ptp(np.where(accent(loud[waveform_rows]))[0]), 12)
        self.assertLess(np.ptp(np.where(accent(silent[waveform_rows]))[0]), 5)

        for kind in ("bars", "circle"):
            with self.subTest(kind=kind):
                render([], visualizer=kind, background_only=True, visualizer_position="upper")
                silent, loud = (pixels(timestamp) for timestamp in (.4, 1.28))
                self.assertGreater(np.count_nonzero(accent(loud)), np.count_nonzero(accent(silent)) + 25)
                self.assertLess(np.where(accent(loud))[0].max(), height // 2)
                audio = run("-i", target, "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-")
                pcm = np.frombuffer(audio, dtype="<i2")
                self.assertAlmostEqual(len(pcm) / 16000, 3, delta=.035)
                self.assertLess(np.max(np.abs(pcm[:7600])), 200)
                self.assertGreater(np.max(np.abs(pcm[14500:22000])), 5000)

        render([], visualizer="bars", visualizer_palette="spectrum", background_only=True, visualizer_position="upper")
        red, green, blue = np.moveaxis(pixels(1.28)[65:115, 56:304], -1, 0)
        self.assertGreater(np.count_nonzero((green > 105) & (green > red + 20)), 10)
        self.assertGreater(np.count_nonzero((red > 130) & (red > blue + 50)), 10)

        # Artwork-only effects stay off the branding cards, while timed lyrics
        # still render on the master soundtrack clock through the transitions.
        render([artwork, artwork], mode="cards", transition="dissolve", motion="audio-reactive",
               visualizer="waveform", lyrics={"lines": [{"text": "Polish lyrics", "start": .2, "end": 2.8}],
                                             "style": {"effect": "none", "position": "upper"}})
        self.assertGreater(np.count_nonzero(accent(pixels(1.5))[255:295]), 15)
