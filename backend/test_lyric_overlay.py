import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch
import wave

from backend import lyric_overlay, quick_video


FFMPEG = shutil.which("ffmpeg") or os.environ.get("AKUSTIA_TEST_FFMPEG")


def lyric_plan():
    return {"lines": [{"text": "Za\u017c\u00f3\u0142\u0107 g\u0119\u015bl\u0105", "start": .28, "end": 1.35, "effect": "karaoke", "words": [
        {"text": "Za\u017c\u00f3\u0142\u0107", "start": .3, "end": .72}, {"text": "g\u0119\u015bl\u0105", "start": .72, "end": 1.26},
    ]}], "style": {"font_size": 8, "color": "#ffffff", "accent": "#fff000"}}


class OverlayTests(unittest.TestCase):
    def test_styles_and_word_timings(self):
        lyrics = lyric_plan()
        lyrics["lines"][0]["text"] = "Za\u017c\u00f3\u0142\u0107 \u2014 g\u0119\u015bl\u0105"
        lyrics["lines"].append({"text": "Second line", "start": 1.4, "end": 2, "effect": "typewriter"})
        plan = lyric_overlay.validate(lyrics)
        script, markers, _ = lyric_overlay._compose(plan, 640, 360, 2, True)
        self.assertEqual([(marker.start, marker.end) for marker in markers], [(.3, .72), (.72, 1.26)])
        self.assertIn("0:00:01.40,0:00:02.00,Text", script)
        self.assertIn("0:00:01.76,0:00:02.00,Text", script)
        self.assertIn("\u2014", script)
        self.assertIn("\\{\\\u2060pos(1,2)\\}", lyric_overlay._ass_text(r"{\pos(1,2)}"))

    def test_rejects_invalid_styling_and_marker(self):
        lyrics = lyric_plan()
        lyrics["style"]["accent"] = "#fff000;movie"
        with self.assertRaisesRegex(ValueError, "lyric color"):
            lyric_overlay.validate(lyrics)
        with self.assertRaisesRegex(ValueError, "PNG or JPEG"):
            lyric_overlay.validate(lyric_plan(), b"not a picture")
        with self.assertRaisesRegex(ValueError, "within the audio"):
            lyric_overlay.validate(lyric_plan(), duration=1)

    @unittest.skipUnless(FFMPEG, "requires FFmpeg")
    def test_custom_marker_follows_the_audio_clock_through_brand_cards(self):
        directory = Path(self.enterContext(TemporaryDirectory())).resolve()
        width, height = 640, 360
        self.enterContext(patch.dict(quick_video.ASPECTS, landscape=(width, height)))
        (directory / "out").mkdir()
        source = directory / "source.wav"
        with wave.open(str(source), "wb") as writer:
            writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            writer.writeframes(b"\x00\x00" * 32_000)

        def run(*arguments, cwd=None, timeout=25):
            result = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *map(str, arguments)],
                                    capture_output=True, cwd=cwd, timeout=timeout)
            self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", errors="replace"))
            return result.stdout

        def still(name, color):
            path = directory / name
            run("-f", "lavfi", "-i", f"color={color}:s=72x72", "-frames:v", "1", "-threads:v", "1", path)
            return path.read_bytes()

        def media(arguments, _stop, _error, **options):
            run(*arguments, **options)

        def frame_at(timestamp):
            frame = run("-ss", timestamp, "-i", directory / "out" / "quick-video.mp4", "-frames:v", "1",
                        "-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
            return list(zip(frame[::3], frame[1::3], frame[2::3]))

        def marker_position(frame):
            pixels = [index for index, (red, green, blue) in enumerate(frame)
                      if green > 165 and red < 90 and blue < 90]
            return sum(index % width for index in pixels) / len(pixels) if pixels else None

        quick_video.render(media, source, 2, [still("background.png", "navy")], "cards", "bottom-left", "cut",
                           directory, Event(), lyrics=lyric_plan(), lyric_marker=still("marker.png", "lime"))
        self.assertIsNone(marker_position(frame_at(.08)))
        second_frame = frame_at(.95)
        first, second = marker_position(frame_at(.46)), marker_position(second_frame)
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        self.assertGreater(second - first, 60)
        self.assertIsNone(marker_position(frame_at(1.55)))
        self.assertGreater(sum(red > 195 and green > 175 and blue < 100 for red, green, blue in second_frame), 60)
        self.assertGreater(sum(red > 215 and green > 215 and blue > 215 for red, green, blue in second_frame), 60)

        lyrics = lyric_plan()
        lyrics["style"]["accent"] = "#00ff00"
        quick_video.render(media, source, 2, [still("background.png", "navy")], "artwork", "bottom-left", "cut",
                           directory, Event(), lyrics=lyrics)

        def dot_height(frame):
            return min(index // width for index, (red, green, blue) in enumerate(frame)
                       if green > 165 and red < 90 and blue < 90)

        self.assertLess(dot_height(frame_at(.5)), dot_height(frame_at(.31)) - 4)
