import asyncio
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
import wave

from backend.akustia_runtime import Runtime, RATE
from backend.lrc import LyricError, export_timeline, import_timeline, merge_partial, partial_plan, publication_review
from backend import lyric_overlay
from backend.lyric_timing import align_lyrics, sectioned_lyrics
from backend import test_akustia_runtime as fixtures


def cue(text, start, end, **metadata):
    return {"text": text, "start": start, "end": end, **metadata}


class LRCTests(TestCase):
    def test_edited_lyric_timings_reload_by_exact_audio_and_keep_the_review_gate(self):
        with TemporaryDirectory() as temp, ExitStack() as stack:
            workspace = Path(temp) / "workspace"
            runtime = Runtime(workspace, None)
            stack.callback(lambda: asyncio.run(runtime.close()))
            mix = "f" * 32
            folder = runtime.artifacts_path / mix
            folder.mkdir()
            fixtures.note(folder / "mix.wav", 4)
            fixtures.note(folder / "vocals.wav", 4)
            lyrics = "Zażółć gęślą.\nDalej idę."
            runtime._persist({"id": mix, "status": "completed", "kind": "music", "created_at": "2026-01-01",
                              "assignment": {"lyrics": lyrics, "language": "pl"},
                              "artifacts": [{"name": "mix.wav"}, {"name": "vocals.wav"}]})
            initial = runtime.saved_lyric_timing(mix, "mix.wav")
            self.assertEqual(initial, {"found": False, "lyrics": lyrics, "language": "pl"})
            lines = [cue("Zażółć gęślą.", .1, 1, effect="fade", section="Verse", needs_review=True),
                     cue("Dalej idę.", 2, 3)]
            unplaced = [{"text": "Untimed lyric", "section": "Verse"}]
            draft = runtime.save_lyric_timing(mix, "mix.wav", None, lines, {"effect": "karaoke"}, "word_level", "pl",
                                              accept_estimates=True, unplaced=unplaced)
            self.assertEqual([asset["name"] for asset in runtime._job(draft["saved"])["artifacts"]], ["lyrics-timing.json"])
            self.assertEqual(runtime.saved_lyric_timing(mix, "mix.wav")["unplaced"], unplaced)
            approved = runtime.save_lyric_timing(mix, "mix.wav", None, lines, {"effect": "karaoke"},
                                                 "word_level", "pl", accept_estimates=True)
            self.assertNotIn("lyrics.lrc", [asset["name"] for asset in runtime._job(draft["saved"])["artifacts"]])
            asyncio.run(runtime.close())
            runtime = Runtime(workspace, None)
            reopened = runtime.saved_lyric_timing(mix, "mix.wav")
            self.assertEqual(reopened["saved"], approved["saved"])
            self.assertEqual(reopened["style"]["effect"], "karaoke")
            self.assertEqual(reopened["lines"][0]["effect"], "fade")
            self.assertFalse(reopened["lines"][0]["needs_review"])
            self.assertEqual(runtime.saved_lyric_timing(mix, "vocals.wav")["found"], False)
            self.assertIn("Zażółć", runtime.asset(approved["saved"], "lyrics.lrc").read_text(encoding="utf-8"))

            for identifier, duration, expected in (("e" * 32, 4, True), ("d" * 32, 3, False)):
                dest = runtime.artifacts_path / identifier
                dest.mkdir()
                fixtures.note(dest / "mix.wav", duration)
                runtime._persist({"id": identifier, "kind": "mastering", "status": "completed", "parent_job_id": mix,
                                  "created_at": "2026-01-02", "artifacts": [{"name": "mix.wav"}]})
                resolved = runtime.saved_lyric_timing(identifier, "mix.wav")
                self.assertIs(resolved["found"], expected)
                if expected:
                    self.assertTrue(resolved["inherited"])
                    self.assertEqual(resolved["saved"], approved["saved"])
                    plan = runtime._lyric_partial(runtime._job(identifier), (identifier, "mix.wav", None), duration,
                                                  approved["saved"], {"start_time": .2, "end_time": .8})
                    self.assertEqual(plan["start"], .1)

    def test_sung_sections_retain_labels_and_repeated_chorus(self):
        lyrics = "[Intro]\n[Instrumental]\n[Verse]\nDalej idę\n[Chorus]\nHej!\n[Solo]\n[Chorus]\n[Outro]"
        recognized = [cue("Dalej", 1, 1.4), cue("idę", 1.5, 1.8), cue("Hej", 6, 6.5), cue("Hej", 13, 13.4)]
        aligned = align_lyrics(recognized, lyrics, 15)
        self.assertEqual([(line["text"], line["section"]) for line in aligned["lines"]],
                         [("Dalej idę", "Verse"), ("Hej!", "Chorus"), ("Hej!", "Chorus")])
        self.assertEqual([line["start"] for line in aligned["lines"]], [1, 6, 13])
        self.assertEqual(sectioned_lyrics("[Hook x2] One more time\n[Outro]"), [("One more time", "Hook")] * 2)
        self.assertNotIn("review_code", aligned)

    def test_word_export_and_json_keep_exact_output_fields_and_gaps(self):
        rows = [cue("Hej, jesteś!", 1, 2.62, confidence=.7586, section="Chorus",
                    words=[cue("Hej,", 1, 1.23, confidence=.93), cue("jesteś!", 1.35, 2.62)]),
                cue("Cześć", 5, 6)]
        outputs = export_timeline(rows, 8, "word_level")
        self.assertEqual(outputs["lrc"], "[00:01.00]<00:01.00>Hej, <00:01.35>jesteś!\n[00:02.62]\n"
                                          "[00:05.00]Cześć\n[00:06.00]\n")
        expected = {"start_ms": 1000, "end_ms": 2620, "text": "Hej, jesteś!", "confidence": .759, "section": "Chorus",
                    "words": [{"start_ms": 1000, "end_ms": 1230, "text": "Hej,", "confidence": .93},
                              {"start_ms": 1350, "end_ms": 2620, "text": "jesteś!", "confidence": None}]}
        self.assertEqual(outputs["timestamps"][0], expected)
        parsed = import_timeline(outputs["lrc"], 8)
        self.assertEqual(parsed["granularity"], "word_level")
        self.assertEqual([line["end"] for line in parsed["lines"]], [2.62, 6])
        self.assertEqual([word["start"] for word in parsed["lines"][0]["words"]], [1, 1.35])
        standard = export_timeline(rows, 8, "line_level")
        self.assertTrue(standard["lrc"].startswith("[00:01.00]Hej, jesteś!"))
        self.assertNotIn("words", standard["timestamps"][0])

    def test_import_bom_offsets_repeated_times_and_centiseconds(self):
        source = "\ufeff[ar:Artist]\n[offset:+250]\n[Verse]\n[00:01][00:05.1]<00:01:01>la <00:01.500>la<00:01.90>\n"
        result = import_timeline(source, 10)
        self.assertEqual([line["start"] for line in result["lines"]], [1.25, 5.35])
        self.assertEqual([line["end"] for line in result["lines"]], [2.15, 6.25])
        self.assertEqual([line["section"] for line in result["lines"]], ["Verse", "Verse"])
        self.assertEqual([word["start"] for word in result["lines"][1]["words"]], [5.36, 5.85])

    def test_import_ignores_absent_and_out_of_range_cues(self):
        with self.assertRaises(LyricError) as error:
            import_timeline("[offset:300]\n[00:09.99]Later\n", 2)
        self.assertEqual(error.exception.reason, "no_lyric_cues")
        with self.assertRaisesRegex(LyricError, "Choose line timing"):
            export_timeline([cue("Hi", 1, 2)], 4, "unknown")
        with self.assertRaises(LyricError) as overlap:
            export_timeline([cue("one", 0, 2), cue("two", 1, 3)], 4, "line_level")
        self.assertEqual(overlap.exception.reason, "invalid_lyric_timeline")

    def test_partial_alignment_does_not_move_cues_outside_the_edit(self):
        previous = align_lyrics([cue("first", 0, 1), cue("old", 2, 3), cue("last", 7, 8)],
                                "[Verse]\nfirst\nold\n[Outro]\nlast", 10)
        plan = partial_plan(previous, {"start_time": 2.4, "end_time": 3.5}, 10)
        self.assertEqual((plan["start"], plan["end"]), (2, 3.5))
        result = merge_partial([cue("better", .4, .9)], "[Verse]\nfirst\nbetter\n[Outro]\nlast", 10, plan)
        self.assertEqual(result["lines"][0], previous["lines"][0])
        self.assertEqual(result["lines"][2], previous["lines"][2])
        self.assertEqual(result["lines"][1]["section"], "Verse")
        self.assertAlmostEqual(result["lines"][1]["start"], 2.4)
        self.assertAlmostEqual(result["lines"][1]["end"], 2.9)

        instrumental = merge_partial([], "[Instrumental]", 10, plan)
        self.assertEqual(instrumental["lines"], [previous["lines"][0], previous["lines"][2]])
        self.assertIsNone(publication_review(instrumental))

    def test_estimated_cues_require_approval_and_unplaced_cues_require_timing(self):
        draft = align_lyrics([cue("one", 1, 1.2), cue("two", 1.3, 1.5)],
                             "One two three four\nFive six seven eight", 8)
        self.assertEqual(draft["matched_words"], 2)
        self.assertEqual(publication_review(draft), "alignment_low_confidence")
        with self.assertRaisesRegex(LyricError, "Review the estimated"):
            export_timeline(draft["lines"], 8, "line_level")
        with self.assertRaisesRegex(LyricError, "Review the estimated"):
            lyric_overlay.validate(draft, duration=8)
        self.assertIn("One two three four", export_timeline(
            draft["lines"], 8, "line_level", accept_estimates=True)["lrc"])
        with self.assertRaisesRegex(LyricError, "each unplaced lyric"):
            lyric_overlay.validate({**draft, "accept_estimates": True, "unplaced_lines": 1}, duration=8)

    def test_post_render_failure_keeps_audio_and_reports_machine_readable_reason(self):
        with TemporaryDirectory() as temp, ExitStack() as stack:
            root = Path(temp)
            runtime = Runtime(root / "runtime", None)
            stack.callback(lambda: asyncio.run(runtime.close()))
            work = root / "test"
            output = work / "out"
            output.mkdir(parents=True)
            audio = output / "mix.wav"
            with wave.open(str(audio), "wb") as target:
                target.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
                target.writeframes(bytes(RATE * 4))
            state = {"kind": "music", "id": "a" * 32, "assignment": {"lyrics": "Hej!", "lrc_granularity": "word_level"}}

            report = lambda *_: None
            self.assertEqual(runtime.append_lyric_outputs(state, work, ["mix.wav"], report, Event()), ["mix.wav"])
            self.assertEqual(state["lyric_export"]["code"], "lyric_recognizer_unavailable")
            self.assertTrue(audio.is_file())
            runtime.lyric_recognizer = lambda _: (lambda *_: [cue("Hej", .1, .7)], "asr-test")
            names = runtime.append_lyric_outputs(state, work, ["mix.wav"], report, Event())
            self.assertEqual(state["lyric_export"]["status"], "ready")
            self.assertIn("lyrics.lrc", names)
            self.assertEqual((output / "lyrics.lrc").read_text(encoding="utf-8"), "[00:00.10]<00:00.10>Hej!\n[00:00.70]\n")

    def test_existing_song_with_bundled_timing_can_anchor_partial_recalculation(self):
        with TemporaryDirectory() as temp, ExitStack() as stack:
            runtime = Runtime(Path(temp) / "workspace", None)
            stack.callback(lambda: asyncio.run(runtime.close()))
            source_id = "a" * 32
            directory = runtime.artifacts_path / source_id
            directory.mkdir()
            timed = align_lyrics([cue("start", .2, .7), cue("changed", 1.2, 1.7), cue("ending", 2.3, 2.6)],
                                 "Start\nChanged\nEnding", 3)
            (directory / "lyrics-timing.json").write_text(json.dumps(timed), encoding="utf-8")
            runtime._persist({"id": source_id, "status": "completed", "kind": "music", "created_at": "2026-12-12T00:00:00Z",
                              "lyric_export": {"target": "mix.wav"}, "artifacts": [{"name": "lyrics-timing.json"}]})
            source = runtime._job(source_id)
            plan = runtime._lyric_partial(source, (source_id, "mix.wav", None), 3, source_id,
                                          {"start_time": 1.25, "end_time": 1.75})
            self.assertEqual((plan["start"], plan["end"]), (1.2, 1.75))
            self.assertEqual(plan["before"][0]["text"], "Start")
            self.assertEqual(plan["after"][0]["text"], "Ending")
            repaint = {"kind": "repaint", "id": "b" * 32,
                       "assignment": {"sources": [{"job_id": source_id, "name": "mix.wav"}],
                                      "start_time": 1.25, "end_time": 1.75}}
            self.assertEqual(runtime._lyric_partial(repaint, (repaint["id"], "mix.wav", None), 3, None, None), plan)


@skipUnless(fixtures.FFMPEG, "requires FFmpeg")
class LRCVideoTests(IsolatedAsyncioTestCase):
    async def test_failed_standalone_timing_can_retry_and_reuse_recognition_after_reopen(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.runtime = Runtime(root / "workspace", fixtures.FFMPEG)

        async def close_latest():
            await self.runtime.close()

        self.addAsyncCleanup(close_latest)
        audio = fixtures.note(root / "preview.wav", 4)
        upload = self.runtime.import_upload(audio, "Preview.wav")
        wait = fixtures.RuntimeTests.job_finished

        def failed(*_):
            raise RuntimeError("Test recognizer error")

        submitted = await self.runtime.submit_lyric_timing(None, "mix.wav", "Hello", "en", failed,
                                                            "fixture", upload_id=upload["id"])
        await wait(self, submitted["id"], "failed")
        self.runtime.lyric_recognizer = lambda _: (lambda *_: [cue("Hello", .25, .6)], "fixture")
        retry = await self.runtime.recover_job(submitted["id"], False)
        await wait(self, retry["id"], "completed")
        self.assertEqual(self.runtime.lyric_timing_status(retry["id"])["publication"], "ready")

        await self.runtime.close()
        self.runtime = Runtime(root / "workspace", fixtures.FFMPEG)
        cached = await self.runtime.submit_lyric_timing(None, "mix.wav", "Hello!", "en", failed,
                                                         "fixture", upload_id=upload["id"])
        await wait(self, cached["id"], "completed")
        self.assertEqual(self.runtime.lyric_timing_status(cached["id"])["lines"][0]["text"], "Hello!")

    async def test_uploaded_audio_timing_publishes_both_formats_and_retimes_one_passage(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.runtime = Runtime(root / "workspace", fixtures.FFMPEG)
        self.addAsyncCleanup(self.runtime.close)
        audio = fixtures.note(root / "preview.wav", 4)
        upload = self.runtime.import_upload(audio, "Preview.wav")
        wait = fixtures.RuntimeTests.job_finished
        lyrics = "[Verse]\nFirst\nSecond\n[Outro]\nLast"

        def recognize_full(*_):
            return [cue("First", .25, .6), cue("Second", 1.4, 1.7), cue("Last", 3, 3.5)]

        start = await self.runtime.submit_lyric_timing(None, "mix.wav", lyrics, "en", recognize_full,
                                                       "fixture", upload_id=upload["id"], granularity="word_level")
        await wait(self, start["id"], "completed")
        original = self.runtime.lyric_timing_status(start["id"])
        self.assertIn("lyrics.lrc", [part["name"] for part in original["artifacts"]])
        self.assertIn("lyric-timestamps.json", [part["name"] for part in original["artifacts"]])

        def recognize_edit(source, work, duration, report, stop):
            self.assertLess(duration, 1)
            return [cue("Changed", .15, .4)]

        update = await self.runtime.submit_lyric_timing(None, "mix.wav", lyrics.replace("Second", "Changed"), "en",
                                                        recognize_edit, "fixture", upload_id=upload["id"],
                                                        previous_job=start["id"], region={"start_time": 1.2, "end_time": 2})
        await wait(self, update["id"], "completed")
        updated = self.runtime.lyric_timing_status(update["id"])
        self.assertEqual(updated["lines"][0], original["lines"][0])
        self.assertEqual(updated["lines"][2], original["lines"][2])
        self.assertEqual(updated["lines"][1]["text"], "Changed")

    async def test_imported_enhanced_lrc_is_burned_into_a_quick_video(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.runtime = Runtime(root / "workspace", fixtures.FFMPEG)
        self.addAsyncCleanup(self.runtime.close)
        audio = fixtures.note(root / "preview.wav", 2.5)
        upload = self.runtime.import_upload(audio, "Preview.wav")
        artwork = subprocess.check_output([fixtures.FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                                          "-i", "color=c=0x161616:s=80x80", "-frames:v", "1", "-threads:v", "1",
                                          "-vcodec", "png", "-f", "image2pipe", "-"])
        imported = self.runtime.import_lrc("[00:00.60]<00:00.60>This <00:00.82>works\n[00:01.30]\n", 2.5)
        self.assertEqual(imported["granularity"], "word_level")
        job = await self.runtime.submit_video([artwork], "artwork", "bottom-left", "cut", upload["id"], None, None,
                                              lyrics={"lines": imported["lines"], "style": {"effect": "karaoke"}},
                                              background="#161616", aspect="square")
        await fixtures.RuntimeTests.job_finished(self, job["id"], "completed")
        output = self.runtime.asset(job["id"], "quick-video.mp4")

        def lit_pixels(second):
            frame = subprocess.check_output([fixtures.FFMPEG, "-hide_banner", "-loglevel", "error", "-ss", str(second),
                                             "-i", str(output), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"])
            return sum(pixel > 210 for pixel in frame)

        self.assertGreater(lit_pixels(1), lit_pixels(.2) + 130)
        self.assertGreater(lit_pixels(1), lit_pixels(1.65) + 130)
