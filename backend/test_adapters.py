import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
import wave

from backend import ace018, adapters


def silence(path):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
        stream.writeframes(bytes(4410 * 2))


def music_fixture(path):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
        stream.writeframes(struct.pack("<4h", 4000, 3000, -4000, -3000) * 32768)


def generated_music_fixture(path, samples=None):
    import numpy as np
    import soundfile as sf

    if samples is None:
        samples = np.tile([[.2, .15], [-.2, -.15]], (4096, 1))
    sf.write(path, samples, 48000, subtype="FLOAT")


class AssetResponse(io.BytesIO):
    headers = {}

    def geturl(self):
        return "https://huggingface.co/test"


class AdapterTests(unittest.TestCase):
    def test_seed_output_rejects_dropped_singing_and_allows_shared_pauses(self):
        import numpy as np
        import soundfile as sf

        source = self.home / "source.wav"
        result = self.home / "converted.wav"
        audio = .2 * np.sin(np.arange(48000 * 3) * (2 * np.pi * 280 / 48000))
        changed = audio.copy()
        changed[48000: 48000 * 2] = 0
        sf.write(source, audio, 48000)
        sf.write(result, changed, 48000)
        with self.assertRaisesRegex(adapters.WorkerFailure, "dropped out around 1.00 seconds"):
            self.engines._check_seed_output(result, source, self.stop)
        sf.write(source, changed, 48000)
        self.engines._check_seed_output(result, source, self.stop)

    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"AKUSTIA_ACE_BIN": str(self.home / "native")}))
        self.engines = adapters.Engines(self.home, None)
        self.stop = threading.Event()

    def report(self, *_args):
        pass

    def _music_mocks(self, plan=None):
        self.enterContext(patch.object(self.engines, "_require"))
        self.enterContext(patch.object(self.engines, "_planner_available", return_value=plan is not None))

        def write_lyrics(path, stop, *, observe, **_options):
            self.assertIs(stop, self.stop)
            self.assertIsNotNone(plan, "A song with supplied words must skip the optional lyric writer")
            self.planner_request = json.loads(path.read_text(encoding="utf-8"))
            observe("[LM-Phase2] Step 50, 1 active, 50 total codes, 20.0 tok/s")
            observe("[LM-Phase2] Step 100, 1 active, 100 total codes, 20.0 tok/s")
            path.with_name("lyrics0.json").write_text(json.dumps(plan), encoding="utf-8")
            return {"runner": "fixture", "device": "cpu"}

        def render(host, selected, path, output, report, stop, **_options):
            self.assertIs(host, self.engines)
            self.assertIs(stop, self.stop)
            self.assertEqual(selected["ace_version"], "0.1.8")
            self.request = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(self.request["task_type"], "text2music")
            self.assertNotIn("audio_codes", self.request)
            generated_music_fixture(output)

        writer = self.enterContext(patch.object(self.engines, "_run_planner", side_effect=write_lyrics))
        worker = self.enterContext(patch.object(ace018, "render", side_effect=render))
        return writer, worker

    def test_supplied_lyrics_skip_the_writer_and_preserve_language_and_seed(self):
        samples = {
            "en": "I'll follow you", "pl": "Pójdę za tobą", "de": "Ich folge dir", "fr": "Je te suivrai",
            "it": "Ti seguirò", "sv": "Jag följer dig", "es": "Te seguiré",
        }
        writer, worker = self._music_mocks({"lyrics": "Replace those words"})
        for language, lyrics in samples.items():
            with self.subTest(language=language):
                target = self.home / "render" / f"{language}.wav"
                result = self.engines.music({"lyrics": lyrics, "seed": 42, "language": language,
                                             "prompt": "Acoustic guitar"}, target, self.report, self.stop)
                self.assertTrue(target.is_file())
                self.assertEqual(self.request["lyrics"], lyrics)
                self.assertEqual(self.request["vocal_language"], language)
                self.assertEqual(self.request["caption"], "Acoustic guitar")
                self.assertEqual(self.request["duration"], 30)
                self.assertEqual(self.request["seed"], 42)
                self.assertEqual(result["engine"]["seed"], 42)
                self.assertEqual(result["generated_lyrics"], lyrics)
        self.assertEqual(worker.call_count, len(samples))
        writer.assert_not_called()

    def test_generated_lyrics_do_not_turn_text_generation_into_a_cover(self):
        plan = {"duration": 26.24, "caption": "Unrelated", "audio_codes": "10,20", "bpm": 120,
                "vocal_language": "en"}
        writer, worker = self._music_mocks(plan)
        for language, lyrics in [(None, "Hello"), ("auto", "Hello"), ("pl", "Cześć")]:
            with self.subTest(language=language):
                plan["lyrics"] = lyrics
                spec = {"prompt": "Acoustic guitar", "duration": 12}
                if language:
                    spec["language"] = language
                result = self.engines.music(spec, self.home / f"{language}.wav", self.report, self.stop)
                self.assertEqual(self.planner_request["lm_mode"], "generate")
                self.assertEqual(self.planner_request["lm_seed"], self.request["seed"])
                self.assertEqual(self.planner_request["vocal_language"], "pl" if language == "pl" else "")
                self.assertEqual(self.planner_request["caption"], "Acoustic guitar\nWrite all sung lyrics in Polish."
                                 if language == "pl" else "Acoustic guitar")
                self.assertEqual(self.request["caption"], "Acoustic guitar")
                self.assertEqual(self.request["duration"], 12)
                self.assertEqual(self.request["lyrics"], lyrics)
                self.assertEqual(self.request["vocal_language"], "pl" if language == "pl" else "en")
                self.assertEqual(self.request["bpm"], 120)
                self.assertEqual(result["engine"]["lyrics_writer"]["device"], "cpu")
        self.assertEqual(worker.call_count, 3)
        self.assertEqual(writer.call_count, 3)

    def test_instrumental_does_not_send_a_singing_language(self):
        writer, worker = self._music_mocks()
        self.engines.music({"instrumental": True, "language": "pl"}, self.home / "render.wav", self.report, self.stop)
        worker.assert_called_once()
        writer.assert_not_called()
        self.assertEqual(self.request["lyrics"], "[Instrumental]")
        self.assertEqual(self.request["vocal_language"], "unknown")

    def test_style_reference_and_locked_settings_override_lyrics_writer_suggestions(self):
        reference = self.home / "style.wav"
        generated_music_fixture(reference)
        writer, worker = self._music_mocks({"bpm": 125, "keyscale": "A major", "lyrics": "At the first light",
                                             "audio_codes": "12,30", "shift": 1, "seed": 99})
        result = self.engines.music({"prompt": "Acoustic guitar", "duration": 12, "bpm": 101, "keyscale": "D minor",
                                     "music_profile": "compact", "steps": 7, "guidance_scale": 1.4, "seed": 0,
                                     "reference_audio": reference, "shift": 2.5, "retake_variance": .3},
                                    self.home / "render.wav", self.report, self.stop)
        writer.assert_called_once()
        self.assertEqual(worker.call_args.kwargs["reference"], reference)
        self.assertIsNone(worker.call_args.kwargs.get("source"))
        self.assertEqual((self.request["bpm"], self.request["keyscale"]), (101, "D minor"))
        self.assertEqual((self.request["inference_steps"], self.request["guidance_scale"]), (7, 1.0))
        self.assertEqual((self.request["seed"], self.request["shift"]), (0, 2.5))
        self.assertEqual((self.request["retake_variance"], self.request["retake_seed"]), (.3, 1))
        self.assertEqual(result.pop("engine")["requested_guidance"], 1.4)
        self.assertEqual(result, {"bpm": 101, "keyscale": "D minor", "generated_lyrics": "At the first light",
                                  "audio_formats": {"renderer": "FLOAT", "validated": "PCM_16"}})

    def test_music_rejects_lyrics_with_only_cues_and_an_instrumental_plan(self):
        target = self.home / "render.wav"
        writer, worker = self._music_mocks({"lyrics": "[Intro]\n[Instrumental]", "audio_codes": "10,20"})
        with self.assertRaisesRegex(ValueError, "Add words to sing"):
            self.engines.music({"lyrics": "[Verse]\n[Chorus]"}, target, self.report, self.stop)
        writer.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "Could not write lyrics"):
            self.engines.music({"prompt": "Acoustic guitar"}, target, self.report, self.stop)
        writer.assert_called_once()
        worker.assert_not_called()
        self.assertFalse(target.exists())

    def test_missing_lyrics_writer_only_blocks_automatic_lyrics(self):
        writer, worker = self._music_mocks()
        target = self.home / "render.wav"
        with self.assertRaisesRegex(ValueError, "Add lyrics"):
            self.engines.music({"prompt": "Acoustic guitar"}, target, self.report, self.stop)
        writer.assert_not_called()
        worker.assert_not_called()
        self.engines.music({"prompt": "Acoustic guitar", "lyrics": "Cześć"}, target, self.report, self.stop)
        worker.assert_called_once()

    def test_caption_formatting_uses_official_worker_and_preserves_lyrics_and_locked_metadata(self):
        from backend import ace018_formatter

        ace018.root(self.engines).mkdir(parents=True)
        prompt = "Dark Polish folk, two female singers"
        lyrics = "[Verse]\nŚnieg na ścieżce, cisza w górach"
        musical = {"language": "pl", "bpm": 77, "key_scale": "D minor", "time_signature": "3/4"}
        caption = "Two female voices in close harmony above a low fiddle drone"

        def format_prompt(command, *, stop, env, **kwargs):
            self.assertIs(stop, self.stop)
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual(Path(command[1]).name, "ace018_formatter.py")
            request = Path(command[command.index("--request") + 1])
            self.assertNotIn(lyrics, command)
            brief, words, locks, seed, mode, _, _ = ace018_formatter._request(request)
            self.assertEqual(mode, "ace_format")
            self.assertIn(prompt, brief)
            self.assertEqual(words, lyrics)
            self.assertEqual(locks["language"], "pl")
            self.assertEqual(locks["bpm"], 77)
            self.assertEqual(locks["keyscale"], "D minor")
            self.assertEqual(locks["timesignature"], "3")
            self.assertIsInstance(seed, int)
            result = Path(command[command.index("--output") + 1])
            result.write_text(json.dumps({"caption": caption, "language": "en", "duration": 25,
                                          "bpm": 105, "keyscale": "C major", "timesignature": "4"}), encoding="utf-8")

        with (patch.object(ace018, "formatter_device", return_value="cpu"),
              patch.object(ace018, "formatter_available", return_value=True),
              patch.object(ace018, "missing_formatter_files", return_value=[]),
              patch.object(self.engines, "_run_planner") as writer,
              patch.object(ace018, "render") as render,
              patch.object(adapters, "_run", side_effect=format_prompt) as process):
            result = self.engines.rewrite_music_caption(prompt, lyrics, musical, self.stop)
        process.assert_called_once()
        render.assert_not_called()
        writer.assert_not_called()
        self.assertEqual(result["caption"], caption)
        self.assertEqual(result["provider"]["kind"], "ace_format")
        self.assertEqual(result["suggested_metadata"], {})
        self.assertFalse(list(ace018.root(self.engines).glob("ace-format-*")))

    def test_expansion_passes_draft_locks_and_seed_to_the_local_music_lm(self):
        from backend import ace018_formatter

        ace018.root(self.engines).mkdir(parents=True)
        prompt = "Acoustic fiddle"
        sections = ["[Verse - quiet, close]", "[Chorus]"]
        draft = sections[0] + "\nŚnieg na ścieżce"
        musical = {"language": "pl", "bpm": 77, "duration_seconds": 24, "sections": sections,
                   "_workflow": "cover", "_rewrite_seed": 0}
        handler = Mock()
        handler.generate_from_formatted_prompt.return_value = ("Song<|im_end|>", "ok")
        handler.parse_lm_output.return_value = ({"caption": "Warm fiddle", "genres": "folk; acoustic",
                                                 "keyscale": "G major", "bpm": 120}, "")
        handler._extract_lyrics_from_output.return_value = "# Lyrics\n" + draft + "\n[Refren]\nZostań tu"

        def run_formatter(command, *, stop, env, **kwargs):
            self.assertIs(stop, self.stop)
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            self.assertEqual(Path(command[1]), ace018.FORMATTER.resolve())
            request = Path(command[command.index("--request") + 1])
            brief, words, locks, seed, mode, structure, workflow = ace018_formatter._request(request)
            self.assertEqual((mode, workflow, seed, structure), ("ace_expand", "cover", 0, sections))
            self.assertEqual(locks, {"language": "pl", "bpm": 77, "duration": 24})
            response = ace018_formatter._expand(handler, brief, words, locks, structure, workflow)
            output = Path(command[command.index("--output") + 1])
            output.write_text(json.dumps(response), encoding="utf-8")

        with (patch.object(ace018, "formatter_device", return_value="cpu"),
              patch.object(ace018, "formatter_available", return_value=True),
              patch.object(ace018, "missing_formatter_files", return_value=[]),
              patch.object(adapters, "_run", side_effect=run_formatter) as process):
            result = self.engines.expand_music_prompt(prompt, draft, musical, self.stop)
        process.assert_called_once()
        query = handler.build_formatted_prompt_for_inspiration.call_args.kwargs["query"]
        self.assertIn(prompt, query)
        self.assertIn(draft, query)
        self.assertIn("\n".join(sections), query)
        generation = handler.generate_from_formatted_prompt.call_args.kwargs
        self.assertFalse(generation["stop_at_reasoning"])
        self.assertTrue(generation["use_constrained_decoding"])
        self.assertEqual(generation["cfg"]["user_metadata"]["bpm"], 77)
        self.assertEqual(result["provider"]["kind"], "ace_expand")
        self.assertEqual(result["lyrics"], draft + "\n[Chorus]\nZostań tu")
        self.assertEqual(result["tags"][:2], ["folk", "acoustic"])
        self.assertIn("folk", result["caption"])
        self.assertEqual(result["suggested_metadata"], {"key_scale": "G major"})

    def test_expansion_rejects_incomplete_echoed_or_malformed_lyrics(self):
        from backend import ace018_formatter

        handler = Mock()
        handler.parse_lm_output.return_value = ({"caption": "Soft guitar"}, "")
        for raw, sheet in [("truncated", "New words"), ("Song<|im_end|>", "[Verse]\nSame   words"),
                           ("Song<|im_end|>", "[Chorus]"), ("Song<|im_end|>", "New <think>words")]:
            handler.generate_from_formatted_prompt.return_value = (raw, "ok")
            handler._extract_lyrics_from_output.return_value = sheet
            with self.subTest(sheet=sheet), self.assertRaises(ace018_formatter.FormatError):
                ace018_formatter._expand(handler, "Guitar", "Same words", {}, [], "music")

    def test_empty_vocals_get_temporary_sections_only_for_prompt_formatting(self):
        from backend import ace018_formatter

        ace018.root(self.engines).mkdir(parents=True)
        contexts = []

        def format_prompt(command, **kwargs):
            request = Path(command[command.index("--request") + 1])
            _, words, _, _, mode, _, _ = ace018_formatter._request(request)
            contexts.append((mode, words))
            output = Path(command[command.index("--output") + 1])
            output.write_text('{"caption":"Subtle strings", "bpm":84, "timesignature":"6", "lyrics":"New words"}',
                              encoding="utf-8")

        with (patch.object(ace018, "formatter_device", return_value="cpu"),
              patch.object(ace018, "formatter_available", return_value=True),
              patch.object(ace018, "missing_formatter_files", return_value=[]),
              patch.object(adapters, "_run", side_effect=format_prompt)):
            for lyrics in ("", "[Instrumental]"):
                result = self.engines.rewrite_music_caption("Strings", lyrics, {}, self.stop)
                self.assertNotIn("lyrics", result)
                self.assertEqual(result["suggested_metadata"], {"bpm": 84, "time_signature": "6/8"})
            self.assertEqual(self.engines.expand_music_prompt("Strings", "", {}, self.stop)["lyrics"], "New words")
            self.assertNotIn("lyrics", self.engines.expand_music_prompt("Strings", "[Instrumental]", {}, self.stop))
        self.assertEqual(contexts, [("ace_format", "[Verse]\n[Chorus]"), ("ace_format", "[Instrumental]"),
                                    ("ace_expand", ""), ("ace_format", "[Instrumental]")])

    def test_music_progress_advances_through_planning_and_denoising(self):
        progress = []
        target = self.home / "render.wav"

        def render(command, *, observe, **_kwargs):
            self.assertEqual(Path(command[1]), ace018.WORKER.resolve())
            self.assertEqual(command[command.index("--device") + 1], "cpu")
            self.assertEqual(command[command.index("--model") + 1], "acestep-v15-base")
            for step in [10, 30, 20, 30, 60, 75, 100]:
                observe(f"ACE018_PROGRESS {step}")
            generated_music_fixture(Path(command[command.index("--output") + 1]))

        def write(path, stop, *, observe, **_kwargs):
            observe("[LM-Phase2] Step 100, 1 active, 100 total codes, 20.0 tok/s")
            path.with_name("lyrics0.json").write_text(json.dumps({"lyrics": "Pójdę za tobą"}), encoding="utf-8")
            return {"runner": "fixture", "device": "cpu"}

        with (patch.object(self.engines, "_require"), patch.object(self.engines, "_planner_available", return_value=True),
              patch.object(self.engines, "_run_planner", side_effect=write),
              patch.object(adapters, "_run", side_effect=render)):
            self.engines.music({"prompt": "Acoustic guitar", "music_profile": "base", "device": "cpu"},
                               target, lambda *event: progress.append(event), self.stop)
        percentages = [percent for _, percent, _ in progress]
        self.assertEqual(percentages, sorted(percentages))
        self.assertGreater(len(set(percentages)), 6)
        self.assertEqual(percentages[-1], 98)

    def test_distorted_music_is_rejected_before_publication(self):
        import numpy as np

        with patch.object(self.engines, "_require"), patch.object(ace018, "render") as process:
            biased = np.tile([[.73, .46], [.70, .44]], (4096, 1))
            process.side_effect = lambda *args, **_kwargs: generated_music_fixture(args[3], biased)
            target = self.home / "render.wav"
            with self.assertRaisesRegex(RuntimeError, "silent or distorted music"):
                self.engines.music({"instrumental": True}, target, self.report, self.stop)
            self.assertFalse(target.exists())

    def test_float_music_is_attenuated_before_pcm_export_only_when_needed(self):
        import numpy as np
        import soundfile as sf

        target = self.home / "render.wav"
        with patch.object(self.engines, "_require"), patch.object(ace018, "render") as process:
            for last_sample in (.2, 1.4):
                with self.subTest(last_sample=last_sample):
                    samples = np.tile([[.2, .15], [-.2, -.15]], (20000, 1))
                    samples[-1] = [-last_sample, last_sample / 2]
                    process.side_effect = lambda *args, **_kwargs: generated_music_fixture(args[3], samples)
                    self.engines.music({"instrumental": True}, target, self.report, self.stop)
                    info = sf.info(target)
                    self.assertEqual((info.samplerate, info.channels, info.subtype, info.frames),
                                     (48000, 2, "PCM_16", len(samples)))
                    rendered, _ = sf.read(target)
                    expected_gain = min(1, 10 ** (-1 / 20) / last_sample)
                    np.testing.assert_allclose(rendered, samples * expected_gain, atol=1 / 32768, rtol=0)
                    self.assertLessEqual(np.max(np.abs(rendered)), 10 ** (-1 / 20) + 1 / 32768)

    def test_pcm24_music_preserves_quiet_detail_and_is_a_valid_music_checkpoint(self):
        import numpy as np
        import soundfile as sf

        source, target = self.home / "native.wav", self.home / "precision.wav"
        clock = np.arange(65536)
        strong = .14 * np.sin(clock / 22)
        quiet = np.full_like(strong, 2 / 8388608)
        audio = np.column_stack((strong, quiet)).astype(np.float32)
        sf.write(source, audio, 48000, subtype="FLOAT")
        adapters._write_generated_music(source, target, self.stop, subtype="PCM_24")
        assert sf.info(target).subtype == "PCM_24"
        assert adapters._checked_music(target, self.stop) == target
        decoded, rate = sf.read(target)
        assert rate == 48000 and len(decoded) == len(audio)
        np.testing.assert_array_equal(decoded[:, 1], quiet)

    def test_nonfinite_generated_music_does_not_publish(self):
        import numpy as np

        target = self.home / "render.wav"
        with patch.object(self.engines, "_require"), patch.object(ace018, "render") as process:
            for invalid in (np.nan, np.inf):
                with self.subTest(invalid=invalid):
                    samples = np.tile([[.2, .15], [-.2, -.15]], (4096, 1))
                    samples[-1, 1] = invalid
                    process.side_effect = lambda *args, **_kwargs: generated_music_fixture(args[3], samples)
                    with self.assertRaisesRegex(RuntimeError, "invalid music samples"):
                        self.engines.music({"instrumental": True}, target, self.report, self.stop)
                    self.assertFalse(target.exists())

    def test_conversion_uses_singing_checkpoint_and_does_not_request_gpu_from_vulkan(self):
        with patch.object(self.engines, "_require") as require, patch.object(adapters, "_run") as process:
            def seed(command, **kwargs):
                self.assertEqual(kwargs["env"]["HF_HUB_OFFLINE"], "1")
                if command[1:3] == ["-c", adapters.SEED_AUDIO_VALIDATION]:
                    self.assertTrue(Path(command[-1]).is_file())
                    return
                self.assertEqual(command[1:3], ["-c", adapters.SEED_CPU_ENTRY])
                self.assertEqual(command[command.index("--f0-condition") + 1], "True")
                self.assertEqual(command[command.index("--auto-f0-adjust") + 1], "False")
                self.assertEqual(command[command.index("--fp16") + 1], "False")
                self.assertEqual(Path(command[command.index("--checkpoint") + 1]).name, adapters.SEED_CHECKPOINT)
                silence(Path(command[command.index("--output") + 1]) / "vc_sung_voice_1.0_30_0.7.wav")

            process.side_effect = seed
            target = self.home / "take.wav"
            self.engines.convert(self.home / "sung.track.wav", self.home / "voice.wav", target,
                                 {"device": "vulkan"}, self.report, self.stop)
            require.assert_called_once_with("seed-vc", "cpu")
            self.assertTrue(target.is_file())

    def test_conversion_guard_leaves_invalid_audio_unpublished(self):
        with patch.object(self.engines, "_require"), patch.object(adapters, "_run") as process:
            def seed(command, **_kwargs):
                if command[1:3] == ["-c", adapters.SEED_AUDIO_VALIDATION]:
                    raise RuntimeError("The voice model returned invalid audio.")
                silence(Path(command[command.index("--output") + 1]) / "vc_guide_take_1.0_30_0.7.wav")

            process.side_effect = seed
            target = self.home / "take.wav"
            with self.assertRaisesRegex(RuntimeError, "invalid audio"):
                self.engines.convert(self.home / "guide.wav", self.home / "take.wav", target, {}, self.report, self.stop)
            self.assertFalse(target.exists())

    def test_polish_accent_uses_only_v2_and_aligns_before_publication(self):
        self.engines.ffmpeg = "ffmpeg"
        guide, reference, target = (self.home / name for name in ("guide.wav", "ref.wav", "output.wav"))
        music_fixture(guide)
        music_fixture(reference)

        def process(command, **options):
            if command[1:3] == ["-c", adapters.SEED_ACCENT_ENTRY]:
                self.assertEqual(options["env"]["HF_HUB_OFFLINE"], "1")
                self.assertEqual(options["env"]["TORCH_FORCE_WEIGHTS_ONLY_LOAD"], "1")
                self.assertEqual(command[3], str(self.home / "models/seed-vc-accent"))
                self.assertEqual(command[-2:], ["cpu", "42"])
                music_fixture(Path(command[-3]))
            elif command[0] == "ffmpeg":
                self.assertIn("atempo=1.00000000,aresample=48000,apad,atrim=end_sample=65536", command)
                music_fixture(Path(command[-1]))
            else:
                self.assertEqual(command[1:3], ["-c", adapters.SEED_AUDIO_VALIDATION])
                self.assertFalse(target.exists())

        with patch.object(self.engines, "_require") as require, patch.object(adapters, "_run", side_effect=process):
            self.engines.convert(guide, reference, target, {"accent_conversion": True, "seed": 42},
                                 self.report, self.stop)
            require.assert_called_once_with("seed-vc-accent", "cpu")
        self.assertTrue(target.is_file())

    def test_polish_accent_rejects_large_word_timing_changes_without_export(self):
        self.engines.ffmpeg = "ffmpeg"
        guide, reference, target = (self.home / name for name in ("guide.wav", "ref.wav", "output.wav"))
        music_fixture(guide)
        music_fixture(reference)

        def shortened(command, **_options):
            self.assertEqual(command[1:3], ["-c", adapters.SEED_ACCENT_ENTRY])
            silence(Path(command[-3]))

        with patch.object(self.engines, "_require"), patch.object(adapters, "_run", side_effect=shortened):
            with self.assertRaisesRegex(RuntimeError, "changed the clip's length too much"):
                self.engines.convert(guide, reference, target, {"accent_conversion": True}, self.report, self.stop)
        self.assertFalse(target.exists())

    @unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("soundfile"),
                         "requires the Seed-VC audio validation libraries")
    def test_conversion_guard_rejects_finite_silent_and_clipped_audio(self):
        path = self.home / "render.wav"
        for samples, usable in [([0] * 2048, False), ([-32768] * 2048, False),
                                ([32767, -32768] * 1024, False), ([4000, -4000] * 1024, True)]:
            with wave.open(str(path), "wb") as stream:
                stream.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
                stream.writeframes(struct.pack("<2048h", *samples))
            command = [sys.executable, "-c", adapters.SEED_AUDIO_VALIDATION, str(path)]
            options = dict(cwd=self.home, env=os.environ.copy(), stop=self.stop, label="Converted audio check", timeout=30)
            if usable:
                adapters._run(command, **options)
            else:
                with self.assertRaisesRegex(RuntimeError, "silent or severely distorted"):
                    adapters._run(command, **options)

    def test_roformer_uses_winning_window_and_aligned_complement(self):
        import numpy as np
        from scipy.signal import resample_poly
        import soundfile as sf

        source = self.home / "guide.wav"
        mix = np.random.default_rng(12).uniform(-.3, .3, (48000 * 8 + 232, 2)).astype("float32")
        sf.write(source, mix, 48000, subtype="FLOAT")
        attempts = []

        def separate(command, *, cwd, env, **_kwargs):
            self.assertEqual(command[-4:], ["--chunk-size", "352800", "--overlap", "2"])
            self.assertEqual((cwd / command[1]).resolve(), self.engines._roformer_model())
            device = Path(command[0]).parent.name
            attempts.append(device)
            if device == "vulkan":
                raise adapters.WorkerFailure("Fixture GPU driver error", "device")
            self.assertEqual(env["BSR_FORCE_CPU"], "1")
            audio, rate = sf.read(cwd / command[2], dtype="float32")
            self.assertEqual(rate, 44100)
            self.assertTrue(np.allclose(audio, resample_poly(mix, 147, 160, axis=0), atol=1e-7, rtol=0))
            sf.write(cwd / command[3], audio * .5, rate, subtype="FLOAT")

        with (patch.object(self.engines, "_require"), patch.object(self.engines, "_roformer_tool_ready", return_value=True),
              patch.object(adapters, "_run", side_effect=separate)):
            vocal, backing = self.engines.separate(source, self.home / "stems", self.report, self.stop)
        self.assertEqual(attempts, ["vulkan", "cpu"])
        vocals, rate = sf.read(vocal, dtype="float32")
        self.assertEqual(rate, 44100)
        accompaniment, rate = sf.read(backing, dtype="float32")
        self.assertEqual((rate, len(accompaniment)), (48000, len(mix)))
        reconstruction = accompaniment + resample_poly(vocals, 160, 147, axis=0)[:len(mix)]
        self.assertTrue(np.allclose(reconstruction, mix, atol=1e-7, rtol=0))

    def test_frcrn_windows_keep_stereo_samples_on_the_timeline(self):
        import numpy as np

        original = np.random.default_rng(22).uniform(-.25, .25, (16000 * 13 + 1, 2)).astype("float32")
        windows = []
        clean = adapters._frcrn_windows(original, lambda samples: samples * .25,
                                        lambda index, total: windows.append((index, total)))
        self.assertEqual(windows, [(1, 3), (2, 3), (3, 3)])
        np.testing.assert_allclose(clean, original * .25, atol=1e-8, rtol=0)

    def test_frcrn_validates_the_stem_before_publishing_the_worker_output(self):
        source = self.home / "vocal.wav"
        target = self.home / "prepared.wav"
        music_fixture(source)
        progress = []

        def worker(command, *, env, observe, **_kwargs):
            self.assertEqual(command[-4:-3], ["--frcrn-worker"])
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "-1")
            self.assertEqual(env["TORCH_FORCE_WEIGHTS_ONLY_LOAD"], "1")
            observe("FRCRN_WINDOW 1 2")
            Path(command[-1]).write_bytes(source.read_bytes())

        with (patch.object(self.engines, "_require") as require,
              patch.object(adapters, "_run", side_effect=worker)):
            self.engines._clean_frcrn_legacy(source, target, lambda *update: progress.append(update), self.stop)
        require.assert_called_once_with(adapters.FRCRN_ENGINE, "cpu")
        self.assertEqual(source.read_bytes(), target.read_bytes())
        self.assertEqual([(stage, value) for stage, value, _ in progress],
                         [("cleanup", 0), ("cleanup", 50), ("cleanup", 100)])

        def bad_worker(command, **_kwargs):
            silence(Path(command[-1]))

        with (patch.object(self.engines, "_require"),
              patch.object(adapters, "_run", side_effect=bad_worker)):
            with self.assertRaisesRegex(RuntimeError, "original vocal timing"):
                self.engines._clean_frcrn_legacy(source, target, self.report, self.stop)
        self.assertEqual(source.read_bytes(), target.read_bytes())

    def test_download_rejects_invalid_hash_and_removes_partial(self):
        target = self.home / "model"
        with patch.object(adapters, "urlopen", return_value=AssetResponse(b"bad")):
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                adapters._download("https://huggingface.co/test", target, adapters.Weight("model", 3, "ff"),
                                   self.report, self.stop)
        self.assertFalse(target.exists())
        self.assertFalse(list(self.home.glob("*.part")))

        content = b"good"
        target.write_bytes(b"fake")
        with patch.object(adapters, "urlopen", return_value=AssetResponse(content)):
            adapters._download("https://huggingface.co/test", target,
                               adapters.Weight("model", 4, hashlib.sha256(content).hexdigest()), self.report, self.stop)
        self.assertEqual(target.read_bytes(), content)

    def test_validated_range_recovers_an_interrupted_download(self):
        content = b"verified model data"
        target = self.home / "model"
        weight = adapters.Weight(target.name, len(content), hashlib.sha256(content).hexdigest())
        partial = target.with_name(f"{target.name}.{weight.sha256}.part")
        partial.write_bytes(content[:5])
        response = AssetResponse(content[5:])
        response.status = 206
        response.headers = {"Content-Range": f"bytes 5-{len(content) - 1}/{len(content)}"}
        with patch.object(adapters, "urlopen", return_value=response) as request:
            adapters._download("https://huggingface.co/test", target, weight, self.report, self.stop)
        self.assertEqual(request.call_args.args[0].get_header("Range"), "bytes=5-")
        self.assertEqual(target.read_bytes(), content)
        self.assertFalse(partial.exists())

    def test_mismatched_content_range_restarts_instead_of_appending(self):
        content = b"verified model data"
        target = self.home / "model"
        weight = adapters.Weight(target.name, len(content), hashlib.sha256(content).hexdigest())
        partial = target.with_name(f"{target.name}.{weight.sha256}.part")
        partial.write_bytes(b"xxxxx")
        wrong = AssetResponse(content[7:])
        wrong.status = 206
        wrong.headers = {"Content-Range": f"bytes 7-{len(content) - 1}/{len(content)}"}
        with patch.object(adapters, "urlopen", side_effect=(wrong, AssetResponse(content))) as request:
            adapters._download("https://huggingface.co/test", target, weight, self.report, self.stop)
        self.assertEqual(request.call_count, 2)
        self.assertIsNone(request.call_args.args[0].get_header("Range"))
        self.assertEqual(target.read_bytes(), content)

    def test_quality_profile_enables_guidance_and_validates_native_accompaniment(self):
        with patch.object(self.engines, "_require"):
            selected = self.engines.validate_music_profile({"music_profile": "xl-base", "accompaniment_mode": "complete",
                                                           "guidance_scale": 4, "steps": 27}, "vocal2bgm")
            with self.assertRaisesRegex(ValueError, "Native accompaniment"):
                self.engines.validate_music_profile({"music_profile": "xl-sft", "accompaniment_mode": "complete"}, "vocal2bgm")
        self.assertEqual(selected["checkpoint"], "acestep-v15-xl-base")
        self.assertEqual(selected["ace_version"], "0.1.8")
        self.assertEqual(selected["guidance_scale"], 4)
        self.assertEqual(selected["steps"], 27)
        self.assertEqual(selected["solver"], "euler")

    def test_failed_worker_reports_the_actual_device_error_and_keeps_the_old_render(self):
        target = self.home / "render.wav"
        target.write_bytes(b"previous render")

        def fail(command, *, observe, env, **_kwargs):
            self.assertEqual(command[command.index("--device") + 1], "cuda")
            self.assertEqual(env["PYTHONPATH"], str(ace018.root(self.engines) / "source"))
            observe("ACE018_ERROR The requested CUDA device is unavailable.")
            raise adapters.WorkerFailure("Worker stopped.", "device", 1, "worker diagnostics")

        with (patch.object(self.engines, "_require"), patch.object(adapters, "_run", side_effect=fail),
              self.assertRaisesRegex(adapters.WorkerFailure, "CUDA device is unavailable") as failure):
            self.engines.music({"instrumental": True, "device": "cuda"}, target, self.report, self.stop)
        self.assertEqual((failure.exception.reason, failure.exception.returncode), ("device", 1))
        self.assertEqual(failure.exception.diagnostic_tail, "worker diagnostics")
        self.assertEqual(target.read_bytes(), b"previous render")

    def test_preparation_stage_identity_uses_actual_weights_and_singer_options(self):
        engine = adapters.vocal_split.ENGINE
        _, path, _ = next(adapters.vocal_split._assets(self.engines.models))
        path.parent.mkdir(parents=True)
        path.write_bytes(b"first model file")
        first = self.engines.stage_identity(engine, {"singers": 2})
        path.write_bytes(b"changed weights")
        second = self.engines.stage_identity(engine, {"singers": 3})
        self.assertNotEqual(first["assets"][0]["sha256"], second["assets"][0]["sha256"])
        self.assertEqual(second["settings"]["singers"], 3)
        for kind in (adapters.ENHANCEMENT_ENGINE, adapters.DEFAULT_RESTORATION, "apollo", "storm"):
            identity = self.engines.stage_identity(kind, {})
            self.assertEqual(identity["engine"], kind)
            self.assertTrue(identity.get("revision") or identity.get("source_revision"))
            self.assertTrue(identity["assets"])

    def test_seed_session_reuses_model_load_for_two_sections(self):
        root = self.engines._seed_dir()
        root.mkdir(parents=True)
        (root / "torch.py").write_text("def manual_seed(_value): pass\n", encoding="utf-8")
        (root / "inference.py").write_text('''
from pathlib import Path
import shutil
from types import SimpleNamespace

def read_audio(path, **_kwargs):
    with Path("audio-loads.txt").open("a") as output:
        output.write(Path(path).name + "\\n")
    return None, 44100

def embed(_features):
    with Path("embeddings.txt").open("a") as output:
        output.write("embedded\\n")
    return 1

librosa = SimpleNamespace(load=read_audio)

def load_models(_args):
    with Path("loads.txt").open("a") as output:
        output.write("loaded\\n")
    return None, None, None, None, embed, None, None

def main(args):
    _, _, _, _, speaker, _, _ = load_models(args)
    librosa.load(args.source, sr=44100)
    librosa.load(args.target, sr=44100)
    speaker(None)
    filename = f"vc_{Path(args.source).stem}_{Path(args.target).stem}_1.0_{args.diffusion_steps}_{args.inference_cfg_rate}.wav"
    shutil.copyfile(args.source, Path(args.output) / filename)
''', encoding="utf-8")
        source, reference = self.home / "source.wav", self.home / "reference.wav"
        music_fixture(source)
        music_fixture(reference)
        spec = {"conversion_steps": 40, "seed": 12}
        with (patch.object(self.engines, "_require"), patch.object(self.engines, "_python", return_value=Path(sys.executable)),
              patch.object(adapters, "SEED_CPU_PRECISION", "")):
            with self.engines.conversion_session(spec, self.stop) as convert:
                one, two = self.home / "one.wav", self.home / "two.wav"
                convert(source, reference, one, spec, self.report, self.stop)
                convert(source, reference, two, spec, self.report, self.stop)
        self.assertEqual(one.read_bytes(), two.read_bytes())
        self.assertEqual((root / "loads.txt").read_text(encoding="utf-8").splitlines(), ["loaded"])
        self.assertEqual((root / "audio-loads.txt").read_text(encoding="utf-8").splitlines(),
                         ["source.wav", "reference.wav", "source.wav"])
        self.assertEqual((root / "embeddings.txt").read_text(encoding="utf-8").splitlines(), ["embedded"])

    def test_process_report_is_delivered_on_calling_thread(self):
        observed = []
        adapters._run([sys.executable, "-c", "print('stem progress')"], cwd=self.home, env=os.environ.copy(),
                      stop=self.stop, label="Test process", timeout=5,
                      observe=lambda line: observed.append((line.strip(), threading.get_ident())))
        self.assertEqual(observed, [("stem progress", threading.get_ident())])

    def test_previous_cpu_libraries_show_setup_needed_until_repaired(self):
        self.engines.runtime.mkdir()
        python = self.home / "isolated-python"
        python.touch()
        self.engines._settings_path("seed-vc").write_text(json.dumps({"device": "cpu"}), encoding="utf-8")
        with patch.object(self.engines, "_python", return_value=python):
            self.assertFalse(self.engines._python_ready("seed-vc", "cpu"))
            self.engines._remember("seed-vc", "cpu")
            self.assertTrue(self.engines._python_ready("seed-vc", "cpu"))

    def test_saved_gpu_preference_is_not_ready_after_device_disappears(self):
        self.engines.runtime.mkdir()
        self.engines._remember("seed-vc", "cuda")
        with patch.object(self.engines, "_python_ready", return_value=True), \
             patch.object(adapters, "_present", return_value=True), \
             patch.object(adapters, "_cuda_available", return_value=False):
            entry = next(item for item in self.engines.catalog() if item["id"] == "seed-vc")
        self.assertEqual(entry["device"], "cuda")
        self.assertFalse(entry["ready"])
        self.assertIn("device is unavailable", entry["message"])

    def test_setup_uses_shared_language_model_without_a_second_writer_download(self):
        with (patch.object(ace018, "install", return_value={"verified": True}),
              patch.object(ace018, "install_formatter") as setup,
              patch.object(adapters, "_download") as extra):
            verified = self.engines._install_ace("cpu", self.report, self.stop)
        self.assertTrue(verified["verified"])
        setup.assert_called_once_with(self.engines, self.report, self.stop)
        extra.assert_not_called()

    def test_lyrics_only_keeps_good_words_even_without_a_rewritten_caption(self):
        from backend import ace018_formatter

        handler = Mock()
        handler.generate_from_formatted_prompt.return_value = ("Song<|im_end|>", "ok")
        handler.parse_lm_output.return_value = ({"bpm": 96, "language": "pl"}, "")
        handler._extract_lyrics_from_output.return_value = "[Verse]\nJeśli chcesz"
        result = ace018_formatter._expand(handler, "Folk", "", {}, [], "music", lyrics_only=True)
        self.assertEqual(result, {"lyrics": "[Verse]\nJeśli chcesz", "bpm": 96, "language": "pl"})

    def test_formatter_failures_give_a_safe_recovery_action(self):
        failure = adapters.WorkerFailure("private details", "worker_exit", 1, "ACE018_FORMAT_ERROR memory\n")
        with (patch.object(ace018, "formatter_available", return_value=True),
              patch.object(ace018, "formatter_device", return_value="cpu"),
              patch.object(ace018, "missing_formatter_files", return_value=[]),
              patch.object(adapters, "_run", side_effect=failure)):
            ace018.root(self.engines).mkdir(parents=True, exist_ok=True)
            with self.assertRaisesRegex(adapters.WorkerFailure, "Free some memory") as error:
                self.engines.expand_music_prompt("Folk", "", {"_lyrics_only": True}, self.stop)
            self.assertEqual(error.exception.reason, "memory")
            self.assertFalse(self.engines.music_busy())

    def test_native_lyrics_are_saved_before_diffusion_and_cannot_change_locked_fields(self):
        legacy, render = self._music_mocks({"lyrics": "Wrong writer"})
        plan = {"caption": "Unrelated", "lyrics": "[Verse]\nŚnieg na polach", "audio_codes": "10,20",
                "suggested_metadata": {"bpm": 160, "time_signature": "3/4", "language": "en", "key_scale": "C major"}}
        spec = {"prompt": "Fiddle in D minor", "duration": 30, "bpm": 70, "language": "pl", "seed": 0}
        checkpoint = self.home / "lyrics-plan.json"
        report = Mock()

        def run():
            return self.engines.music(spec, self.home / "render.wav", report, self.stop, lyric_checkpoint=checkpoint)

        with (patch.object(self.engines, "formatter_available", return_value=True),
              patch.object(self.engines, "expand_music_prompt", return_value=plan) as expand):
            normal = render.side_effect
            render.side_effect = RuntimeError("Interrupted diffusion")
            with self.assertRaisesRegex(RuntimeError, "Interrupted diffusion"):
                run()
            self.assertTrue(checkpoint.is_file())
            self.assertNotIn("audio_codes", checkpoint.read_text(encoding="utf-8"))
            self.assertEqual(expand.call_args.args[2]["_rewrite_seed"], 0)
            render.side_effect = normal
            result = run()
            expand.assert_called_once()
            self.assertTrue(result["engine"]["lyrics_writer"]["reused"])
            self.assertEqual(self.request["caption"], spec["prompt"])
            self.assertEqual(self.request["lyrics"], plan["lyrics"])
            self.assertEqual((self.request["keyscale"], self.request["vocal_language"],
                              self.request["bpm"], self.request["timesignature"]), ("D minor", "pl", 70, "3"))
            spec["seed"] = 2
            self.assertFalse(run()["engine"]["lyrics_writer"]["reused"])
            checkpoint.write_text("invalid cache", encoding="utf-8")
            run()
            self.assertEqual(expand.call_count, 3)
            spec["instrumental"] = True
            run()
            self.assertEqual(expand.call_count, 3)
            legacy.assert_not_called()

    def test_device_schedule_reports_the_native_count_and_ignores_impossible_counts(self):
        def run(command, *, observe, **kwargs):
            observe("ACE018_SCHEDULE 15 12\n")
            observe("ACE018_SCHEDULE 0 0")
            observe("ACE018_SCHEDULE 16 17")

        selected = {"profile": "base", "device": "cpu", "steps": 32, "solver": "euler",
                    "checkpoint": ace018.PROFILES["base"]}
        with patch.object(adapters, "_run", side_effect=run):
            result = ace018.render(self.engines, selected, self.home / "request.json", self.home / "out.wav",
                                   self.report, self.stop)
        self.assertEqual(result, {"effective_steps": 15, "effective_source_strength": .8})

    def test_fast_profile_rejects_unreachable_steps_before_loading(self):
        with patch.object(self.engines, "_require") as load:
            with self.assertRaisesRegex(ValueError, "1 to 8"):
                self.engines.validate_music_profile({"music_profile": "compact", "steps": 9})
            load.assert_not_called()
