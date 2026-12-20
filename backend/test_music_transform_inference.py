import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from backend import ace018, music_transform_inference as inference


RECIPE = {"kind": "cover", "prompt": "Bossa nova trio", "seed": 726, "duration": 12.5,
          "steps": 8, "keyscale": "C minor", "bpm": 96, "timesignature": "4", "language": "pl"}
COMPACT = {"profile": "compact", "checkpoint": ace018.PROFILES["compact"], "steps": 8, "guidance_scale": 1,
           "solver": "euler", "device": "cpu", "ace_version": "0.1.8"}
BASE = {**COMPACT, "profile": "xl-base", "checkpoint": ace018.PROFILES["xl-base"], "steps": 32,
        "guidance_scale": 5.0}


class InferenceRequestTests(unittest.TestCase):
    def test_cover_and_mashup_use_ordinary_source_conditioning(self):
        for kind in ("cover", "mashup"):
            with self.subTest(kind=kind):
                request, method = inference._request({**RECIPE, "kind": kind, "lyrics": "Śpiewam",
                                                       "strength": 0.0}, COMPACT)
                self.assertEqual(method, "cover")
                self.assertEqual(request["task_type"], "cover")
                self.assertEqual(request["audio_cover_strength"], 0)
                tiny, _ = inference._request({**RECIPE, "kind": kind, "strength": .01}, COMPACT)
                self.assertEqual(tiny["audio_cover_strength"], .125)
                self.assertEqual(request["seed"], 726)
                self.assertEqual(request["vocal_language"], "pl")
                self.assertEqual(request["lyrics"], "Śpiewam")
                self.assertEqual(request["bpm"], 96)
                self.assertEqual(request["keyscale"], "C minor")
                self.assertEqual(request["timesignature"], "4")
                self.assertEqual(request["synth_model"], COMPACT["checkpoint"])
                self.assertEqual(request["synth_model"], "acestep-v15-turbo")
                self.assertEqual(request["output_format"], "wav32")
                self.assertNotIn("audio_codes", request)

    def test_source_blend_reduces_steps_before_minimum_influence_is_applied(self):
        for kind in ("cover", "mashup"):
            with self.subTest(kind=kind):
                # At shift 3, the final two Turbo timesteps are 0.5 and 0.3.
                recipe = {**RECIPE, "kind": kind, "shift": 3, "cover_noise_strength": .5}
                tiny, _ = inference._request({**recipe, "strength": .01}, COMPACT)
                self.assertEqual(tiny["audio_cover_strength"], .5)
                zero, _ = inference._request({**recipe, "strength": 0}, COMPACT)
                self.assertEqual(zero["audio_cover_strength"], 0)
                self.assertEqual(zero["cover_noise_strength"], .5)

    def test_flow_edit_preserves_original_and_target_descriptions_separately(self):
        for kind in ("cover", "mashup"):
            with self.subTest(kind=kind):
                recipe = {**RECIPE, "kind": kind, "strength": .4, "flow_edit_morph": True,
                          "flow_edit_source_caption": "Acoustic duet", "flow_edit_source_lyrics": "Jeszcze raz",
                          "lyrics": "Jeszcze dziś", "flow_edit_n_min": .25, "flow_edit_n_max": .75,
                          "flow_edit_n_avg": 2}
                request, _ = inference._request(recipe, BASE)
                for name in ("flow_edit_morph", "flow_edit_source_caption", "flow_edit_source_lyrics",
                             "flow_edit_n_min", "flow_edit_n_max", "flow_edit_n_avg", "lyrics"):
                    self.assertEqual(request[name], recipe[name])
                self.assertEqual(request["caption"], recipe["prompt"])
                self.assertEqual(request["audio_cover_strength"], 1)
                with self.assertRaisesRegex(ValueError, "Flow Edit"):
                    inference._request({**recipe, "cover_noise_strength": .1}, BASE)

    def test_repaint_passes_mask_inside_its_context(self):
        recipe = {**RECIPE, "kind": "repaint", "start_time": 2.4, "end_time": 7.3, "strength": .2,
                  "prompt": "", "lyrics": "New verse"}
        request, method = inference._request(recipe, COMPACT)
        self.assertEqual((method, request["repainting_start"], request["repainting_end"]), ("repaint", 2.4, 7.3))
        self.assertEqual(request["chunk_mask_mode"], "explicit")
        self.assertEqual(request["repaint_strength"], .2)
        self.assertIn("original arrangement", request["caption"])
        self.assertNotIn("audio_cover_strength", request)
        with self.assertRaisesRegex(ValueError, "within the prepared reference"):
            inference._request({**recipe, "end_time": 12.6}, COMPACT)

    def test_backing_uses_turbo_instrumental_unless_base_is_configured(self):
        recipe = {**RECIPE, "kind": "vocal2bgm", "timing_cues": "00:07 chorus", "lyrics": "Wait for Sunday",
                  "prompt": "Jazz drums and bass"}
        request, method = inference._request({**recipe, "accompaniment_mode": "guide"}, COMPACT)
        self.assertEqual((method, request["task_type"], request["lyrics"]), ("instrumental_guide", "cover", "[Instrumental]"))
        self.assertTrue(request["caption"].startswith(recipe["prompt"]))
        self.assertEqual(request["audio_cover_strength"], .25)
        self.assertIn("00:07 chorus", request["caption"])
        self.assertNotIn("Wait for Sunday", request["caption"])
        with_sections, _ = inference._request({**recipe, "accompaniment_mode": "guide",
                                               "lyrics": "[Verse]\nWait for Sunday\n[Chorus]\nSing!"}, COMPACT)
        self.assertIn("Verse, Chorus", with_sections["caption"])
        self.assertNotIn("Wait for Sunday", with_sections["caption"])
        self.assertIn(recipe["timing_cues"], with_sections["caption_without_extras"])
        self.assertEqual(with_sections["caption_without_extras"], with_sections["caption"].split(" Arrangement:")[0])
        base, method = inference._request({**recipe, "accompaniment_mode": "complete"}, BASE)
        self.assertEqual((method, base["task_type"], base["track"]), ("complete", "complete", "DRUMS | BASS"))
        self.assertEqual(base["synth_model"], BASE["checkpoint"])
        self.assertEqual((base["inference_steps"], base["solver"], base["guidance_scale"]), (32, "euler", 5.0))
        self.assertEqual((base["lyrics"], base["vocal_language"]), ("Wait for Sunday", "pl"))
        self.assertNotIn("audio_cover_strength", base)

    def test_backing_styles_are_distinct_and_zero_disables_source_conditioning(self):
        for prompt in ("Hardstyle, pitched kicks and supersaws", "Latin disco, congas and trumpets",
                       "Melodic death metal, twin electric guitars"):
            with self.subTest(prompt=prompt):
                recipe = {**RECIPE, "kind": "vocal2bgm", "prompt": prompt, "strength": 0}
                request, _ = inference._request(recipe, COMPACT)
                self.assertEqual(request["caption"].split(". ", 1)[0], prompt)
                self.assertEqual(request["audio_cover_strength"], 0)
                self.assertEqual(request["seed"], RECIPE["seed"])
                self.assertEqual(request["bpm"], RECIPE["bpm"])

    def test_backing_completion_routes_instruments_from_style_not_timing_cues(self):
        recipe = {**RECIPE, "kind": "vocal2bgm", "prompt": "Latin disco, congas, trumpets and clean guitars",
                  "timing_cues": " ".join(f"{i}:00 Chorus after the strings stop." for i in range(12))}
        request, _ = inference._request({**recipe, "accompaniment_mode": "complete"}, BASE)
        self.assertEqual(request["track"], "GUITAR | PERCUSSION | BRASS")
        self.assertIn(recipe["timing_cues"], request["caption"])

    def test_accompaniment_tracks_respect_polish_negation_and_explicit_choices(self):
        caption = "Melodyjny death metal, gitary elektryczne i perkusja. Bez trąbek."
        self.assertEqual(inference.accompaniment_tracks(caption), ["drums", "guitar"])
        self.assertNotIn("brass", inference.accompaniment_tracks("No brass or horns, with electric guitars"))
        self.assertIn("synth", inference.accompaniment_tracks("Hardstyle, distorted kicks and supersaw lead"))
        recipe = {**RECIPE, "kind": "vocal2bgm", "prompt": caption, "accompaniment_mode": "complete",
                  "accompaniment_tracks": ["guitar", "strings"]}
        request, _ = inference._request(recipe, BASE)
        self.assertEqual(request["track"], "GUITAR | STRINGS")
        with self.assertRaisesRegex(ValueError, "supported accompaniment instruments"):
            inference._request({**recipe, "accompaniment_tracks": ["vocals"]}, BASE)

    def test_duration_cap_applies_to_the_inference_clock(self):
        from backend import music_transform as audio

        engine = Mock()
        engine.validate_music_profile.return_value = {"max_seconds": 180}
        source = {"upload_id": "a" * 32, "bpm": 90}
        cover = audio.parse_transform("cover", [source], {"prompt": "Faster", "bpm": 120})
        specs = (({"kind": "repaint", "duration": 203, "start_time": 87, "end_time": 92, "context": 8}, 1),
                 ({**cover, "duration": 203, "conditioning_receipt": {"provenance": {"duration_seconds": "reference"}}}, 2))
        for recipe, position in specs:
            recipe["inference_max_seconds"] = inference.validate_inference(engine, recipe)["max_seconds"]
            self.assertIsNone(engine.validate_music_profile.call_args_list[position - 1].args[0]["duration"])
        frame_total = 203 * audio.RATE
        self.assertEqual(audio._repaint_window(specs[0][0], frame_total), tuple(x * audio.RATE for x in (87, 92, 79, 100)))
        self.assertEqual(audio._cover_clock(specs[1][0], frame_total, 90), round(152.25 * audio.RATE))

    def test_worker_gets_source_and_only_promotes_validated_result(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, target, style = root / "source.wav", root / "output.wav", root / "style.wav"
            source.write_bytes(b"reference")
            style.write_bytes(b"separate style")
            engine = Mock()
            engine.validate_music_profile.return_value = dict(BASE)
            progress = []

            def render(host, selected, request_file, output, report, stop, **options):
                self.assertIs(host, engine)
                self.assertEqual(selected, BASE)
                self.assertEqual(options["source"], source.resolve())
                self.assertEqual(options["reference"], style.resolve())
                self.assertNotEqual(output, target)
                data = json.loads(request_file.read_text(encoding="utf-8"))
                self.assertEqual((data["seed"], data["task_type"]), (726, "cover-nofsq"))
                self.assertEqual((data["shift"], data["cover_noise_strength"]), (2.5, .3))
                self.assertEqual((data["retake_variance"], data["retake_seed"]), (.2, 727))
                report("synthesis", 75, "Rendering the performance")
                output.write_bytes(b"generated")

            def normalize(source, target, _stop, *, subtype):
                self.assertEqual(subtype, "PCM_24")
                self.assertEqual(source.read_bytes(), b"generated")
                target.write_bytes(b"validated audio")

            with (patch.object(ace018, "render", side_effect=render) as worker,
                  patch.object(inference, "_write_generated_music", side_effect=normalize)):
                recipe = {**RECIPE, "cover_mode": "preserve", "style_reference_audio": style,
                          "shift": 2.5, "cover_noise_strength": .3, "retake_variance": .2}
                receipt = inference.transform(engine, source, target, recipe, root, lambda *row: progress.append(row), Event())
            worker.assert_called_once()
            self.assertEqual(target.read_bytes(), b"validated audio")
            self.assertEqual(receipt["ace_version"], "0.1.8")
            self.assertEqual(receipt["method"], "cover-nofsq")
            self.assertEqual(receipt["style_reference"], "separate")
            self.assertEqual(receipt["runner_encoding"], "FLOAT")
            self.assertEqual(receipt["effective_steps"], 15)
            self.assertEqual(receipt["effective_source_strength"], 12 / 15)
            self.assertGreater(progress[-1][1], 0)

    def test_transform_cannot_overwrite_the_style_reference(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, style = root / "guide.wav", root / "style.wav"
            source.write_bytes(b"guide")
            style.write_bytes(b"style")
            engine = Mock()
            engine.validate_music_profile.return_value = dict(COMPACT)
            with self.assertRaisesRegex(ValueError, "separate output"):
                inference.transform(engine, source, style, {**RECIPE, "style_reference_audio": style},
                                    root, Mock(), Event())
            self.assertEqual(style.read_bytes(), b"style")

    def test_cancelled_worker_leaves_previous_output_in_place(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, target = root / "source.wav", root / "output.wav"
            source.write_bytes(b"reference")
            target.write_bytes(b"previous render")
            stop = Event()
            stop.set()
            engine = Mock()

            with self.assertRaises(InterruptedError):
                inference.transform(engine, source, target, RECIPE, root, Mock(), stop)

            engine.validate_music_profile.assert_not_called()
            self.assertEqual(target.read_bytes(), b"previous render")
