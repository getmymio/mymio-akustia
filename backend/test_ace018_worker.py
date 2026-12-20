from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from backend import ace018_worker as worker


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.handler = Mock()
        self.handler.generate_instruction.return_value = "model-specific instruction"
        self.body = {"seed": 0, "duration": 26.0, "caption": "Piano ballad", "lyrics": "Miasto śpi",
                     "vocal_language": "pl", "timesignature": 4, "guidance_scale": 5}

    def convert(self, task, model="acestep-v15-turbo", source="source.wav", **values):
        return worker._parameters(dict(self.body, task_type=task, **values), model, self.handler,
                                  source, Path("style.wav"))

    def test_cover_modes_preserve_source_and_style_and_use_official_instruction(self):
        for mode in ("cover", "cover-nofsq"):
            with self.subTest(mode=mode):
                params = self.convert(mode, audio_cover_strength=.65)
                self.handler.generate_instruction.assert_called_with(mode, complete_track_classes=None)
                self.assertEqual(params["instruction"], "model-specific instruction")
                self.assertEqual(params["task_type"], mode)
                self.assertEqual(params["src_audio"], "source.wav")
                self.assertEqual(params["reference_audio"], "style.wav")
                self.assertEqual(params["audio_cover_strength"], .65)
                self.assertEqual(params["vocal_language"], "pl")
                self.assertEqual(params["lyrics"], "Miasto śpi")
                self.assertEqual(params["timesignature"], "4")
                self.assertEqual(params["guidance_scale"], 1)
                self.assertEqual(params["seed"], 0)
                self.assertFalse(params["thinking"])
                self.assertFalse(params["use_cot_metas"])
                self.assertTrue(params["dcw_enabled"])

    def test_complete_routes_multiple_instruments_to_base_handler(self):
        for model in ("acestep-v15-base", "acestep-v15-xl-base"):
            with self.subTest(model=model):
                params = self.convert("complete", model, track="DRUMS | BASS | GUITAR", solver="heun")
                self.handler.generate_instruction.assert_called_with(
                    "complete", complete_track_classes=["drums", "bass", "guitar"])
                self.assertEqual(params["sampler_mode"], "heun")
                self.assertEqual(params["guidance_scale"], 5)
                self.assertFalse(params["dcw_enabled"])
                self.assertNotIn("audio_cover_strength", params)
        for model in ("acestep-v15-turbo", "acestep-v15-xl-sft"):
            with self.assertRaisesRegex(worker.InvalidRequest, "complete arrangements"):
                self.convert("complete", model, track="BASS")

    def test_compact_service_step_limit_and_guidance(self):
        for steps in (1, 8):
            params = self.convert("cover", inference_steps=steps, solver="heun", use_adg=True,
                                  cfg_interval_start=.1, cfg_interval_end=.8)
            self.assertEqual(params["inference_steps"], steps)
            self.assertEqual(params["sampler_mode"], "heun")
            self.assertEqual(params["guidance_scale"], 1)
            self.assertFalse(params["use_adg"])
            self.assertEqual((params["cfg_interval_start"], params["cfg_interval_end"]), (0, 1))
        for steps in (0, 9, 20):
            with self.subTest(steps=steps), self.assertRaisesRegex(worker.InvalidRequest, "between 1 and 8"):
                self.convert("cover", inference_steps=steps)

    def test_guided_profiles_pass_sampler_options_and_variation_seed(self):
        for variant, steps in (("base", 32), ("xl-base", 32), ("xl-sft", 50)):
            with self.subTest(variant=variant):
                params = self.convert("text2music", "acestep-v15-" + variant, source=None,
                                      seed=2**32 - 1, retake_variance=.2, use_adg=True, dcw_enabled=True,
                                      cfg_interval_start=.15, cfg_interval_end=.85, infer_method="sde", shift=2.5)
                self.assertEqual((params["inference_steps"], params["guidance_scale"]), (steps, 5))
                self.assertEqual((params["sampler_mode"], params["infer_method"], params["shift"]),
                                 ("euler", "sde", 2.5))
                self.assertTrue(params["use_adg"] and params["dcw_enabled"])
                self.assertEqual((params["cfg_interval_start"], params["cfg_interval_end"]), (.15, .85))
                self.assertEqual((params["retake_seed"], params["retake_variance"]), (0, .2))

    def test_cover_schedule_applies_blend_before_source_strength(self):
        self.assertEqual(worker.cover_schedule(8, 1, .5, .01), (4, 1, .25))
        self.assertEqual(worker.cover_schedule(8, 3, .5, .01), (2, 1, .5))
        self.assertEqual(worker.cover_schedule(8, 3, .5, 0), (2, 0, 0))
        self.assertEqual(worker.cover_schedule(8, 3, .99, .25), (1, 1, 1))
        self.assertEqual(worker.cover_schedule(8, 3, 0, .7), (8, 5, .7))
        # The actual device schedule takes precedence near a midpoint.
        self.assertEqual(worker.cover_schedule(3, 1, .5, .01, timesteps=[1, .67, .34]), (1, 1, 1))
        for steps in range(1, 101):
            remaining, source, strength = worker.cover_schedule(steps, 1, 0, .0001)
            self.assertEqual((source, int(remaining * strength)), (1, 1))

    def test_flow_edit_uses_a_real_window_and_rejects_ignored_options(self):
        options = {"flow_edit_morph": True, "flow_edit_source_caption": "Acoustic trio"}
        params = self.convert("cover-nofsq", **options, flow_edit_n_min=.25, flow_edit_n_max=.5)
        self.assertFalse(params["dcw_enabled"])
        self.assertEqual((params["audio_cover_strength"], params["cover_noise_strength"]), (1, 0))
        self.assertEqual(params["flow_edit_source_caption"], "Acoustic trio")
        for invalid in ({"flow_edit_n_min": .25, "flow_edit_n_max": .26}, {"solver": "heun"},
                        {"infer_method": "sde"}, {"cover_noise_strength": .1},
                        {"dcw_enabled": True}, {"retake_variance": .1}):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(worker.InvalidRequest, "Flow Edit"):
                self.convert("cover", **options, **invalid)

    def test_prompt_limits_count_wrappers_and_protect_flow_edit_source(self):
        self.handler.extract_caption_from_sft_format.side_effect = lambda text: text
        self.handler.build_dit_inputs.side_effect = lambda task, inst, cap, lyrics, metas, lang: (
            "header " + cap, lang + " " + lyrics)
        self.handler.text_tokenizer.side_effect = lambda text, truncation: SimpleNamespace(input_ids=text.split())
        params = SimpleNamespace(**self.convert(
            "cover", flow_edit_morph=True, flow_edit_source_caption="Original",
            caption="tone " * 255, lyrics="word " * 2047))
        worker._check_prompt_lengths(self.handler, params)
        self.handler._build_metadata_dict.assert_called_with(None, "", "4", 26.0)
        params.flow_edit_source_lyrics = "private " * 2048
        with self.assertRaisesRegex(worker.InvalidRequest, "original lyrics.*2049.*2048") as caught:
            worker._check_prompt_lengths(self.handler, params)
        self.assertNotIn("private", str(caught.exception))
        params.lyrics += "extra"
        with self.assertRaisesRegex(worker.InvalidRequest, "Shorten the lyrics"):
            worker._check_prompt_lengths(self.handler, params)

    def test_only_optional_hints_can_be_dropped_for_a_long_backing_prompt(self):
        self.handler.extract_caption_from_sft_format.side_effect = lambda text: text
        self.handler.build_dit_inputs.side_effect = lambda task, inst, cap, lyrics, metas, lang: (inst + " " + cap, lyrics)
        self.handler.text_tokenizer.side_effect = lambda text, truncation: SimpleNamespace(input_ids=text.split())
        self.handler.generate_instruction.side_effect = lambda task, **kw: "text only" if task == "text2music" else "cover"
        primary = "sound " * 254
        params = SimpleNamespace(flow_edit_morph=False, **self.convert(
            "cover", caption=primary + "extra", audio_cover_strength=.5))
        with self.assertRaisesRegex(worker.InvalidRequest, "description.*257.*256"):
            worker._check_prompt_lengths(self.handler, params, "unrelated")
        worker._check_prompt_lengths(self.handler, params, primary)
        self.assertEqual(params.caption, primary)

    def test_repaint_uses_explicit_context_relative_mask_and_direct_aggressiveness(self):
        params = self.convert("repaint", repainting_start=8, repainting_end=18, repaint_strength=.75)
        self.assertEqual(params["chunk_mask_mode"], "explicit")
        self.assertEqual(params["repaint_strength"], .75)
        self.assertEqual((params["repainting_start"], params["repainting_end"]), (8, 18))
        with self.assertRaisesRegex(worker.InvalidRequest, "inside"):
            self.convert("repaint", repainting_start=8, repainting_end=30, repaint_strength=.75)

    def test_text_codes_and_instrumental_directives(self):
        params = self.convert("text2music", source=None, audio_codes="123, 25,3")
        codes = "<|audio_code_123|><|audio_code_25|><|audio_code_3|>"
        self.assertEqual(params["audio_codes"], codes)
        self.assertEqual(worker._codes(codes), codes)
        self.assertIsNone(params["src_audio"])
        self.assertTrue(self.convert("cover", lyrics="[Instrumental]", audio_cover_strength=.25)["instrumental"])
        with self.assertRaisesRegex(worker.InvalidRequest, "codes"):
            self.convert("cover", audio_codes=codes, audio_cover_strength=.5)
        for value in ("64000", "<|audio_code_64000|>", "1, -1"):
            with self.subTest(value=value), self.assertRaisesRegex(worker.InvalidRequest, "codes"):
                worker._codes(value)

    def test_incompatible_settings_fail_instead_of_changing_the_task(self):
        for values in ({"source": None}, {"seed": -1}, {"duration": float("nan")}, {"solver": "dpm3m"},
                       {"solver": "euler", "sampler_mode": "heun"}, {"solver": "heun", "infer_method": "sde"},
                       {"guidance_scale": float("inf")}, {"retake_variance": .2, "retake_seed": 0}):
            with self.subTest(values=values), self.assertRaises(worker.InvalidRequest):
                self.convert("cover", audio_cover_strength=.4, **values)

    def test_offline_load_only_requires_selected_model_vae_and_embedder(self):
        handler = worker._local_handler(object, Mock())
        with TemporaryDirectory() as tmp:
            args = {"checkpoint_path": Path(tmp), "config_path": "acestep-v15-base"}
            for name in (args["config_path"], "vae", "Qwen3-Embedding-0.6B"):
                self.assertFalse(handler._ensure_models_present(**args)[1])
                folder = Path(tmp) / name
                folder.mkdir()
                (folder / "model.safetensors").touch()
            self.assertIsNone(handler._ensure_models_present(**args))

    def test_output_requires_one_finite_audible_stereo_tensor(self):
        import numpy as np

        samples = np.array([[.1, .2, .3], [-.1, -.2, -.3]], dtype=np.float32)
        tensor = Mock()
        array = tensor.detach.return_value.cpu.return_value.float.return_value.numpy
        array.return_value = samples
        audio = {"sample_rate": 48000, "tensor": tensor}
        result = SimpleNamespace(success=True, audios=[audio])
        np.testing.assert_array_equal(worker._stereo_samples(result), samples.T)
        for audios in ([], [audio, audio], [{**audio, "sample_rate": 44100}], [{**audio, "tensor": None}]):
            with self.assertRaisesRegex(worker.InvalidRequest, "invalid audio"):
                worker._stereo_samples(SimpleNamespace(success=True, audios=audios))
        for invalid in (samples[:1], samples[:, :0], samples.T, np.zeros_like(samples),
                        np.full_like(samples, np.nan), np.full_like(samples, np.inf)):
            array.return_value = invalid
            with self.assertRaisesRegex(worker.InvalidRequest, "invalid audio"):
                worker._stereo_samples(result)

    def test_error_classification_excludes_lyrics_and_local_paths(self):
        self.assertIn("Not enough memory", worker._error(RuntimeError("CUDA out of memory")))
        self.assertIn("Not enough memory", worker._error(RuntimeError("Insufficient free VRAM")))
        self.assertIn("invalid audio", worker._error(RuntimeError("Generation produced NaN or Inf latents")))
        self.assertNotIn("secret", worker._error(RuntimeError("secret")))
        self.assertNotIn("secret", worker._error(ImportError("secret")))


if __name__ == "__main__":
    unittest.main()
