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
from unittest.mock import patch
import wave
import zipfile

from backend import adapters


def silence(path):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
        stream.writeframes(bytes(4410 * 2))


def music_fixture(path, *, biased=False):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
        samples = (24000, 15000, 23000, 14700) if biased else (4000, 3000, -4000, -3000)
        stream.writeframes(struct.pack("<4h", *samples) * 32768)


class AssetResponse(io.BytesIO):
    headers = {}

    def geturl(self):
        return "https://huggingface.co/test"


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"AKUSTIA_ACE_BIN": str(self.home / "native")}))
        self.engines = adapters.Engines(self.home, None)
        self.stop = threading.Event()

    def report(self, *_args):
        pass

    def test_music_with_lyrics_keeps_words_and_seed_in_the_planned_performance(self):
        samples = {
            "en": "I'll follow you", "pl": "Pójdę za tobą", "de": "Ich folge dir", "fr": "Je te suivrai",
            "it": "Ti seguirò", "sv": "Jag följer dig", "es": "Te seguiré",
        }
        with patch.object(self.engines, "_require"), patch.object(adapters, "_run") as process:
            def native(command, **kwargs):
                request_path = Path(command[-1])
                request = json.loads(request_path.read_text(encoding="utf-8"))
                self.assertEqual(request["lyrics"], lyrics)
                self.assertEqual(request["vocal_language"], language)
                self.assertEqual(request["seed"], 42)
                self.assertEqual(request["caption"], "Acoustic guitar")
                self.assertEqual(request["output_format"], "wav16")
                self.assertEqual(kwargs["env"]["GGML_BACKEND"], "CPU")
                if Path(command[0]).stem == "ace-lm":
                    plan = {"lyrics": "Replace those words", "duration": 45, "audio_codes": "500,200",
                            "vocal_language": "unknown"}
                    request_path.with_name("request0.json").write_text(json.dumps(plan), encoding="utf-8")
                else:
                    self.assertEqual(request["duration"], 30)
                    self.assertEqual(request["audio_codes"], "500,200")
                    music_fixture(request_path.with_name("request00.wav"))

            process.side_effect = native
            for language, lyrics in samples.items():
                with self.subTest(language=language):
                    process.reset_mock()
                    target = self.home / "render" / f"{language}.wav"
                    self.engines.music({"lyrics": lyrics, "seed": 42, "language": language, "prompt": "Acoustic guitar"},
                                       target, self.report, self.stop)
                    self.assertTrue(target.is_file())
                    self.assertEqual(process.call_count, 2)

    def test_song_without_lyrics_passes_planned_request_to_synth(self):
        with patch.object(self.engines, "_require"), patch.object(adapters, "_run") as process:
            def native(command, **_kwargs):
                request_path = Path(command[-1])
                request = json.loads(request_path.read_text(encoding="utf-8"))
                if Path(command[0]).stem == "ace-lm":
                    self.assertEqual(request["lm_mode"], "generate")
                    self.assertEqual(request["vocal_language"], "pl" if language == "pl" else "")
                    self.assertEqual(request["caption"], "Acoustic guitar\nWrite all sung lyrics in Polish."
                                     if language == "pl" else "Acoustic guitar")
                    planned = {"lyrics": lyrics, "duration":26.24, "caption":"Unrelated", "audio_codes":"10,20", "bpm":120,
                               "vocal_language":"en"}
                    request_path.with_name("request0.json").write_text(json.dumps(planned), encoding="utf-8")
                else:
                    self.assertEqual(request_path.name, "request0.json")
                    self.assertEqual(request["caption"], "Acoustic guitar")
                    self.assertEqual(request["duration"], 20)
                    self.assertEqual(request["lyrics"], lyrics)
                    self.assertEqual(request["vocal_language"], "pl" if language == "pl" else "en")
                    self.assertEqual(request["bpm"], 120)
                    self.assertEqual(request["audio_codes"], "10,20")
                    music_fixture(request_path.with_name("request00.wav"))

            process.side_effect = native
            for language, lyrics in [(None, "Hello"), ("auto", "Hello"), ("pl", "Cześć")]:
                with self.subTest(language=language):
                    process.reset_mock()
                    spec = {"prompt": "Acoustic guitar", "duration": 12}
                    if language:
                        spec["language"] = language
                    self.engines.music(spec, self.home / f"{language}.wav", self.report, self.stop)
                    self.assertEqual(process.call_count, 2)

    def test_instrumental_does_not_send_a_singing_language(self):
        with patch.object(self.engines, "_require"), patch.object(adapters, "_run") as process:
            def native(command, **_kwargs):
                self.assertEqual(Path(command[0]).stem, "ace-synth")
                request_path = Path(command[-1])
                request = json.loads(request_path.read_text(encoding="utf-8"))
                self.assertEqual(request["lyrics"], "[Instrumental]")
                self.assertEqual(request["vocal_language"], "unknown")
                music_fixture(request_path.with_name("request0.wav"))

            process.side_effect = native
            self.engines.music({"instrumental": True, "language": "pl"}, self.home / "render.wav", self.report, self.stop)
            self.assertEqual(process.call_count, 1)

    def test_distorted_music_is_rejected_before_publication(self):
        with patch.object(self.engines, "_require"), patch.object(adapters, "_run") as process:
            process.side_effect = lambda command, **_kwargs: music_fixture(Path(command[-1]).with_name("request0.wav"), biased=True)
            target = self.home / "render.wav"
            with self.assertRaisesRegex(RuntimeError, "silent or distorted music"):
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

    def test_cpu_demucs_uses_the_scoped_checkpoint_launcher(self):
        with patch.object(self.engines, "_require"), patch.object(adapters, "_run") as process:
            def demucs(command, **_kwargs):
                self.assertEqual(command[1:3], ["-c", adapters.DEMUCS_CPU_ENTRY])
                out = Path(command[command.index("-o") + 1]) / "htdemucs" / "guide"
                out.mkdir(parents=True)
                silence(out / "vocals.wav")
                silence(out / "no_vocals.wav")

            process.side_effect = demucs
            stems = self.engines.separate(self.home / "guide.wav", self.home / "stems", self.report, self.stop)
            self.assertEqual([path.name for path in stems], ["vocals.wav", "no_vocals.wav"])

    def test_download_rejects_invalid_hash_and_removes_partial(self):
        target = self.home / "model"
        with patch.object(adapters, "urlopen", return_value=AssetResponse(b"bad")):
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                adapters._download("https://huggingface.co/test", target, adapters.Weight("model", 3, "ff"),
                                   self.report, self.stop)
        self.assertFalse(target.exists())
        self.assertFalse(target.with_suffix(".part").exists())

        content = b"good"
        target.write_bytes(b"fake")
        with patch.object(adapters, "urlopen", return_value=AssetResponse(content)):
            adapters._download("https://huggingface.co/test", target,
                               adapters.Weight("model", 4, hashlib.sha256(content).hexdigest()), self.report, self.stop)
        self.assertEqual(target.read_bytes(), content)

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
        self.engines._remember("demucs", "cuda")
        with patch.object(self.engines, "_python_ready", return_value=True), \
             patch.object(adapters, "_present", return_value=True), \
             patch.object(adapters, "_cuda_available", return_value=False):
            entry = next(item for item in self.engines.catalog() if item["id"] == "demucs")
        self.assertEqual(entry["device"], "cuda")
        self.assertFalse(entry["ready"])
        self.assertIn("device is unavailable", entry["message"])

    def test_managed_ace_runtime_accepts_only_the_verified_flat_archive(self):
        self.engines.runtime.mkdir()

        def install(entries):
            stream = io.BytesIO()
            with zipfile.ZipFile(stream, "w") as bundle:
                for name, contents in entries:
                    bundle.writestr(name, contents)
            asset = stream.getvalue()
            tag = "v0.1.0"
            manifest = {"tag_name": tag, "assets": [{
                "name": adapters.ACE_ARCHIVE, "size": len(asset),
                "digest": "sha256:" + hashlib.sha256(asset).hexdigest(),
                "browser_download_url": f"{adapters.ACE_RELEASE_ROOT}/download/{tag}/{adapters.ACE_ARCHIVE}",
            }]}
            with patch.object(adapters, "urlopen", side_effect=[AssetResponse(json.dumps(manifest).encode()),
                                                               AssetResponse(asset)]):
                self.engines._install_ace_release(self.report, self.stop)

        tools = [("ace-lm.exe", b"lm"), ("ace-synth.exe", b"synth")]
        with self.assertRaisesRegex(RuntimeError, "unexpected path"):
            install([*tools, ("../attack.dll", b"blocked")])
        self.assertFalse(self.engines._ace_bin().exists())

        install([*tools, ("LICENSE-ACE.txt", b"MIT")])
        self.assertEqual((self.engines._ace_bin() / "ace-lm.exe").read_bytes(), b"lm")
        self.assertEqual((self.engines._ace_bin() / "ace-synth.exe").read_bytes(), b"synth")
