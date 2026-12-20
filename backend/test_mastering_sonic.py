from hashlib import sha256
import json
from pathlib import Path
from threading import Event

import numpy as np
import pytest
import soundfile as sf

from backend import adapters, mastering_sonic as polish


def test_managed_setup_waits_for_decoder_and_then_can_install_cpu(tmp_path, monkeypatch):
    runtime = tmp_path / "runtimes"
    models = tmp_path / "models"
    ffmpeg = tmp_path / "ffmpeg"
    ffmpeg.touch()
    monkeypatch.delenv(polish.PYTHON_OVERRIDE, raising=False)
    monkeypatch.delenv(polish.ASSETS_OVERRIDE, raising=False)
    monkeypatch.setattr(polish, "_managed_cpu", lambda: True)
    payload = {"model.safetensors": b"main", "vae/config.json": b"config",
               "vae/diffusion_pytorch_model.safetensors": b"decoder"}
    pins = tuple(polish.Asset(name, len(data), sha256(data).hexdigest()) for name, data in payload.items())
    monkeypatch.setattr(polish, "PROVIDED", pins)
    monkeypatch.setattr(polish, "SOURCE", ())
    root = models / polish.ENGINE
    pending = polish.catalog(runtime, models, "cpu", str(ffmpeg))
    assert not pending["can_setup"]
    assert str(root / "vae") in pending["message"]
    assert all(Path(pin.name).name in pending["message"] for pin in pins[1:])
    (root / "vae").mkdir(parents=True)
    for pin in pins[1:]:
        (root / pin.name).write_bytes(payload[pin.name])
    assert polish.catalog(runtime, models, "cpu", str(ffmpeg))["can_setup"]
    assert not polish.catalog(runtime, models, "cuda", str(ffmpeg))["can_setup"]
    operations = []
    is_silent = True

    def download(url, target, weight, report, stop, description):
        assert url.startswith("https://huggingface.co/amaai-lab/SonicMaster/resolve/")
        operations.append("public download")
        target.write_bytes(payload[weight.name])

    def prepare(runtime, env, report, stop):
        operations.append("cpu environment")
        console = polish._python_path(runtime)
        console.parent.mkdir(parents=True, exist_ok=True)
        console.write_bytes(b"interpreter")

    def probe(command, **kwargs):
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "-1"
        assert "HF_TOKEN" not in kwargs["env"]
        sample = .1 * np.sin(np.arange(polish.RATE * 2)[:, None] / 15) * np.ones((1, 2))
        if command[0] == str(ffmpeg):
            operations.append("sample conversion")
            sf.write(command[-1], sample, polish.RATE)
        else:
            operations.append("offline inference")
            assert "--input" in command
            assert json.loads(Path(command[-1]).read_text())["steps"] == 2
            output = command[command.index("--output") + 1]
            sf.write(output, sample * (0 if is_silent else 1), polish.RATE)

    monkeypatch.setattr(adapters, "_download", download)
    monkeypatch.setattr(adapters, "_run", probe)
    monkeypatch.setattr(polish, "_prepare_cpu", prepare)

    def setup():
        polish.setup(runtime, models, "cpu", lambda *args: None, Event(), {"HF_TOKEN": "unused"},
                     ffmpeg=str(ffmpeg))

    with pytest.raises(RuntimeError, match="silent"):
        setup()
    assert not polish.catalog(runtime, models, "cpu", str(ffmpeg))["ready"]
    assert operations == ["public download", "cpu environment", "sample conversion", "offline inference"]
    is_silent = False
    setup()
    assert polish.catalog(runtime, models, "cpu", str(ffmpeg))["ready"]
    ffmpeg.write_bytes(b"replacement executable")
    assert not polish.catalog(runtime, models, "cpu", str(ffmpeg))["ready"]
    setup()
    (root / "vae" / "config.json").write_bytes(b"changed")
    assert not polish.catalog(runtime, models, "cpu", str(ffmpeg))["ready"]


def test_codec_frames_are_conformed_without_stretching(monkeypatch):
    monkeypatch.setattr(polish, "WINDOW", 5000)
    previous = np.ones((5000, 2), dtype=np.float32)
    actual = np.full((4250, 2), 0.3, dtype=np.float32)
    output = polish._written_samples(actual, previous, 5000)
    assert output.shape == previous.shape
    np.testing.assert_allclose(output[:3200], 0.3)
    np.testing.assert_allclose(output[4250:], 1.0)
    with pytest.raises(RuntimeError, match="length"):
        polish._written_samples(actual[:800], previous, 5000)


def test_polish_output_frame_count_and_atomic_failure(tmp_path, monkeypatch):
    source, target, ffmpeg = (tmp_path / name for name in ("source.wav", "target.wav", "ffmpeg"))
    ffmpeg.touch()
    count = 4801
    sample_rate = 48000
    model_count = round(count * polish.RATE / sample_rate)
    stereo = np.tile(np.sin(np.arange(count)[:, None] / 14) * 0.12, (1, 2))
    sf.write(source, stereo, sample_rate, subtype="FLOAT")
    monkeypatch.setattr(polish, "catalog", lambda *args: {"ready": True})
    monkeypatch.setattr(polish, "selected_device", lambda _: "cpu")
    monkeypatch.setattr(polish, "_worker_command", lambda *args: ["worker"])
    seen = []
    delta = 0

    def fake_run(command, **kwargs):
        assert kwargs["env"]["TRANSFORMERS_OFFLINE"] == "1"
        assert "HF_TOKEN" not in kwargs["env"]
        label = kwargs["label"]
        if label == "Mix polish audio conversion":
            sf.write(command[-1], stereo[:model_count], polish.RATE, subtype="FLOAT")
        elif label == polish.LABEL:
            assert command[command.index("--input") + 1].endswith("input.wav")
            out = Path(command[command.index("--output") + 1])
            sf.write(out, stereo[:model_count + delta], polish.RATE, subtype="FLOAT")
            assert kwargs["observe"]("akustia_polish_progress 2 10 1")
        else:
            assert f"atrim=end_sample={count}" in command[command.index("-af") + 1]
            sf.write(command[-1], stereo, sample_rate, subtype="FLOAT")

    monkeypatch.setattr(adapters, "_run", fake_run)
    env = dict(HF_TOKEN="unused")
    polish.run(tmp_path, tmp_path, source, target, {}, lambda *x: seen.append(x), Event(), env, str(ffmpeg))
    assert polish._wav_info(target) == (sample_rate, count)
    assert ("master", 20, "Polishing mix, section 1 of 1") in seen
    prior = target.read_bytes()
    delta = -5
    with pytest.raises(RuntimeError, match="track length"):
        polish.run(tmp_path, tmp_path, source, target, {}, lambda *x: None, Event(), env, str(ffmpeg))
    assert target.read_bytes() == prior


def test_validation_detects_sustained_new_dropout(tmp_path):
    rate = 4000
    source = tmp_path / "source.wav"
    output = tmp_path / "output.wav"
    original = .1 * np.sin(np.arange(rate * 4)[:, None] / 2) * np.ones((1, 2))
    original[2 * rate:3 * rate] = 0
    sf.write(source, original, rate, subtype="FLOAT")
    rendered = original * .5
    sf.write(output, rendered, rate, subtype="FLOAT")
    polish._check_audio_cover(source, output, Event())
    rendered[rate:2 * rate] *= .001
    sf.write(output, rendered, rate, subtype="FLOAT")
    with pytest.raises(RuntimeError, match="near 1.0 seconds"):
        polish._check_audio_cover(source, output, Event())
