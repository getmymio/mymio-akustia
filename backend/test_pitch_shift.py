import json
import sys
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from backend import pitch_shift


def test_voicing_receipt_bounds_contour_and_marks_unvoiced_frames():
    track = np.linspace(100, 150, 500, dtype=np.float32)
    track[0] = 0
    track[-1] = 0
    confidence = np.full_like(track, .8)
    receipts = pitch_shift._report_contour(track, confidence, 12)
    assert len(receipts) == 120
    assert receipts[0]["source_hz"] is None
    assert receipts[-1]["target_hz"] is None
    assert receipts[1]["target_hz"] == 2 * receipts[1]["source_hz"]
    assert pitch_shift._report_voicing(track, confidence)["median_confidence"] == .8


def test_stereo_pitch_render_keeps_side_signal_and_unvoiced_sections(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        SessionOptions=SimpleNamespace, InferenceSession=lambda *args, **kwargs: None))
    rate = 48_000
    signal = .1 * np.sin(np.arange(rate) / 20)
    original = np.column_stack([signal, -signal])
    tracked = []
    rendered = []

    def estimate(_session, audio):
        tracked.append(audio)
        track = np.pad(np.full(60, 120, dtype=np.float32), (0, 41))
        return track, np.full_like(track, .8)

    def synthesize(_session, audio, _contour, advance):
        rendered.append(audio)
        advance(1.0)
        return audio * .5

    monkeypatch.setattr(pitch_shift, "_pitch", estimate)
    monkeypatch.setattr(pitch_shift, "_render", synthesize)
    source, output = tmp_path / "original.wav", tmp_path / "pitched.wav"
    sf.write(source, original, rate, format="WAVEX", subtype="PCM_24")
    pitch_shift._worker(tmp_path, source, "", output, {"semitones": 2, "measure_output": True})
    shifted, output_rate = sf.read(output)
    receipt = json.loads(output.with_suffix(".json").read_text())
    assert output_rate == rate and shifted.shape == original.shape
    assert sf.info(output).subtype == "PCM_24"
    assert receipt["stereo_strategy"] == "independent_channels"
    assert receipt["source_voicing"]["fraction"] == .594
    assert receipt["pitch_check"] == {"status": "review", "median_hz": 120.0, "semitones": 0.0, "voiced_retention": 1.0}
    assert receipt["contour"][0]["output_hz"] == 120
    assert np.max(np.abs(tracked[0])) >= .09
    assert len(rendered) == 2
    np.testing.assert_allclose(shifted[:, 0], -shifted[:, 1], atol=.00004)
    np.testing.assert_allclose(shifted[38_000:], original[38_000:], atol=.00004)
    assert np.max(np.abs(shifted[:15_000, 0])) < .06
