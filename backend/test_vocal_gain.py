from pathlib import Path
import os
import shutil
from threading import Event

import numpy as np
import pytest
import soundfile as sf

from backend.akustia_runtime import Runtime, _vocal_processing_settings
from backend.vocal_gain import RATE, analyze_vocal_gain, apply_auto_gain, apply_gain_rider


@pytest.fixture
def runtime(tmp_path):
    ffmpeg = shutil.which("ffmpeg") or os.environ.get("AKUSTIA_TEST_FFMPEG")
    if not ffmpeg:
        pytest.skip("FFmpeg is required for vocal gain tests.")
    return Runtime(tmp_path / "data", ffmpeg)


def _tone(seconds, peak):
    phase = np.arange(round(seconds * RATE)) * (2 * np.pi * 1000 / RATE)
    signal = peak * np.sin(phase)
    return np.column_stack((signal, signal * .5)).astype(np.float32)


def _write(path: Path, audio):
    sf.write(path, audio, RATE, subtype="FLOAT")
    return len(audio)


def _read(path: Path, frames: int):
    info = sf.info(path)
    assert (info.channels, info.samplerate, info.frames, info.subtype) == (2, RATE, frames, "FLOAT")
    return sf.read(path, dtype="float32", always_2d=True)[0]


def test_auto_gain_targets_sustained_loudness_with_one_scalar(runtime, tmp_path):
    source, target = tmp_path / "vocal.wav", tmp_path / "adjusted.wav"
    audio = np.concatenate((_tone(2, .018), _tone(4, .15), _tone(2, .018)))
    frames = _write(source, audio)
    receipt = apply_auto_gain(runtime, source, target, frames, -19.0, Event())
    output = _read(target, frames)

    assert receipt["measurement"] == "p95_short_term"
    assert receipt["measured_lufs"] > runtime._vocal_levels(source, Event())["lufs"]
    assert receipt["applied_gain_db"] == pytest.approx(-19.0 - receipt["measured_lufs"], abs=.01)
    assert receipt["true_peak_dbtp"] <= -1.0
    assert not receipt["peak_limited"]
    np.testing.assert_allclose(output, audio * 10 ** (receipt["applied_gain_db"] / 20), atol=1e-5)


def test_auto_gain_uses_integrated_for_a_short_clip_and_protects_peaks(runtime, tmp_path):
    source, target = tmp_path / "vocal.wav", tmp_path / "adjusted.wav"
    audio = _tone(1.2, .035)
    audio[11000] = [.99, .495]
    frames = _write(source, audio)
    receipt = apply_auto_gain(runtime, source, target, frames, -14.0, Event())
    output = _read(target, frames)

    assert receipt["measurement"] == "integrated"
    assert receipt["requested_gain_db"] > 0
    assert receipt["peak_limited"]
    assert receipt["true_peak_dbtp"] <= -1.0
    np.testing.assert_allclose(output, audio * 10 ** (receipt["applied_gain_db"] / 20), atol=1e-4)


def test_silent_input_uses_unity_and_keeps_frames(runtime, tmp_path):
    source, target = tmp_path / "silent.wav", tmp_path / "adjusted.wav"
    frames = _write(source, np.zeros((RATE, 2), dtype=np.float32))
    receipt = apply_auto_gain(runtime, source, target, frames, -18.0, Event())

    assert receipt["measurement"] == "silence"
    assert receipt["applied_gain_db"] == 0
    assert not _read(target, frames).any()


def test_rider_reduces_phrase_level_spread_without_boosting_quiet_bed(runtime, tmp_path):
    source, target = tmp_path / "vocal.wav", tmp_path / "ridden.wav"
    audio = np.concatenate((_tone(2, .26), _tone(2, .035), _tone(2, .0001), _tone(2, .32)))
    frames = _write(source, audio)
    receipt = apply_gain_rider(runtime, source, target, frames, None, 6, Event())
    output = _read(target, frames)

    assert receipt["target_mode"] == "automatic"
    assert -18 <= receipt["target_dbfs"] <= -12
    assert -6 <= receipt["applied_min_gain_db"] < 0 < receipt["applied_max_gain_db"] <= 6
    assert receipt["true_peak_dbtp"] <= -1.0
    np.testing.assert_allclose(output[:, 1], output[:, 0] * .5, atol=2e-8)
    noisy_bed = slice(5 * RATE, int(5.6 * RATE))
    assert np.max(np.abs(output[noisy_bed])) <= np.max(np.abs(audio[noisy_bed])) + 1e-9
    quiet_phrase = slice(3 * RATE, int(3.6 * RATE))
    assert np.max(np.abs(output[quiet_phrase])) > 1.2 * np.max(np.abs(audio[quiet_phrase]))


def test_rider_applies_only_uniform_trim_to_hold_true_peak(runtime, tmp_path):
    source, target = tmp_path / "vocal.wav", tmp_path / "ridden.wav"
    audio = _tone(2, .025)
    audio[RATE] = [.99, .495]
    frames = _write(source, audio)
    receipt = apply_gain_rider(runtime, source, target, frames, -15.0, 6, Event())

    assert receipt["headroom_trim_db"] < 0
    assert receipt["true_peak_dbtp"] <= -1.0
    _read(target, frames)


def test_cancelled_rider_preserves_destination(runtime, tmp_path):
    source, target = tmp_path / "vocal.wav", tmp_path / "ridden.wav"
    frames = _write(source, _tone(.1, .1))
    target.write_bytes(b"previous result")
    stop = Event()
    stop.set()

    with pytest.raises(InterruptedError):
        apply_gain_rider(runtime, source, target, frames, None, 3, stop)

    assert target.read_bytes() == b"previous result"


def test_automatic_modes_measure_original_and_manual_modes_use_the_selected_targets(runtime, tmp_path):
    original, cleaned, target = [tmp_path / file for file in ("original.wav", "cleaned.wav", "target.wav")]
    frames = _write(original, np.concatenate((_tone(1, .075), _tone(1, .16), _tone(1.5, .2))))
    _write(cleaned, _tone(3.5, .1))
    stop = Event()
    options = {"auto_gain": True, "gain_rider": True, "dynamics": False}
    raw = analyze_vocal_gain(runtime, original, frames, stop, auto_gain=True, gain_rider=True)
    processed = analyze_vocal_gain(runtime, cleaned, frames, stop, auto_gain=True, gain_rider=True)
    assert raw["auto_gain_lufs"] > processed["auto_gain_lufs"] + 1
    assert raw["rider_target_dbfs"] > processed["rider_target_dbfs"] + 1
    assert raw["rider_range_db"] > processed["rider_range_db"]

    automatic = _vocal_processing_settings({**options, "auto_gain_mode": "automatic", "gain_rider_mode": "automatic"})
    levels = runtime.prepare_vocal_processing(cleaned, target, frames, {}, automatic, stop, lambda *_: None,
                                              analysis_source=original)
    assert levels["auto_gain"]["target_mode"] == "automatic"
    assert levels["auto_gain"]["target_lufs"] == raw["auto_gain_lufs"]
    assert levels["gain_rider"]["target_mode"] == "automatic"
    assert levels["gain_rider"]["target_dbfs"] == pytest.approx(raw["rider_target_dbfs"], abs=.001)
    assert levels["gain_rider"]["range_db"] == raw["rider_range_db"]

    manual = _vocal_processing_settings({**options, "auto_gain_lufs": -20, "gain_rider_mode": "manual",
                                         "rider_target_dbfs": -25, "rider_range_db": 5})
    levels = runtime.prepare_vocal_processing(cleaned, target, frames, {}, manual, stop, lambda *_: None,
                                              analysis_source=original)
    assert levels["auto_gain"]["target_lufs"] == -20
    assert levels["gain_rider"]["target_mode"] == "manual"
    assert levels["gain_rider"]["target_dbfs"] == -25
    assert levels["gain_rider"]["range_db"] == 5
