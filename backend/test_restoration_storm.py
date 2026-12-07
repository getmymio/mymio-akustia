from pathlib import Path
from threading import Event
import wave

import numpy as np
import pytest

try:
    from . import restoration_storm as storm
except ImportError:
    import restoration_storm as storm


def _pcm16(path: Path, frames: int) -> None:
    with wave.open(str(path), "wb") as audio:
        audio.setparams((2, 2, 48_000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(frames * 4))


def test_stereo_overlap_restores_all_frames_and_shares_each_window_seed():
    length = 2 * storm.WINDOW + 137
    signal = np.random.default_rng(32).uniform(-0.02, 0.02, (length, 2)).astype(np.float32)
    seeds = []
    updates = []

    def identity(channel, seed):
        seeds.append(seed)
        return channel

    result = storm._windows(signal, identity, lambda index, total: updates.append((index, total)))

    assert result.shape == signal.shape
    np.testing.assert_allclose(result, signal, atol=1e-8)
    assert updates == [(1, 3), (2, 3), (3, 3)]
    assert seeds == [storm.SEED, storm.SEED, storm.SEED + 1, storm.SEED + 1, storm.SEED + 2, storm.SEED + 2]


@pytest.mark.parametrize("failure", ["timing", "cancel", None])
def test_restoration_publishes_only_after_timing_and_cancel_checks(monkeypatch, tmp_path, failure):
    source, target = tmp_path / "source.wav", tmp_path / "restored.wav"
    runtime, models = tmp_path / "runtimes", tmp_path / "models"
    python, dependencies = tmp_path / "python", tmp_path / "dependencies"
    _pcm16(source, 4800)
    target.write_bytes(b"previous render")
    stop = Event()
    reports = []
    monkeypatch.setattr(storm, "ready", lambda *_: True)
    monkeypatch.setattr(storm, "_environment", lambda *_: (python, dependencies))

    def run(command, *, observe, **kwargs):
        assert command[0] == str(python)
        assert command[-2] == str(source)
        assert Path(command[-1]) != target
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "-1"
        assert kwargs["stop"] is stop
        observe("STORM_WINDOW 1 2")
        _pcm16(Path(command[-1]), 200 if failure == "timing" else 4800)
        if failure == "cancel":
            stop.set()

    def restore():
        return storm.restore(source, target, runtime=runtime, models=models, python=python, run=run,
                             env={}, report=lambda *event: reports.append(event), stop=stop)

    if failure == "timing":
        with pytest.raises(RuntimeError, match="original vocal timing"):
            restore()
    elif failure == "cancel":
        with pytest.raises(InterruptedError):
            restore()
    else:
        assert restore() == target
        assert storm._frames(target) == 4800
        assert reports[-1][:2] == ("restoration", 100)
    assert ("restoration", 50, "Restoring vocals with StoRM (1 of 2)") in reports
    if failure:
        assert target.read_bytes() == b"previous render"
