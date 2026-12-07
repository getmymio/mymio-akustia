from pathlib import Path
from threading import Event
import wave

import numpy as np
import pytest

from backend import restoration_apollo as apollo


def test_apollo_windows_preserve_stereo_across_a_short_final_window():
    count = apollo.WINDOW * 2 + 171
    samples = np.random.default_rng(716).uniform(-0.6, 0.6, (count, 2)).astype(np.float32)
    progress = []

    rendered = apollo._predict_windows(samples, lambda chunk: chunk, lambda done, total: progress.append((done, total)))

    np.testing.assert_allclose(rendered, samples, rtol=0, atol=1e-7)
    assert progress == [(1, 3), (2, 3), (3, 3)]


def _write_vocal(path: Path, frames: int) -> None:
    with wave.open(str(path), "wb") as wave_file:
        wave_file.setparams((2, 2, apollo.RATE, frames, "NONE", "not compressed"))
        wave_file.writeframes(b"\x00" * frames * 4)


@pytest.mark.parametrize("rendered_frames", [480, 479])
def test_restore_publishes_only_the_aligned_pcm_vocal(tmp_path, monkeypatch, rendered_frames):
    monkeypatch.setattr(apollo, "ready", lambda runtime, models: True)
    source, target = tmp_path / "source.wav", tmp_path / "target.wav"
    _write_vocal(source, 480)
    target.write_bytes(b"previous finished output")
    reports = []

    def run(command, *, cwd, env, stop, label, observe):
        assert env["CUDA_VISIBLE_DEVICES"] == "-1"
        assert Path(command[-2]) == source
        _write_vocal(Path(command[-1]), rendered_frames)
        observe("APOLLO_WINDOW 1 1")

    def restore():
        apollo.restore(source, target, runtime=tmp_path, models=tmp_path, python=Path("python"),
                       run=run, env={}, report=lambda *report: reports.append(report), stop=Event())

    if rendered_frames != 480:
        with pytest.raises(RuntimeError, match="original vocal timing"):
            restore()
        assert target.read_bytes() == b"previous finished output"
    else:
        restore()
        assert apollo._vocal_frames(target) == 480
        assert [progress for _, progress, _ in reports] == [0, 99, 100]
