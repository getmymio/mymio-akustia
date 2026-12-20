import asyncio
from pathlib import Path
import os
import shutil
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from backend.akustia_runtime import RATE, Runtime, _frames, _mix_settings
from backend.mastering_flow import PROMPTS


@pytest.fixture
def mix(tmp_path):
    ffmpeg = shutil.which("ffmpeg") or os.environ.get("AKUSTIA_TEST_FFMPEG")
    if not ffmpeg:
        pytest.skip("FFmpeg is required for the mix polish integration test")
    runtime = Runtime.__new__(Runtime)
    runtime.ffmpeg = ffmpeg
    runtime.engines = Mock()
    out = tmp_path / "out"
    out.mkdir()
    source = out / "mix.wav"
    tone(source, RATE, 440)
    return runtime, source


def tone(path: Path, frames: int, hz: int):
    signal = np.sin(np.arange(frames) * (2 * np.pi * hz / RATE)) * 0.18
    sf.write(path, np.column_stack((signal, signal)), RATE, subtype="PCM_16")


def test_polish_preserves_aligned_original_and_receives_preset(mix):
    runtime, source = mix
    original = source.read_bytes()
    report = Mock()

    def worker(input_audio, target, settings, progress, stop):
        assert input_audio == source
        assert settings == {"prompt": PROMPTS["clarity"]}
        tone(target, RATE, 660)
        progress("mastering", 100, "Finished audio.")

    runtime.engines.master_mix.side_effect = worker
    names = runtime._polish_mix(source.parent.parent, ["mix.wav"], {"mastering": "clarity"}, report, Event())
    assert names == ["mix.wav", "unmastered-mix.wav"]
    assert source.with_name("unmastered-mix.wav").read_bytes() == original
    assert source.read_bytes() != original and _frames(source) == RATE


def test_polish_rejects_output_that_moves_the_end(mix):
    runtime, source = mix
    original = source.read_bytes()
    runtime.engines.master_mix.side_effect = lambda _, target, *_args: tone(target, RATE // 2, 660)
    with pytest.raises(ValueError, match="changed the song length"):
        runtime._polish_mix(source.parent.parent, ["mix.wav"], {"mastering": "balanced"}, Mock(), Event())
    assert source.read_bytes() == original
    assert not source.with_name("unmastered-mix.wav").exists()


def test_disabled_polish_never_starts_model():
    runtime = Runtime.__new__(Runtime)
    runtime.engines = Mock()
    assert runtime._polish_mix(None, ["mix.wav"], {}, Mock(), Event()) == ["mix.wav"]
    runtime.engines.master_mix.assert_not_called()
    assert "mastering" not in _mix_settings({})
    assert _mix_settings({"mastering": "off"})["mastering"] == "off"


def test_polish_failure_publishes_dry_result_and_can_retry(mix):
    example, source = mix
    runtime = Runtime(source.parent.parent / "runtime", example.ffmpeg)
    runtime.engines = Mock()
    runtime.engines.catalog.return_value = [{"id": "sonicmaster", "ready": True}]
    runtime.engines.master_mix.side_effect = RuntimeError("Failed after saving the dry mix")

    def render(work, report, stop):
        shutil.copyfile(source, work / "out" / source.name)
        tone(work / "out" / "backing.wav", RATE, 300)
        return runtime._polish_mix(work, [source.name, "backing.wav"], {"mastering": "balanced"}, report, stop)

    async def verify():
        try:
            job = runtime._enqueue("music", render)
            await runtime.queue.join()
            original = runtime._job(job["id"])
            assert original["status"] == "completed"
            assert original["mastering_result"]["status"] == "failed"
            assert runtime.asset(job["id"], "mix.wav").read_bytes() == source.read_bytes()

            runtime.engines.master_mix.side_effect = lambda _, output, *_args: tone(output, RATE, 610)
            retry = await runtime.submit_mastering(job["id"], "balanced")
            await runtime.queue.join()
            finished = runtime._job(retry["id"])
            assert finished["mastering_result"]["status"] == "completed"
            assert runtime.asset(retry["id"], "mix.wav", dry=True).read_bytes() == source.read_bytes()

            backing = await runtime.submit_mastering(job["id"], "clarity", stem="backing.wav")
            await runtime.queue.join()
            assert runtime._job(backing["id"])["assignment"]["stem"] == "backing.wav"
            assert runtime.asset(backing["id"], "backing.wav", dry=True).read_bytes() == runtime.asset(
                job["id"], "backing.wav").read_bytes()
        finally:
            await runtime.close()

    asyncio.run(verify())


def test_zero_lyric_anchors_save_review_draft_without_automatic_lrc(tmp_path):
    runtime = Runtime.__new__(Runtime)
    (tmp_path / "out").mkdir()
    draft = {"matched_words": 0, "duration": 3.0, "granularity": "line_level", "lines": []}
    assert runtime._write_lyric_outputs(tmp_path, draft) == ["lyrics-timing.json"]
    assert not (tmp_path / "out" / "lyrics.lrc").exists()
