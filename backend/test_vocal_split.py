from array import array
from threading import Event
import wave

import pytest

from backend import vocal_split


def test_known_singer_count_selects_count_aware_clustering():
    assert vocal_split.settings({"singers": 2})["clustering"] == "hierarchical"
    assert vocal_split.settings({})["clustering"] == "adaptive"
    with pytest.raises(ValueError):
        vocal_split.settings({"singers": 13})
    with pytest.raises(ValueError):
        vocal_split.settings({"step": 0.02})


def test_long_singer_conversion_skips_large_gaps_and_keeps_context():
    assert vocal_split.conversion_regions([(500, 800), (1000, 1200), (2900, 3200)], 9000, 100) == [
        [400, 1300], [2800, 3300],
    ]
    assert vocal_split.conversion_regions([(100, 3200)], 3400, 100) == []
    assert vocal_split.conversion_regions([(100, 150)], 300, 100) == []


def test_dense_checkpoints_overlap_and_assemble_without_changing_length(tmp_path):
    regions = vocal_split.checkpoint_regions([], 1800, 100, 8)
    assert regions == [(0, 800), (775, 1575), (1550, 1800)]
    pieces = []
    for first, last in regions:
        source = tmp_path / f"{first}.wav"
        values = array("h", [value for sample in range(first, last) for value in (sample, -sample)])
        with wave.open(str(source), "wb") as stream:
            stream.setparams((2, 2, 100, 0, "NONE", "not compressed"))
            stream.writeframes(values.tobytes())
        pieces.append((first, last, source))
    output = tmp_path / "joined.wav"
    vocal_split.assemble_regions(pieces, output, 1800, 100, Event())
    with wave.open(str(output), "rb") as stream:
        assert stream.getnframes() == 1800
        assert list(array("h", stream.readframes(1800))) == [
            value for sample in range(1800) for value in (sample, -sample)
        ]


def test_singer_stems_preserve_stereo_and_keep_shared_passages_once(tmp_path):
    source = tmp_path / "track.wav"
    samples = array("h", [value for sample in range(100) for value in (sample + 1, -sample - 1)])
    with wave.open(str(source), "wb") as stream:
        stream.setparams((2, 2, 100, 100, "NONE", "not compressed"))
        stream.writeframes(samples.tobytes())
    turns = [(0.1, 0.5, "A"), (0.4, 0.7, "B"), (0.75, 0.85, "A")]
    names = vocal_split.write_stems(source, tmp_path, turns, {"min_turn": 0}, Event())
    assert names == ["singer-01.wav", "singer-02.wav", "singers-shared.wav"]
    decoded = []
    for name in names:
        with wave.open(str(tmp_path / name), "rb") as stream:
            assert (stream.getnframes(), stream.getnchannels(), stream.getframerate()) == (100, 2, 100)
            decoded.append(array("h", stream.readframes(100)))
    first, second, shared = decoded
    assert first[20:80] == samples[20:80]
    assert second[100:140] == samples[100:140]
    assert not any(first[80:100]) and not any(second[80:100])
    assert shared[80:100] == samples[80:100]
    assert [sum(parts) for parts in zip(*decoded)] == list(samples)
