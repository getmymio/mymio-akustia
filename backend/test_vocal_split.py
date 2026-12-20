from array import array
from threading import Event
import wave

import pytest
import numpy as np
import soundfile as sf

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


def test_sparse_checkpoints_cover_long_regions_without_processing_gaps():
    rate = 100
    frames = 9000
    sparse = vocal_split.conversion_regions([(400, 2000), (6000, 7600)], frames, rate)
    regions = vocal_split.checkpoint_regions(sparse, frames, rate, 8)
    assert sparse == [[300, 2100], [5900, 7700]]
    assert len(regions) == 6
    assert max(last - first for first, last in regions) <= 800
    assert regions[0][0] == 300 and regions[2][1] == 2100
    assert regions[3][0] == 5900 and regions[-1][1] == 7700
    near_limit = vocal_split.checkpoint_regions([(100, 950)], frames, rate, 8)
    assert near_limit[0][0] == 100 and near_limit[1][1] == 950
    assert all(100 <= last - first <= 800 for first, last in near_limit)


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


def test_review_distinguishes_audible_overlap_and_unassigned_passages(tmp_path):
    rate = 48_000
    source = tmp_path / "source.wav"
    frames = rate * 2
    samples = array("h")
    for index in range(frames):
        amplitude = 1900 if rate // 2 <= index < rate * 3 // 2 else 4
        sign = 1 if (index // 50) % 2 else -1
        samples.extend((amplitude * sign, -amplitude * sign))
    with wave.open(str(source), "wb") as stream:
        stream.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(samples.tobytes())

    turns = [(0.5, 1.0, "A"), (0.7, 1.0, "A"), (0.9, 1.25, "B")]
    analysis = {}
    assets = vocal_split.write_stems(source, tmp_path, turns, {"min_turn": 0, "singers": 2}, Event(),
                                    analysis=analysis)
    assert assets == ["singer-01.wav", "singer-02.wav", "singers-shared.wav"]
    assert analysis == {
        "detected_singers": 2, "exported_singers": 2, "expected_singers": 2,
        "overlap": {"sections": 1, "seconds": .1},
        "unassigned": {"sections": 1, "seconds": .26},
        "tracks": {
            "singer-01.wav": {"sections": 1, "seconds": .4},
            "singer-02.wav": {"sections": 1, "seconds": .25},
        },
    }
    with wave.open(str(tmp_path / "singers-shared.wav"), "rb") as stream:
        assert stream.readframes(1) == samples[:2].tobytes()


def test_pcm24_singer_routes_masks_and_checkpoint_joins_keep_low_bits(tmp_path):
    rate = 48000
    source = tmp_path / "precision.wav"
    clock = np.arange(rate, dtype=np.int32)
    samples = np.column_stack((clock + (1 << 20), (1 << 19) - clock)) * 256
    sf.write(source, samples, rate, format="WAVEX", subtype="PCM_24")
    layout = tmp_path / "singer-layout.json"
    stats = {}
    names = vocal_split.write_stems(source, tmp_path, [(0, .7, "a"), (.4, .8, "b")],
                                   {"min_turn": 0}, Event(), layout=layout, analysis=stats)
    assert stats["overlap"] == {"seconds": .3, "sections": 1}
    decoded = [sf.read(tmp_path / name, dtype="int32")[0] for name in names]
    assert all(sf.info(tmp_path / name).subtype == "PCM_24" for name in names)
    np.testing.assert_array_equal(sum(decoded), samples)

    masked = tmp_path / "masked.wav"
    vocal_split.keep_turns(source, tmp_path / names[0], masked, None, Event())
    np.testing.assert_array_equal(sf.read(masked, dtype="int32")[0], decoded[0])

    pieces = []
    for first, last in ((0, 26000), (14000, rate)):
        path = tmp_path / f"region-{first}.wav"
        sf.write(path, samples[first:last], rate, subtype="PCM_24")
        pieces.append((first, last, path))
    joined = tmp_path / "joined.wav"
    vocal_split.assemble_regions(pieces, joined, rate, rate, Event())
    assert sf.info(joined).subtype == "PCM_24"
    np.testing.assert_array_equal(sf.read(joined, dtype="int32")[0], samples)
