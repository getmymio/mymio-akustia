from threading import Event

import numpy as np
import pytest
import soundfile as sf

from backend import vocal_masks


FIRST = "singer-01.wav"
SECOND = "singer-02.wav"
THIRD = "singer-03.wav"
ORIGINAL = vocal_masks.PASSTHROUGH
RATE = 100


def write(path, samples, rate=RATE):
    sf.write(path, samples.astype(np.int32), rate, subtype="PCM_24")
    return path


def read(path):
    assert sf.info(path).subtype == "PCM_24"
    return sf.read(path, dtype="int32")[0]


def mask(source, action, start, end, target=None):
    row = {"source": source, "action": action, "start": start, "end": end}
    if target:
        row["target"] = target
    return row


def test_masks_keep_mute_and_share_a_named_destination(tmp_path):
    a = np.tile([400 * 256, -200 * 256], (100, 1))
    b = np.tile([900 * 256, 700 * 256], (100, 1))
    sources = {FIRST: write(tmp_path / FIRST, a), SECOND: write(tmp_path / SECOND, b)}
    plan = vocal_masks.plan_masks([
        mask(FIRST, "keep", .1, .2),
        mask(FIRST, "mute", .25, .3),
        mask(FIRST, "move", .3, .5, "new: Chorus"),
        mask(SECOND, "move", .45, .6, "new:chorus"),
        mask(SECOND, "move", .75, .9, FIRST),
        mask(FIRST, "mute", .75, .9),
    ], sources, 100, RATE)
    target = tmp_path / "out"
    target.mkdir()
    result = vocal_masks.write_masks(sources, target, plan, Event())
    assert result["tracks"][THIRD] == "Chorus"
    assert result["layout"][ORIGINAL] == [[10, 20]]
    assert result["layout"][THIRD] == [[30, 60]]
    assert [entry["target"] for entry in result["masks"] if "target" in entry] == [THIRD, THIRD, FIRST]
    assert not any(result["headroom_adjustments"])

    first, second, moved, original = [read(target / name) for name in (FIRST, SECOND, THIRD, ORIGINAL)]
    np.testing.assert_array_equal(first[10:20], np.zeros((10, 2)))
    np.testing.assert_array_equal(original[10:20], a[10:20])
    np.testing.assert_array_equal(first[25:50], np.zeros((25, 2)))
    np.testing.assert_array_equal(moved[45:50], a[45:50] + b[45:50])
    np.testing.assert_array_equal(first[75:90], b[75:90])
    working = a + b
    working[25:30] -= a[25:30]
    working[75:90] -= a[75:90]
    np.testing.assert_array_equal(first + second + moved + original, working)
    np.testing.assert_array_equal(read(sources[FIRST]), a)
    np.testing.assert_array_equal(read(sources[SECOND]), b)


def test_kept_audio_uses_raw_only_for_exclusive_regions_and_preserves_prior_keep(tmp_path):
    prepared = np.tile([10 * 256, 20 * 256], (100, 1))
    raw = np.tile([1000 * 256, 2000 * 256], (100, 1))
    prior = np.zeros((100, 2), np.int32)
    prior[70:80] = prepared[70:80] * -5
    sources = {FIRST: write(tmp_path / FIRST, prepared), SECOND: write(tmp_path / SECOND, prepared)}
    plan = vocal_masks.plan_masks([mask(FIRST, "keep", .2, .6)], sources, 100, RATE)
    target = tmp_path / "out"
    target.mkdir()
    result = vocal_masks.write_masks(sources, target, plan, Event(),
                                     passthrough=write(tmp_path / "previous.wav", prior),
                                     raw=write(tmp_path / "raw.wav", raw),
                                     source_layout={FIRST: [[0, 50]], SECOND: [[40, 60]]})
    output = read(target / ORIGINAL)
    np.testing.assert_array_equal(output[20:40], raw[20:40])
    np.testing.assert_array_equal(output[40:60], prepared[40:60])
    np.testing.assert_array_equal(output[70:80], prior[70:80])
    assert result["layout"][ORIGINAL] == [[20, 60], [70, 80]]


def test_overlapping_signal_is_levelled_locally_without_wrap(tmp_path):
    a = np.tile([1_610_612_736, -1_610_612_736], (100, 1))
    b = a.copy()
    sources = {FIRST: write(tmp_path / FIRST, a), SECOND: write(tmp_path / SECOND, b)}
    plan = vocal_masks.plan_masks([mask(FIRST, "move", .2, .4, SECOND)], sources, 100, RATE)
    target = tmp_path / "out"
    target.mkdir()
    result = vocal_masks.write_masks(sources, target, plan, Event())
    assert result["headroom_adjustments"][0]["stem"] == SECOND
    assert result["headroom_adjustments"][0]["gain_db"] == pytest.approx(-3.52)
    combined = read(target / SECOND)
    assert combined[20, 0] == vocal_masks.MAX_PCM
    assert combined[20, 1] < 0
    np.testing.assert_array_equal(combined[40:], b[40:])


def test_full_mute_produces_no_assignable_or_passthrough_stems(tmp_path):
    audio = np.ones((100, 2), dtype=np.int32) * 256
    sources = {FIRST: write(tmp_path / FIRST, audio)}
    plan = vocal_masks.plan_masks([mask(FIRST, "mute", 0, 1)], sources, 100, RATE)
    target = tmp_path / "out"
    target.mkdir()
    result = vocal_masks.write_masks(sources, target, plan, Event())
    assert result["names"] == [] and result["tracks"] == {} and result["layout"] == {}
    assert not list(target.iterdir())


def test_mask_render_cannot_overwrite_prepared_source(tmp_path):
    audio = np.ones((100, 2), dtype=np.int32) * 256
    sources = {FIRST: write(tmp_path / FIRST, audio)}
    plan = vocal_masks.plan_masks([mask(FIRST, "mute", 0, 1)], sources, 100, RATE)
    with pytest.raises(ValueError, match="destination already has vocal stems"):
        vocal_masks.write_masks(sources, tmp_path, plan, Event())
    np.testing.assert_array_equal(read(sources[FIRST]), audio)


def test_mute_fades_smooth_only_the_unedited_edges(tmp_path):
    rate = 48000
    audio = np.full((rate, 2), 100 * 256, dtype=np.int32)
    sources = {FIRST: write(tmp_path / FIRST, audio, rate)}
    target = tmp_path / "out"
    target.mkdir()
    plan = vocal_masks.plan_masks([mask(FIRST, "mute", .25, .75)], sources, rate, rate)
    vocal_masks.write_masks(sources, target, plan, Event())
    result = read(target / FIRST)
    assert not result[12000:36000].any()
    np.testing.assert_array_equal(result[:11808], audio[:11808])
    np.testing.assert_array_equal(result[36192:], audio[36192:])
    assert result[11904, 0] < audio[11904, 0]
    assert result[36096, 0] < audio[36096, 0]


@pytest.mark.parametrize("rows", [
    [],
    [mask(FIRST, "keep", .1, .4), mask(FIRST, "mute", .3, .5)],
    [mask(FIRST, "move", .1, .4, FIRST)],
    [mask(FIRST, "move", .1, .4, SECOND)],
    [mask(FIRST, "move", .1, .4, "new:  ")],
    [mask(FIRST, "keep", -.1, .3)],
    [mask(FIRST, "keep", .1, 2)],
    [mask(FIRST, "keep", .1, float("nan"))],
    [mask(FIRST, "keep", True, 1)],
    [mask(FIRST, "keep", .101, .102)],
])
def test_mask_validation_rejects_conflicts_invalid_targets_and_times(rows):
    with pytest.raises(ValueError):
        vocal_masks.plan_masks(rows, [FIRST], 100, RATE)
