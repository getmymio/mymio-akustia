import numpy as np
import pytest

from backend.mossformer import RATE, restoration_cutoff, restore_bandwidth


@pytest.mark.parametrize("frame", [[0, 0], [1, 1], [1, -1]])
def test_undefined_or_endpoint_bandwidth_has_no_filter(frame):
    # Normalized PCM silence, a DC-only section and energy at Nyquist.
    audio = np.tile(np.array(frame, dtype=np.float32) / 32768, RATE // 2)
    assert restoration_cutoff(audio) is None


def test_restoration_keeps_source_low_band_and_adds_generated_high_band():
    time = np.arange(RATE) / RATE
    source = .1 * np.sin(2 * np.pi * 440 * time)
    input_band = restoration_cutoff(source)
    assert input_band is not None and 440 < input_band < RATE / 2
    generated = .05 * np.sin(2 * np.pi * 10000 * time)
    restored = restore_bandwidth(source, generated, 3000)

    assert len(restored) == RATE
    window = slice(RATE // 4, 3 * RATE // 4)
    np.testing.assert_allclose(restored[window], (source + generated)[window], atol=.0001)


def test_wideband_source_has_no_useful_band_to_restore():
    time = np.arange(RATE) / RATE
    audio = .1 * np.sin(2 * np.pi * 440 * time) + .01 * np.sin(2 * np.pi * 19500 * time)
    assert restoration_cutoff(audio) is None
