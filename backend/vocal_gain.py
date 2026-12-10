"""Static loudness matching and a linked stereo gain rider for a vocal guide."""

from __future__ import annotations

from math import exp, isfinite
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Event


RATE = 48_000
HOP = RATE // 50  # 20 ms
WINDOW_HOPS = 11  # 220 ms
BLOCK = RATE * 2
PEAK_CEILING = -1.0
PEAK_MARGIN = .15
MAX_AUTO_BOOST = 12.0

_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_TIMESTAMP = re.compile(rf"\bpts_time:({_NUMBER})")
_SHORT_TERM = re.compile(rf"\blavfi\.r128\.S=({_NUMBER})")
_INTEGRATED = re.compile(rf"\bI:\s*({_NUMBER})\s+LUFS")
_TRUE_PEAK = re.compile(rf"\bPeak:\s*({_NUMBER})\s+dBFS")


def _check(stop: Event) -> None:
    if stop.is_set():
        raise InterruptedError("Vocal gain processing was cancelled.")


def _wav(path: Path, frames: int, *, floating: bool = False) -> None:
    import soundfile as sf

    try:
        info = sf.info(path)
    except (OSError, RuntimeError) as error:
        raise ValueError("The vocal gain stage needs a readable WAV file.") from error
    if (info.samplerate, info.channels, info.frames) != (RATE, 2, frames) or info.format not in {"WAV", "WAVEX", "RF64"}:
        raise ValueError("The vocal gain stage needs a 48 kHz stereo WAV with the original frame count.")
    if frames < 1 or floating and info.subtype != "FLOAT":
        raise ValueError("The vocal gain stage did not return 32-bit floating-point audio.")


def _meter(app, source: Path, stop: Event, *, short_term: bool) -> str:
    filters = ("ebur128=metadata=1:peak=true,ametadata=mode=print:key=lavfi.r128.S" if short_term
               else "ebur128=peak=true:framelog=verbose")
    return app._media(["-protocol_whitelist", "file,pipe", "-format_whitelist", "wav", "-i", source,
                       "-map", "0:a:0", "-af", filters, "-f", "null", "-"], stop,
                      "The vocal's EBU loudness could not be measured.", capture=True)


def _levels(app, source: Path, stop: Event, raw: str | None = None) -> dict:
    raw = raw if raw is not None else _meter(app, source, stop, short_term=False)
    summary = raw.rsplit("Summary:", 1)[-1]
    peak = _TRUE_PEAK.search(summary)
    measured = {"true_peak_dbtp": float(peak[1])} if peak else {}
    loudness = _INTEGRATED.search(summary)
    if loudness and float(loudness[1]) > -65:
        measured["lufs"] = float(loudness[1])
    return measured


def _sustained_loudness(log: str) -> float | None:
    import numpy as np

    timestamp = 0.0
    readings = []
    for line in log.splitlines():
        if time := _TIMESTAMP.search(line):
            timestamp = float(time[1])
        elif timestamp >= 2.9 and (value := _SHORT_TERM.search(line)):
            # FFmpeg's time is the start of the 100 ms frame that completes
            # this three-second window. Ignore startup history and quiet tails.
            lufs = float(value[1])
            if lufs > -65:
                readings.append(lufs)
    if not readings:
        return None
    active_floor = max(-65.0, max(readings) - 24.0)
    return float(np.percentile([value for value in readings if value >= active_floor], 95))


def _static_file(app, source: Path, target: Path, gain_db: float, stop: Event) -> None:
    app._media(["-protocol_whitelist", "file,pipe", "-format_whitelist", "wav", "-i", source, "-map", "0:a:0",
                "-af", f"volume={gain_db:.8f}dB:precision=double", "-c:a", "pcm_f32le", target], stop,
               "The vocal gain could not be applied.")


def _headroom(app, staged: Path, safe: Path, stop: Event) -> tuple[Path, dict, float]:
    levels = _levels(app, staged, stop)
    peak = levels.get("true_peak_dbtp")
    if peak is None or peak <= PEAK_CEILING:
        return staged, levels, 0.0
    trim = PEAK_CEILING - PEAK_MARGIN - peak
    _static_file(app, staged, safe, trim, stop)
    levels = _levels(app, safe, stop)
    if levels.get("true_peak_dbtp", PEAK_CEILING) > PEAK_CEILING:
        raise ValueError("The gain stage could not keep the vocal within the true-peak ceiling.")
    return safe, levels, trim


def _measure_loudness(app, source: Path, frames: int, stop: Event):
    log = _meter(app, source, stop, short_term=True) if frames >= 3 * RATE else None
    before = _levels(app, source, stop, log)
    sustained = _sustained_loudness(log) if log is not None else None
    measured = sustained if sustained is not None else before.get("lufs")
    method = "p95_short_term" if sustained is not None else "integrated" if measured is not None else "silence"
    return before, measured, method


def apply_auto_gain(app, source: Path, target: Path, frames: int, target_lufs: float | None, stop: Event) -> dict:
    """Match the sustained loud passage with a single gain for the whole guide."""
    _check(stop)
    _wav(source, frames)
    if target_lufs is not None and not isfinite(target_lufs):
        raise ValueError("Enter a finite vocal loudness target in LUFS.")
    before, measured, method = _measure_loudness(app, source, frames, stop)
    requested = target_lufs - measured if target_lufs is not None and measured is not None else 0.0
    gain = min(MAX_AUTO_BOOST, requested)
    peak = before.get("true_peak_dbtp")
    peak_limited = peak is not None and peak + gain > PEAK_CEILING - PEAK_MARGIN
    if peak_limited:
        gain = PEAK_CEILING - PEAK_MARGIN - peak
    with TemporaryDirectory(prefix="vocal-auto-gain-", dir=target.parent) as scratch:
        folder = Path(scratch)
        adjusted = folder / "adjusted.wav"
        _static_file(app, source, adjusted, gain, stop)
        output, levels, trim = _headroom(app, adjusted, folder / "safe.wav", stop)
        _wav(output, frames, floating=True)
        _check(stop)
        output.replace(target)
    return {**levels, "target_lufs": target_lufs, "measurement": method,
            "measured_lufs": round(measured, 3) if measured is not None else None,
            "input_true_peak_dbtp": peak, "requested_gain_db": round(requested, 3),
            "applied_gain_db": round(gain + trim, 3), "peak_limited": peak_limited or trim < 0,
            "peak_ceiling_dbtp": PEAK_CEILING}


def _linked_rms(source: Path, frames: int, stop: Event):
    import numpy as np
    import soundfile as sf

    count = (frames + HOP - 1) // HOP
    energies = np.empty((count, 2), dtype=np.float64)
    with sf.SoundFile(source) as audio:
        for start in range(0, frames, BLOCK):
            _check(stop)
            length = min(BLOCK, frames - start)
            samples = audio.read(length, dtype="float32", always_2d=True)
            if len(samples) != length or not np.isfinite(samples).all():
                raise ValueError("The vocal contains missing or invalid audio samples.")
            offsets = np.arange(0, length, HOP)
            total = np.add.reduceat(np.square(samples, dtype=np.float64), offsets, axis=0)
            energies[start // HOP:start // HOP + len(offsets)] = total

    edges = np.minimum(np.arange(count + 1) * HOP, frames)
    positions = np.arange(count)
    left = np.maximum(0, positions - WINDOW_HOPS // 2)
    right = np.minimum(count, positions + WINDOW_HOPS // 2 + 1)
    cumulative = np.vstack((np.zeros((1, 2)), np.cumsum(energies, axis=0)))
    # Use the louder of the linked channels so a panned vocal retains its level
    # and the same fader movement is applied to both sides of the stereo image.
    power = ((cumulative[right] - cumulative[left]) / (edges[right] - edges[left])[:, None]).max(axis=1)
    return 10.0 * np.log10(np.maximum(power, 1e-16))


def _active_rms(levels):
    import numpy as np

    voiced = levels[levels > -65.0]
    gate = max(-60.0, float(np.percentile(voiced, 95)) - 24.0, float(voiced.max()) - 34.0) if voiced.size else -60.0
    return levels[levels > gate], gate


def analyze_vocal_gain(app, source: Path, frames: int, stop: Event, *, auto_gain: bool, gain_rider: bool) -> dict:
    """Use the unprocessed take as a level reference for the pre-swap processors."""
    import numpy as np

    _check(stop)
    _wav(source, frames)
    settings = {}
    if auto_gain:
        _, settings["auto_gain_lufs"], _ = _measure_loudness(app, source, frames, stop)
    if gain_rider:
        active, _ = _active_rms(_linked_rms(source, frames, stop))
        settings["rider_target_dbfs"] = float(np.median(active)) if active.size else None
        settings["rider_range_db"] = float(np.clip(np.ptp(np.percentile(active, [10, 90])) / 2, 3, 6)) if active.size else 0.0
    return settings


def _rider_curve(levels, target_dbfs: float | None, range_db: float, stop: Event):
    import numpy as np

    active, gate = _active_rms(levels)
    typical = float(np.median(active)) if active.size else None
    target = float(np.clip(typical, -18.0, -12.0)) if target_dbfs is None and typical is not None and range_db else target_dbfs
    result = np.zeros_like(levels)
    if target is None or range_db == 0:
        return result, target, typical, gate

    activity = np.clip((levels - gate) / 8.0, 0.0, 1.0)
    desired = np.clip(target - levels, -range_db, range_db) * activity
    pull = 1.0 - exp(-.02 / .12)
    raise_gain = 1.0 - exp(-.02 / .32)
    current = 0.0
    for index, goal in enumerate(desired):
        if index % 1000 == 0:
            _check(stop)
        current += (goal - current) * (pull if goal < current else raise_gain)
        # Taper residual boost as the voice falls below the gate. The smooth
        # activity ramp prevents the fader from snapping at a phrase boundary.
        result[index] = min(0.0, current) + max(0.0, current) * activity[index]
    return result, target, typical, gate


def _ride_file(source: Path, target: Path, frames: int, curve, stop: Event) -> None:
    import numpy as np
    import soundfile as sf

    positions = np.arange(len(curve)) * HOP + HOP // 2
    with sf.SoundFile(source) as dry, sf.SoundFile(target, "w", RATE, 2, subtype="FLOAT", format="WAV") as wet:
        for start in range(0, frames, BLOCK):
            _check(stop)
            end = min(frames, start + BLOCK)
            data = dry.read(end - start, dtype="float32", always_2d=True)
            if len(data) != end - start:
                raise ValueError("The input WAV ended during gain riding.")
            gain = np.interp(np.arange(start, end), positions, curve)
            wet.write(data * np.power(10.0, gain / 20.0)[:, None])


def apply_gain_rider(app, source: Path, target: Path, frames: int, target_dbfs: float | None,
                     range_db: float, stop: Event) -> dict:
    """Follow active phrases with a low-rate automated fader and uniform headroom."""
    _check(stop)
    _wav(source, frames)
    if target_dbfs is not None and not isfinite(target_dbfs):
        raise ValueError("Enter a finite vocal rider target in dBFS.")
    if not isfinite(range_db) or not 0 <= range_db <= 6:
        raise ValueError("Choose a vocal rider range between 0 and 6 dB.")
    curve, effective, typical, gate = _rider_curve(_linked_rms(source, frames, stop), target_dbfs, range_db, stop)
    with TemporaryDirectory(prefix="vocal-rider-", dir=target.parent) as scratch:
        folder = Path(scratch)
        adjusted = folder / "ridden.wav"
        _ride_file(source, adjusted, frames, curve, stop)
        output, levels, trim = _headroom(app, adjusted, folder / "safe.wav", stop)
        _wav(output, frames, floating=True)
        _check(stop)
        output.replace(target)
    return {**levels, "target_dbfs": round(effective, 3) if effective is not None else None,
            "target_mode": "automatic" if target_dbfs is None else "manual",
            "typical_active_dbfs": round(typical, 3) if typical is not None else None,
            "range_db": range_db, "voice_gate_dbfs": round(gate, 3), "window_ms": 220, "hop_ms": 20,
            "applied_min_gain_db": round(float(curve.min()), 3), "applied_max_gain_db": round(float(curve.max()), 3),
            "headroom_trim_db": round(trim, 3), "peak_ceiling_dbtp": PEAK_CEILING}
