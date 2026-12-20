"""Sample the soundtrack and compose Quick Video's audio-driven graphics."""

from dataclasses import dataclass
from itertools import groupby
from math import cos, pi, sin


VISUALIZERS = ("none", "waveform", "bars", "circle")
PALETTES = {
    "ice": ("#24496f", "#478ede", "#6ee7ff", "#dff9ff"),
    "sunset": ("#713761", "#fb749e", "#ffba6b", "#fff1ce"),
    "mint": ("#20665d", "#53dccb", "#86f7be", "#e1ffe9"),
    "white": ("#576779", "#b9c7e1", "#ffffff"),
    "spectrum": ("#5445af", "#377ced", "#47dfc3", "#ffd46e", "#ff795e"),
    "aurora": ("#3b4384", "#5778e8", "#49dace", "#b8f584", "#fff6b5"),
    "ember": ("#74294f", "#cc4269", "#ff794f", "#ffcd6c", "#fff4d3"),
}
POSITIONS = {"lower": .76, "middle": .50, "upper": .25}
FFT_SIZE = 2048
WAVEFORM_POINTS = 85
BANDS = 40
COLOR_LEVELS = 12


@dataclass
class AudioFrames:
    power: list
    waveform: list
    bands: list


def analyze(source, total, fps, kind, stop):
    import numpy as np
    import soundfile as sf

    result = AudioFrames([], [], [])
    try:
        with sf.SoundFile(source) as audio:
            rate = audio.samplerate
            if audio.channels not in (1, 2):
                raise ValueError("Use a mono or stereo soundtrack for audio effects.")
            window = np.zeros((FFT_SIZE, audio.channels), dtype=np.float32)
            points = np.rint(np.linspace(0, FFT_SIZE - 1, WAVEFORM_POINTS)).astype(int)
            uses_spectrum = kind in ("bars", "circle")
            taper = np.blackman(FFT_SIZE)[:, None] / FFT_SIZE if uses_spectrum else None
            edges = np.geomspace(45, 12000, BANDS + 1)
            bins = np.clip(np.floor(edges * FFT_SIZE / rate).astype(int), 1, FFT_SIZE // 2)
            slices = [slice(start, max(start + 1, end)) for start, end in zip(bins, bins[1:])]
            previous, power = 0, 0.
            for frame in range(total):
                if frame % fps == 0 and stop.is_set():
                    raise InterruptedError("Audio effects were cancelled.")
                position = round(frame * rate / fps)
                count = position - previous
                previous = position
                if count:
                    if count >= FFT_SIZE:
                        audio.seek(min(position - FFT_SIZE, audio.frames))
                    count = min(count, FFT_SIZE)
                    data = audio.read(count, dtype="float32", always_2d=True)
                    if not np.isfinite(data).all():
                        raise ValueError("The soundtrack contains invalid samples and could not be analyzed.")
                    window[:-count] = window[count:]
                    window[-count:] = 0.
                    offset = FFT_SIZE - count
                    window[offset:offset + len(data)] = data
                channel_energy = np.mean(window ** 2, axis=0)
                energy = min(1., float(np.sqrt(channel_energy.max())) * 4.)
                power += (energy - power) * (.54 if energy > power else .20)
                result.power.append(power)
                if kind == "waveform":
                    # Preserve waveform polarity from the louder channel without phase cancellation.
                    channel = channel_energy.argmax()
                    result.waveform.append(np.clip(window[points, channel] * 2.8, -1., 1.))
                elif uses_spectrum:
                    magnitudes = np.abs(np.fft.rfft(window * taper, axis=0))
                    spectrum = magnitudes.max(axis=1)
                    peak = [spectrum[span].max() for span in slices]
                    db = 20 * np.log10(np.maximum(peak, 1e-8))
                    result.bands.append(np.clip((db + 74) / 54, 0., 1.))
    except InterruptedError:
        raise
    except (OSError, sf.LibsndfileError) as error:
        raise ValueError("The soundtrack could not be read for audio effects.") from error
    return result


def fit(width, height):
    # Leave room for the full lift and zoom even when the artwork fills the frame.
    return int(width * .90) // 2 * 2, int(height * .90) // 2 * 2


def image_motion(path, signal, index, start, frames, short, strength, fps):
    """Send frame-timed commands while leaving the output canvas dimensions fixed."""
    scale, overlay = f"scale@pulse{index}", f"overlay@lift{index}"
    last = None
    with path.open("w", encoding="ascii") as commands:
        for frame, volume in enumerate(signal.power[start:start + frames]):
            envelope = round(volume * strength, 1) / 100
            lift = round(.04 * short * envelope)
            zoom = 1 + .022 * envelope
            state = round(zoom, 4), lift
            if state == last:
                continue
            last = state
            # Start just before the desired frame to account for timestamp rounding.
            tick = max(0, frame / fps - .000001)
            y = f"(H-h)/2-{lift}"
            commands.write(f"{tick:.8f} {scale} w trunc(iw*{state[0]}/2)*2, {overlay} y {y};\n")
    return scale, overlay


def _polygon(points):
    return "m " + " l ".join(f"{round(x)} {round(y)}" for x, y in points)


def _rect(x, y, width, height):
    return _polygon(((x, y), (x + width, y), (x + width, y + height), (x, y + height)))


def _stroke(points, width):
    half = width / 2
    top = [(x, y - half) for x, y in points]
    bottom = [(x, y + half) for x, y in reversed(points)]
    return _polygon(top + bottom)


def _spoke(x, y, angle, base, length, width):
    dx, dy = cos(angle), sin(angle)
    offset_x, offset_y = -dy * width / 2, dx * width / 2
    a, b = x + dx * base, y + dy * base
    c, d = a + dx * length, b + dy * length
    return _polygon(((a + offset_x, b + offset_y), (c + offset_x, d + offset_y),
                     (c - offset_x, d - offset_y), (a - offset_x, b - offset_y)))


def _ring(x, y, radius, width):
    # Contours are wound in opposite directions so the center stays transparent.
    angles = [2 * pi * i / 80 for i in range(80)]
    outer = [(x + radius * cos(angle), y + radius * sin(angle)) for angle in angles]
    inner = [(x + (radius - width) * cos(angle), y + (radius - width) * sin(angle))
             for angle in reversed(angles)]
    return f"{_polygon(outer)} {_polygon(inner)}"


def _time(frame, fps):
    seconds, hundredths = divmod(frame * 100 // fps, 100)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours}:{minutes:02}:{seconds:02}.{hundredths:02}"


def _color(value):
    return f"&H{value[5:7]}{value[3:5]}{value[1:3]}&"


def _palette_levels(stops):
    channels = [tuple(int(color[index:index + 2], 16) for index in (1, 3, 5)) for color in stops]
    levels = []
    for level in range(COLOR_LEVELS):
        energy = level / (COLOR_LEVELS - 1)
        position = energy * (len(channels) - 1)
        start = min(int(position), len(channels) - 2)
        blend = position - start
        color = "#" + "".join(f"{int(a + (b - a) * blend + .5):02x}"
                              for a, b in zip(channels[start], channels[start + 1]))
        levels.append((color, .36 + .64 * energy))
    return levels


def _energy_level(value):
    return min(COLOR_LEVELS - 1, int(min(1., max(0., float(value))) * COLOR_LEVELS))


def _event(layer, start, end, color, path, *, opacity=1., border=1):
    alpha = f"&H{int((1 - opacity) * 255 + .5):02X}&"
    tags = rf"{{\an7\pos(0,0)\p1\1c{_color(color)}\1a{alpha}\3a&H70&\bord{border}}}"
    return f"Dialogue: {layer},{start},{end},Wave,,0,0,0,,{tags}{path}\n"


def write_visualizer(path, signal, kind, palette, position, width, height, start, end, fps, stop):
    """Write compact ASS vector shapes, avoiding large intermediate video frames."""
    short = min(width, height)
    x, y = width / 2, height * POSITIONS[position]
    span = .68 * width
    left = x - span / 2
    stops = PALETTES[palette]
    levels = _palette_levels(stops)
    stroke_width = max(2., .0036 * short)
    base_ring = _ring(x, y, .107 * short, max(1., .0015 * short)) if kind == "circle" else None
    with path.open("w", encoding="ascii") as output:
        output.write("[Script Info]\nScriptType: v4.00+\n"
                     f"PlayResX: {width}\nPlayResY: {height}\nScaledBorderAndShadow: yes\n\n"
                     "[V4+ Styles]\n"
                     "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
                     "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
                     "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
                     "Style: Wave,Arial,24,&H00FFFFFF,&H00FFFFFF,&H000A111B,&H000A111B,0,0,0,0,100,100,"
                     "0,0,1,0,0,7,0,0,0,1\n\n"
                     "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
        if kind == "waveform":
            output.write(_event(0, _time(start, fps), _time(end, fps), stops[0],
                                _rect(left, y - 1, span, 2), opacity=.42, border=0))
        elif base_ring:
            output.write(_event(0, _time(start, fps), _time(end, fps), stops[0], base_ring, opacity=.42, border=0))
        for frame in range(start, end):
            if frame % fps == 0 and stop.is_set():
                raise InterruptedError("Audio effects were cancelled.")
            opening, closing = _time(frame, fps), _time(frame + 1, fps)
            # Batch matching elements so each frame needs at most one ASS event per color.
            groups = [[] for _ in levels]
            if kind == "waveform":
                values = signal.waveform[frame]
                points = [(left + span * index / (WAVEFORM_POINTS - 1), y - .05 * short * value)
                          for index, value in enumerate(values)]
                segment_levels = (_energy_level(max(abs(a), abs(b))) for a, b in zip(values, values[1:]))
                first = 0
                for level, run in groupby(segment_levels):
                    last = first + sum(1 for _ in run)
                    groups[level].append(_stroke(points[first:last + 1], stroke_width))
                    first = last
            elif kind == "bars":
                slot = span / BANDS
                for index, value in enumerate(signal.bands[frame]):
                    edge = left + slot * (index + .24)
                    bar = max(1., float(value) * .06 * short)
                    groups[_energy_level(value)].append(_rect(edge, y - bar, .52 * slot, 2 * bar))
            else:
                for index, value in enumerate(signal.bands[frame]):
                    angle = -pi / 2 + 2 * pi * index / BANDS
                    groups[_energy_level(value)].append(_spoke(x, y, angle, .107 * short,
                                                               (.003 + .052 * value) * short, stroke_width))
            for (color, opacity), shapes in zip(levels, groups):
                if shapes:
                    output.write(_event(1, opening, closing, color, " ".join(shapes), opacity=opacity))
