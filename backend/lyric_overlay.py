"""Burn editable lyric timing onto Quick Video's full song clock."""

from dataclasses import dataclass
from difflib import SequenceMatcher
from math import isfinite
import os
from pathlib import Path
import re
import unicodedata

from . import lyric_timing


EFFECTS = lyric_timing.EFFECTS
POSITIONS = {"upper": .20, "middle": .50, "lower": .78}
DEFAULT_STYLE = {"effect": "highlight", "position": "lower", "color": "#ffffff",
                 "accent": "#e0ba70", "font_size": 5, "box": True}
PNG = b"\x89PNG\r\n\x1a\n"
JPEG = b"\xff\xd8\xff"
MARKER_LIMIT = 2 * 1024 * 1024


def validate(lyrics, marker=None, *, duration=lyric_timing.MAX_DURATION, publish=True):
    if lyrics is None and marker is None:
        return None
    if (not isinstance(lyrics, dict) or not isinstance(lyrics.get("lines"), list)
            or (not lyrics["lines"] and (publish or not lyrics.get("unplaced")))):
        raise ValueError("Add timed lyrics before rendering a lyric video.")
    style = lyrics.get("style", {})
    if not isinstance(style, dict) or not style.keys() <= DEFAULT_STYLE.keys():
        raise ValueError("Choose supported lyric text settings.")
    style = {**DEFAULT_STYLE, **style}
    size = style["font_size"]
    if (style["effect"] not in EFFECTS or not isinstance(style["position"], str)
            or style["position"] not in POSITIONS or type(size) not in (int, float)
            or not isfinite(size) or not 3 <= size <= 9 or type(style["box"]) is not bool):
        raise ValueError("Choose a lyric effect, text position, and size from 3% to 9%.")
    for key in ("color", "accent"):
        if not isinstance(style[key], str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", style[key]):
            raise ValueError("Choose a valid lyric color.")
    lines = lyric_timing.validate_timeline(lyrics["lines"], duration) if lyrics["lines"] else []
    if publish:
        from .lrc import require_publication

        require_publication({**lyrics, "lines": lines}, accept_estimates=lyrics.get("accept_estimates") is True)
    if sum(len(line["text"].split()) for line in lines) > lyric_timing.MAX_WORDS:
        raise ValueError(f"Use no more than {lyric_timing.MAX_WORDS:,} words in this lyric video.")
    if marker is not None and (not isinstance(marker, bytes) or len(marker) > MARKER_LIMIT
                               or not marker.startswith((PNG, JPEG))):
        raise ValueError("Choose a PNG or JPEG karaoke marker under 2 MB.")
    if publish and lyrics.get("accept_estimates") is True:
        lines = [{**line, "needs_review": False} for line in lines]
    return {"lines": lines, "style": style}


def _ass_text(text):
    # libass escapes braces. A joiner prevents a literal backslash from becoming
    # an ASS newline, hard space, or command when the next character is parsed.
    return text.replace("\\", "\\\u2060").replace("{", "\\{").replace("}", "\\}")


def _ass_color(value):
    return f"&H{value[5:7]}{value[3:5]}{value[1:3]}&"


def _ass_time(seconds):
    hour, rest = divmod(round(seconds * 100), 360_000)
    minute, rest = divmod(rest, 6_000)
    second, centisecond = divmod(rest, 100)
    return f"{hour}:{minute:02}:{second:02}.{centisecond:02}"


def _event(layer, start, end, text):
    return f"Dialogue: {layer},{_ass_time(start)},{_ass_time(end)},Text,,0,0,0,,{text}"


def _font():
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for family, path in (
        ("Arial", windows / "arialbd.ttf"),
        ("Arial", Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")),
        ("DejaVu Sans", Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")),
        ("Liberation Sans", Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf")),
    ):
        if path.is_file():
            return family, path
    return "sans-serif", None


def _measure(font_path, size):
    if font_path:
        try:
            from PIL import ImageFont
            return ImageFont.truetype(str(font_path), size).getlength
        except (ImportError, OSError):
            pass

    def measure(word):
        width = 0
        for char in word:
            if unicodedata.combining(char):
                continue
            if unicodedata.east_asian_width(char) in ("F", "W"):
                width += 1
            elif char in "ilI.,\u2019'! |:;":
                width += .32
            elif char in "MW@":
                width += .94
            else:
                width += .60 if char.isupper() else .54
        return width * size

    return measure


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class Marker:
    start: float
    end: float
    x: float
    y: float
    lift: float


def _words(line):
    tokens = line["text"].split()
    timed = line.get("words", [])
    timed_text = [word["text"] for word in timed]
    if tokens == timed_text:
        return [Word(token, timing["start"], timing["end"]) for token, timing in zip(tokens, timed)]
    # Alignment omits standalone punctuation and some lines may have only
    # manual bounds. Keep matching stamps, filling only unaligned spans.
    blocks = SequenceMatcher(a=tokens, b=timed_text, autojunk=False).get_matching_blocks()
    words, cursor, location = [], 0, line["start"]
    for index, stamp, count in blocks:
        gap = tokens[cursor:index]
        limit = timed[stamp]["start"] if count else line["end"]
        weights = [sum(char.isalnum() for char in token) for token in gap]
        step = max(0, limit - location) / max(1, sum(weights))
        for token, weight in zip(gap, weights):
            end = min(limit, location + weight * step)
            words.append(Word(token, location, end))
            location = end
        for token, timing in zip(tokens[index:index + count], timed[stamp:stamp + count]):
            words.append(Word(token, timing["start"], timing["end"]))
            location = timing["end"]
        cursor = index + count
    return words


def _rows(words, measure, max_width):
    rows, row, width = [], [], 0
    spacing = measure(" ")
    for word in words:
        advance = measure(word.text)
        if row and width + spacing + advance > max_width:
            rows.append((row, width))
            row, width = [], 0
        width += advance + (spacing if row else 0)
        row.append((word, advance))
    if row:
        rows.append((row, width))
    return rows, spacing


def _layout(words, font_path, size, width, height, anchor):
    max_width = width * .84
    max_height = min(anchor, height - anchor) * 2 - min(width, height) * .14
    while True:
        measure = _measure(font_path, size)
        rows, spacing = _rows(words, measure, max_width)
        widest = max(used for _, used in rows)
        if size <= 4 or (widest <= max_width and len(rows) * size * 1.28 <= max_height):
            return size, rows, spacing
        factor = min(max_width / widest, max_height / (len(rows) * size * 1.28), .98)
        size = max(4, int(size * factor))


_CIRCLE = "m 6 0 b 9 0 12 3 12 6 b 12 9 9 12 6 12 b 3 12 0 9 0 6 b 0 3 3 0 6 0"


def _event_markers(events, marker, accent, radius):
    # The short successive moves approximate a curved bounce, with the glyph
    # touching a word's anchor both at the beginning and at the end.
    span = marker.end - marker.start
    segments = min(8, max(1, round(span * 22)))
    for i in range(segments):
        first, second = i / segments, (i + 1) / segments
        start, end = marker.start + span * first, marker.start + span * second
        top1 = marker.y - 4 * marker.lift * first * (1 - first)
        top2 = marker.y - 4 * marker.lift * second * (1 - second)
        diameter = round(200 * radius / 12)
        tags = (rf"{{\an5\move({marker.x:.2f},{top1:.2f},{marker.x:.2f},{top2:.2f})"
                rf"\p1\bord1\shad0\fscx{diameter}\fscy{diameter}\1c{accent}}}")
        events.append(_event(3, start, end, tags + _CIRCLE))


def _compose(plan, width, height, duration, custom):
    family, font_path = _font()
    style = plan["style"]
    color, accent = _ass_color(style["color"]), _ass_color(style["accent"])
    short = min(width, height)
    canvas_y = height * POSITIONS[style["position"]]
    wanted_size = round(short * style["font_size"] / 100)
    marker_size = max(2, round(short * .016) * 2)
    header = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {width}", f"PlayResY: {height}",
        "ScaledBorderAndShadow: yes", "Kerning: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
        "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Text,{family},{wanted_size},{color},{accent},&H00121212,&H60000000,-1,0,0,0,100,100,"
        "0,0,1,2,0,5,0,0,0,1", "",
        "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    events, markers = [], []
    for line in plan["lines"]:
        start, end = line["start"], min(line["end"], duration)
        if end - start < .01:
            continue
        effect = line.get("effect") or style["effect"]
        size, rows, spacing = _layout(_words(line), font_path, wanted_size, width, height, canvas_y)
        height_per_row = size * 1.28
        fade_duration = min(180, round((end - start) * 260))
        fade = rf"\fad({fade_duration},{fade_duration})" if effect == "fade" else ""
        top = canvas_y - (len(rows) - 1) * height_per_row / 2
        if style["box"]:
            padding = size * .32
            box_width = round(max(used for _, used in rows) + 2 * padding)
            box_height = round(len(rows) * height_per_row + padding * .6)
            x, y = width / 2 - box_width / 2, canvas_y - box_height / 2
            shape = f"m 0 0 l {box_width} 0 {box_width} {box_height} 0 {box_height}"
            tags = rf"{{\an7\pos({x:.2f},{y:.2f})\p1\bord0\shad0\1c&H121212&\1a&H42&{fade}}}"
            events.append(_event(0, start, end, tags + shape))
        for row_number, (row, used) in enumerate(rows):
            left = (width - used) / 2
            y = top + row_number * height_per_row
            for word, advance in row:
                x = left + advance / 2
                left += advance + spacing
                ink = _ass_text(word.text)
                outline = max(1, round(size * .047))
                tags = rf"\an5\pos({x:.2f},{y:.2f})\fs{size}\bord{outline}"
                first = max(start, word.start)
                last = min(end, word.end)
                show = first if effect == "typewriter" else start
                if end - show >= .01:
                    events.append(_event(1, show, end, "{" + tags + fade + "}" + ink))
                if effect not in ("highlight", "karaoke") or last - first < .01:
                    continue
                events.append(_event(2, first, last, "{" + tags + r"\1c" + accent + "}" + ink))
                if effect == "karaoke":
                    marker_radius = marker_size / 2 if custom else max(3, round(size * .10))
                    ground = y - size * .68 - marker_radius
                    lift = max(0, min(size * .42, ground - marker_radius))
                    marker = Marker(first, last, x, ground, lift)
                    if custom:
                        markers.append(marker)
                    else:
                        _event_markers(events, marker, accent, marker_radius)
    return "\n".join((*header, *events, "")), markers, marker_size


def _marker_axis(markers, axis):
    # A balanced time lookup only visits O(log n) branches per frame. One
    # image overlay serves the whole timeline, even for a long karaoke video.
    if len(markers) == 1:
        item = markers[0]
        start, end = item.start, item.end
        if axis == "x":
            value = f"{item.x:.3f}-w/2"
        else:
            phase = f"((t-{start:.4f})/{end - start:.4f})"
            value = f"{item.y:.3f}-h/2-{4 * item.lift:.3f}*{phase}*(1-{phase})"
        return f"if(gte(t,{start:.4f})*lt(t,{end:.4f}),{value},NAN)"
    pivot = len(markers) // 2
    left = _marker_axis(markers[:pivot], axis)
    right = _marker_axis(markers[pivot:], axis)
    return f"if(lt(t,{markers[pivot].start:.4f}),{left},{right})"


def add(filters, args, picture_count, work, width, height, duration, lyrics, marker):
    script, markers, marker_size = _compose(lyrics, width, height, duration, marker is not None)
    (work / "lyrics.ass").write_text(script, encoding="utf-8")
    filters.append("[lyric-clock]ass=filename=lyrics.ass[lyric-text]")
    if not markers:
        return "[lyric-text]", picture_count
    png = marker.startswith(PNG)
    path = work / ("lyric-marker.png" if png else "lyric-marker.jpg")
    path.write_bytes(marker)
    args.extend(["-protocol_whitelist", "file", "-f", "png_pipe" if png else "jpeg_pipe",
                 "-max_pixels", "1048576", "-threads", "1", "-i", path])
    fit = f"{marker_size}/max(iw,ih)"
    filters.append(f"[{picture_count}:v]scale=w='max(1,round(iw*{fit}))':h='max(1,round(ih*{fit}))',"
                   "setsar=1,format=yuva444p[lyric-image]")
    x, y = _marker_axis(markers, "x"), _marker_axis(markers, "y")
    filters.append(f"[lyric-text][lyric-image]overlay=x='{x}':y='{y}':format=yuv444[lyric-overlay]")
    return "[lyric-overlay]", picture_count + 1
