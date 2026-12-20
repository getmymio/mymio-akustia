"""Plain and enhanced LRC interchange on Akustia's validated lyric timeline."""

from collections.abc import Mapping
import re

from .lyric_timing import (MAX_LINES, MAX_LYRICS_LENGTH, _duration, _finite, _text,
                           align_lyrics, sectioned_lyrics, validate_timeline)


GRANULARITIES = ("line_level", "word_level")
MAX_LRC_LENGTH = 120_000
_CLOCK = r"(\d{1,3}):([0-5]\d)(?:[.:](\d{1,3}))?"
_LINE = re.compile(r"\[" + _CLOCK + r"\]")
_WORD = re.compile(r"<" + _CLOCK + r">")
_OFFSET = re.compile(r"\[offset:([+-]?\d{1,7})\]", re.IGNORECASE)
_DIRECTION = re.compile(r"\[[^\]\r\n]{1,60}\]")


class LyricError(ValueError):
    """A stable machine-readable reason together with the message shown in the workspace."""

    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason


def granularity_mode(value):
    if value not in GRANULARITIES:
        raise LyricError("invalid_lyric_granularity", "Choose line timing or word timing for the lyric export.")
    return value


def _milliseconds(match):
    minutes, seconds, fraction = match.groups()
    return (int(minutes) * 60 + int(seconds)) * 1000 + int((fraction or "0").ljust(3, "0"))


def _stamp(seconds):
    cents = round(seconds * 100)
    minutes, remainder = divmod(cents, 6000)
    seconds, fraction = divmod(remainder, 100)
    return f"{minutes:02}:{seconds:02}.{fraction:02}"


def _row(cue, *, include_section=True):
    row = {"start_ms": round(cue["start"] * 1000), "end_ms": round(cue["end"] * 1000), "text": cue["text"],
           "confidence": round(cue["confidence"], 3) if cue.get("confidence") is not None else None}
    if include_section:
        row["section"] = cue.get("section")
    return row


def _word_line(line):
    words, text = line["words"], line["text"]
    # The validated editor can have word timing for only part of a line. Keep all
    # authored text, including punctuation and any words without a timestamp.
    result = []
    cursor = 0
    for word in words:
        position = text.find(word["text"], cursor)
        if position < 0:
            return text
        result.append(text[cursor:position])
        result.append(f'<{_stamp(word["start"])}>')
        cursor = position
    result.append(text[cursor:])
    return "".join(result)


def publication_review(timing, *, accept_estimates=False):
    """The same publication decision applies to saved, exported, and burned-in lyrics."""
    if timing.get("unplaced_lines") or timing.get("unplaced"):
        return "alignment_unplaced"
    if not timing.get("lines"):
        return "alignment_empty"
    if not (timing.get("draft_only") or timing.get("review_code")
            or any(line.get("needs_review") for line in timing["lines"])):
        return None
    if accept_estimates:
        return None
    return "alignment_no_anchors" if timing.get("matched_words") == 0 else "alignment_low_confidence"


def require_publication(timing, *, accept_estimates=False):
    reason = publication_review(timing, accept_estimates=accept_estimates)
    if reason == "alignment_unplaced":
        raise LyricError(reason, "Set a time for each unplaced lyric or remove it from the timeline.")
    if reason:
        raise LyricError(reason, "Review the estimated lyric timings before exporting.")


def validate_unplaced(lines, timed):
    if (not isinstance(lines, (list, tuple)) or len(lines) + len(timed) > MAX_LINES
            or any(not isinstance(line, Mapping) or not _text(line.get("text"))
                   or (line.get("section") and not _text(line["section"], 60)) for line in lines)):
        raise LyricError("invalid_lyric_timeline", "Choose valid text for each untimed lyric line.")
    if sum(len(line["text"]) for line in (*timed, *lines)) > MAX_LYRICS_LENGTH:
        raise LyricError("invalid_lyric_timeline", "Use up to 12,000 characters in the lyric sheet.")
    return [{"text": line["text"], **({"section": line["section"]} if line.get("section") else {})} for line in lines]


def export_timeline(lines, duration, granularity, *, accept_estimates=False, unplaced_lines=0):
    """Return an interoperable LRC and a millisecond array with its full provenance."""
    granularity_mode(granularity)
    try:
        lines = validate_timeline(lines, duration)
    except ValueError as error:
        raise LyricError("invalid_lyric_timeline", str(error)) from error
    require_publication({"lines": lines, "unplaced_lines": unplaced_lines}, accept_estimates=accept_estimates)
    enhanced = granularity == "word_level"
    timestamps, tags = [], []
    for index, line in enumerate(lines):
        row = _row(line)
        text = line["text"]
        if _LINE.match(text) or _WORD.search(text):
            raise LyricError("invalid_lyric_timeline", "Remove embedded timestamps from the lyric text before exporting.")
        if enhanced:
            row["words"] = [_row(word, include_section=False) for word in line["words"]]
            text = _word_line(line)
        timestamps.append(row)
        tags.append(f'[{_stamp(line["start"])}]{text}')
        next_start = lines[index + 1]["start"] if index + 1 < len(lines) else None
        if next_start is None or _stamp(line["end"]) != _stamp(next_start):
            if _stamp(line["end"]) != _stamp(line["start"]):
                tags.append(f'[{_stamp(line["end"])}]')
    return {"lrc": "\n".join(tags) + "\n", "timestamps": timestamps, "granularity": granularity}


def _parse_document(text):
    offset, cues = 0, []
    section = None
    for row in text.removeprefix("\ufeff").splitlines():
        body = row.strip()
        if adjustment := _OFFSET.fullmatch(body):
            offset = int(adjustment[1])
            continue
        if not _LINE.match(body):
            if _DIRECTION.fullmatch(body) and ":" not in body:
                section = body[1:-1].strip() or None
            continue
        starts = []
        while tag := _LINE.match(body):
            starts.append(_milliseconds(tag))
            body = body[tag.end():]
        body = body.strip()
        if _DIRECTION.fullmatch(body):
            section = body[1:-1].strip() or None
            continue
        words = list(_WORD.finditer(body))
        lines = _WORD.sub("", body).strip()
        for onset in starts:
            relative = onset - starts[0]
            spans = [(_milliseconds(mark) + relative,
                      body[mark.end():words[index + 1].start() if index + 1 < len(words) else len(body)].strip())
                     for index, mark in enumerate(words)]
            cues.append((onset, lines, spans, section))
            if len(cues) > MAX_LINES * 2:
                raise LyricError("invalid_lrc", "The LRC file contains too many timed lines.")
    return offset, cues


def _group_cues(cues, offset, duration_ms):
    grouped = []
    for time, text, spans, section in sorted(cues, key=lambda row: row[0]):
        onset = time + offset
        if onset >= duration_ms:
            continue
        onset = max(0, onset)
        tokens = [(word_time + offset, word) for word_time, word in spans]
        if grouped and onset == grouped[-1][0]:
            previous, existing, prior, old_section, review = grouped[-1]
            if not existing and text:
                grouped[-1] = (onset, text, tokens, section, review)
            elif existing and text and existing != text:
                grouped[-1] = (previous, f"{existing} / {text}", [], old_section, True)
            continue
        grouped.append((onset, text, tokens, section, False))
    return grouped


def _timed_words(tokens, onset, end):
    words, previous = [], onset
    for index, (start, text) in enumerate(tokens):
        finish = tokens[index + 1][0] if index + 1 < len(tokens) else end
        start, finish = max(onset, previous, start), min(end, finish)
        if text and start < finish:
            words.append({"text": text, "start": start / 1000, "end": finish / 1000})
            previous = finish
    return words


def import_timeline(text, duration):
    """Read standard/enhanced LRC without invoking speech recognition."""
    try:
        duration = _duration(duration)
    except ValueError as error:
        raise LyricError("invalid_lyric_duration", str(error)) from error
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_LRC_LENGTH:
        raise LyricError("invalid_lrc", "Choose a nonempty LRC file under 120,000 characters.")
    offset, parsed = _parse_document(text)
    duration_ms = round(duration * 1000)
    groups = _group_cues(parsed, offset, duration_ms)
    lines = []
    for index, (onset, text, tokens, section, review) in enumerate(groups):
        if not text:
            continue
        explicit_end = next((start for start, word in tokens[-1:] if not word and start > onset), duration_ms)
        default_end = min(duration_ms, onset + 5_000) if explicit_end == duration_ms else explicit_end
        next_start = groups[index + 1][0] if index + 1 < len(groups) else default_end
        end = min(explicit_end, next_start)
        words = _timed_words(tokens, onset, end)
        line = {"text": text, "start": onset / 1000, "end": end / 1000, "words": words,
                "needs_review": review or any(word for _, word in tokens) and not words}
        if section:
            line["section"] = section
        lines.append(line)
    if not lines:
        raise LyricError("no_lyric_cues", "This file has no timed lyric lines within the selected audio.")
    try:
        timeline = validate_timeline(lines, duration)
    except ValueError as error:
        raise LyricError("invalid_lrc", str(error)) from error
    matched = sum(len(line["words"]) for line in timeline)
    return {"duration": duration, "lines": timeline, "matched_words": matched,
            "total_words": sum(len(line["text"].split()) for line in timeline),
            "granularity": "word_level" if matched else "line_level"}


def partial_plan(previous, region, duration):
    """Choose the lines touched by the repaint while retaining untouched timing verbatim."""
    if not isinstance(region, Mapping):
        raise LyricError("invalid_lyric_region", "Choose a start and an end for the lyric timing update.")
    start, end = region.get("start_time"), region.get("end_time")
    if not _finite(start) or not _finite(end) or not 0 <= start < end <= duration + .001 or end - start < .05:
        raise LyricError("invalid_lyric_region", "Choose a timing update of at least 0.05 seconds within the track.")
    try:
        prior_duration = _duration(previous.get("duration"))
        if abs(prior_duration - duration) > .001:
            raise ValueError("Choose a prior lyric draft with the same audio duration.")
        timeline = validate_timeline(previous.get("lines"), duration)
    except (AttributeError, ValueError) as error:
        raise LyricError("invalid_previous_timing", str(error)) from error
    end = min(end, duration)
    before, changed, after = [], [], []
    for line in timeline:
        group = before if line["end"] <= start else after if line["start"] >= end else changed
        group.append(line)
    left = min(start, changed[0]["start"]) if changed else start
    right = max(end, changed[-1]["end"]) if changed else end
    plan = {"before": before, "changed": changed, "after": after, "start": left, "end": right}
    if previous.get("unplaced_lines"):
        plan["unplaced"] = previous.get("unplaced", [])
        plan["unplaced_lines"] = previous["unplaced_lines"]
    return plan


def _sheet(lines):
    rows, last_section = [], None
    for line in lines:
        section = line.get("section")
        if section and section != last_section:
            rows.append(f"[{section}]")
        rows.append(line["text"])
        last_section = section
    return "\n".join(rows)


def _replacement_sheet(lyrics, plan):
    if not lyrics.strip():
        return _sheet(plan["changed"])
    candidate = sectioned_lyrics(lyrics)
    before = [line["text"].strip() for line in plan["before"]]
    after = [line["text"].strip() for line in plan["after"]]
    proposed = [text.strip() for text, _ in candidate]
    leading, trailing = len(before), len(after)
    end = len(proposed) - trailing
    # Full sheets are accepted as a convenience when they retain the exact outer lines.
    if leading + trailing > 0 and leading <= end and proposed[:leading] == before and proposed[end:] == after:
        return _sheet([{"text": text, "section": section} for text, section in candidate[leading:end]])
    return lyrics


def is_instrumental_edit(lyrics, plan):
    return bool(plan and lyrics.strip() and not sectioned_lyrics(_replacement_sheet(lyrics, plan)))


def merge_partial(recognition, lyrics, duration, plan):
    """Replace only the intersecting lines. Recognition times start at the crop origin."""
    part = _replacement_sheet(lyrics, plan)
    instrumental = is_instrumental_edit(lyrics, plan)
    if instrumental:
        aligned = {"lines": [], "matched_words": 0, "total_words": 0, "instrumental_region": True}
    else:
        try:
            aligned = align_lyrics(recognition, part, plan["end"] - plan["start"])
        except ValueError as error:
            if not part.strip() and str(error).startswith("No timed vocals") and (plan["before"] or plan["after"]):
                aligned = {"lines": [], "matched_words": 0, "total_words": 0}
            else:
                raise
    shifted = []
    for line in aligned["lines"]:
        origin = plan["start"]
        words = [{**word, "start": word["start"] + origin, "end": word["end"] + origin} for word in line["words"]]
        shifted.append({**line, "start": line["start"] + origin, "end": line["end"] + origin, "words": words})
    lines = [*plan["before"], *shifted, *plan["after"]]
    if lines:
        lines = validate_timeline(lines, duration)
    if plan.get("unplaced_lines"):
        aligned["unplaced"] = [*plan.get("unplaced", ()), *aligned.get("unplaced", ())]
        aligned["unplaced_lines"] = plan["unplaced_lines"] + aligned.get("unplaced_lines", 0)
    return {**aligned, "duration": duration, "lines": lines, "region": {"start_time": plan["start"],
                                                                         "end_time": plan["end"]}}
