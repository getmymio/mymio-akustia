"""Align a lyric sheet to word timings from the local speech recognizer."""

from collections.abc import Mapping
from dataclasses import dataclass
from difflib import SequenceMatcher
from math import isfinite
import re
from statistics import median
import unicodedata


MAX_DURATION = 600
MAX_LINES = 240
MAX_LINE_LENGTH = 240
MAX_LYRICS_LENGTH = 12_000
MAX_WORDS = 3_000
MAX_RECOGNIZED_WORDS = 4_800
EFFECTS = ("karaoke", "highlight", "fade", "typewriter", "none")
SECTION = re.compile(
    r"^(intro|verse|pre[ -]?chorus|chorus|post[ -]?chorus|bridge|outro|solo|instrumental(?: solo| break| bridge)?|"
    r"interlude|breakdown|break|hook|refrain|drop|build|coda|spoken(?: word)?|ad[ -]?libs?)\b.*$", re.IGNORECASE,
)
HEADER = re.compile(r"^\s*\[([^]\n]{1,60})\](.*)$")
REPEAT = re.compile(r"\s+[x×]\s*([2-4])$", re.IGNORECASE)


@dataclass(frozen=True)
class SpokenWord:
    text: str
    start: float
    end: float
    estimated: bool = False
    confidence: float = .95


def _finite(value):
    return type(value) is int or type(value) is float and isfinite(value)


def _duration(value):
    if not _finite(value) or not 0 < value <= MAX_DURATION:
        raise ValueError("Choose audio up to 10 minutes long for lyric timing.")
    return float(value)


def _text(value, maximum=MAX_LINE_LENGTH):
    return (isinstance(value, str) and bool(value.strip()) and len(value) <= maximum
            and not any(unicodedata.category(char) == "Cc" and char != "\t" for char in value))


def _key(text):
    # Whisper may omit diacritics or use a different apostrophe/hyphen.
    plain = unicodedata.normalize("NFKD", text.casefold().replace("ł", "l"))
    return "".join(char for char in plain if char.isalnum())


def _time_bounds(item, duration):
    start, end = item.get("start"), item.get("end")
    timestamp = item.get("timestamp")
    if isinstance(timestamp, (tuple, list)) and len(timestamp) == 2:
        start, end = timestamp
    if not _finite(start) or not _finite(end):
        return None
    start, end = max(0.0, start), min(duration, end)
    return (start, end) if end > start else None


def _source_words(items, duration):
    result = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        words = item.get("words")
        candidates = words if isinstance(words, (tuple, list)) else [item]
        before = len(result)
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                continue
            text = candidate.get("word", candidate.get("text"))
            bounds = _time_bounds(candidate, duration)
            if not _text(text) or not bounds:
                continue
            tokens = [token for token in text.split() if _key(token)]
            if not tokens:
                continue
            start, end = bounds
            count = len(tokens)
            probability = candidate.get("probability")
            estimate = count != 1 or (_finite(probability) and probability < .45)
            confidence = max(0.0, min(1.0, probability)) if _finite(probability) else .95
            if count != 1:
                confidence = min(confidence, .55)
            for index, token in enumerate(tokens):
                result.append(SpokenWord(token, start + (end - start) * index / count,
                                         start + (end - start) * (index + 1) / count, estimate, confidence))
        if isinstance(words, (tuple, list)) and before == len(result):
            bounds = _time_bounds(item, duration)
            if bounds and _text(item.get("text")):
                tokens = [token for token in item["text"].split() if _key(token)]
                start, end = bounds
                for index, token in enumerate(tokens):
                    result.append(SpokenWord(token, start + (end - start) * index / len(tokens),
                                             start + (end - start) * (index + 1) / len(tokens), True, .5))
        if len(result) > MAX_RECOGNIZED_WORDS:
            raise ValueError("Too many recognized words. Try a shorter section of the song.")
    ordered = []
    for word in sorted(result, key=lambda item: (item.start, item.end)):
        start = max(word.start, ordered[-1].end if ordered else 0.0)
        if word.end > start:
            ordered.append(SpokenWord(word.text, start, word.end, word.estimated, word.confidence))
    return ordered


def _anchors(expected, heard):
    """Choose exact matches in order. Reward adjacent words to keep repeated phrases together."""
    columns = len(heard) + 1
    previous = [0] * columns
    directions = [bytearray(columns)]
    # Count matches first. The total adjacency bonus is smaller than one exact match.
    weight = 2 * len(expected) + 1
    for wanted in expected:
        current = [0] * columns
        steps = bytearray(columns)
        last_steps = directions[-1]
        for index, spoken in enumerate(heard, 1):
            score = current[index - 1]
            if previous[index] > score:
                score = previous[index]
                steps[index] = 2
            if wanted and wanted == spoken:
                match = previous[index - 1] + weight + (2 if last_steps[index - 1] == 1 else 0)
                if match >= score:
                    score = match
                    steps[index] = 1
            current[index] = score
        previous = current
        directions.append(steps)
    row, column = len(expected), len(heard)
    result = {}
    while row and column:
        step = directions[row][column]
        if step == 1:
            result[row - 1] = column - 1
            row -= 1
            column -= 1
        elif step == 2:
            row -= 1
        else:
            column -= 1
    return result


def _approximate_spans(expected, heard, spoken, anchors):
    """Estimate near spellings and word splits inside short, already anchored runs."""
    order = [(-1, -1), *sorted(anchors.items()), (len(expected), len(heard))]
    for (first, first_source), (last, last_source) in zip(order, order[1:]):
        wanted = expected[first + 1:last]
        observed = heard[first_source + 1:last_source]
        if not 0 < len(wanted) <= 8 or not 0 < len(observed) <= 8:
            continue
        if first == -1 and last == len(expected):
            continue
        if len(wanted) == len(observed):
            for index, source in zip(range(first + 1, last), range(first_source + 1, last_source)):
                word, heard_word = expected[index], heard[source]
                if min(len(word), len(heard_word)) >= 4 and SequenceMatcher(None, word, heard_word).ratio() >= .75:
                    yield index, (spoken[source].start, spoken[source].end)
        elif all(wanted) and (joined := "".join(wanted)) == "".join(observed):
            run = spoken[first_source + 1:last_source]
            if any(second.start - first.end > .65 for first, second in zip(run, run[1:])):
                continue
            start, end = run[0].start, run[-1].end
            elapsed = 0
            for index, word in enumerate(wanted, first + 1):
                word_start = start + (end - start) * elapsed / len(joined)
                elapsed += len(word)
                yield index, (word_start, start + (end - start) * elapsed / len(joined))


def _fill_unknown(expected, spoken, assigned, duration):
    period = max(.08, min(.6, median(word.end - word.start for word in spoken) * 1.2)) if spoken else .3
    vocal_start, vocal_end = (spoken[0].start, spoken[-1].end) if spoken else (0.0, duration)
    order = [-1, *sorted(assigned), len(expected)]
    for first, last in zip(order, order[1:]):
        count = last - first - 1
        if not count:
            continue
        before, after = assigned.get(first), assigned.get(last)
        start, end = vocal_start, vocal_end
        if before:
            start = before[1]
            end = min(duration, start + period * count)
        if after:
            end = after[0]
            if not before:
                start = max(0.0, end - period * count)
        if before and after and end - start > 2 * period * count:
            padding = ((end - start) - period * count) / 2
            start, end = start + padding, end - padding
        # If Whisper packed adjacent words without a gap, borrow a little from their edges.
        shortage = max(0.0, count * .065 - (end - start))
        if shortage and before:
            trim = min((before[1] - before[0]) * .3, shortage)
            start -= trim
            assigned[first] = (before[0], start)
            shortage -= trim
        if shortage and after:
            trim = min((after[1] - after[0]) * .3, shortage)
            end += trim
            assigned[last] = (end, after[1])
        weights = [max(2, min(12, len(word))) for word in expected[first + 1:last]]
        weight = sum(weights)
        done = 0
        for index, portion in enumerate(weights, first + 1):
            assigned[index] = (start + (end - start) * (done / weight),
                               start + (end - start) * ((done + portion) / weight))
            done += portion


def _recognizer_lines(words):
    groups = [[]]
    for word in words:
        current = groups[-1]
        if current and (sum(len(item.text) + 1 for item in current) + len(word.text) > 80
                        or word.end - current[0].start > 6 or word.start - current[-1].end > .7):
            current = []
            groups.append(current)
        current.append(word)
    return [{"text": " ".join(word.text for word in group), "start": group[0].start, "end": group[-1].end,
             "words": [{"text": word.text, "start": word.start, "end": word.end, "confidence": word.confidence}
                       for word in group],
             "needs_review": any(word.estimated or word.confidence < .65 for word in group),
             "confidence": sum(word.confidence for word in group) / len(group)}
            for group in groups if group]


def validate_lyrics(lyrics):
    if not isinstance(lyrics, str) or len(lyrics) > MAX_LYRICS_LENGTH:
        raise ValueError("Use up to 12,000 characters for the lyric sheet.")
    lines = [line for line in lyrics.splitlines() if line.strip()]
    if len(lines) > MAX_LINES or any(not _text(line) for line in lines):
        raise ValueError("Use up to 240 lyric lines with at most 240 characters per line.")
    return lines


def sectioned_lyrics(lyrics):
    """Keep authored words and treat bracketed directions as timeline metadata."""
    result, body, remembered = [], [], {}
    section_name = section_type = None
    repetitions = 1

    def finish_section():
        if body:
            if section_type in {"chorus", "hook", "refrain"}:
                remembered[section_type] = body[:]
        elif section_type in remembered:
            body.extend(remembered[section_type])
        for _ in range(repetitions):
            result.extend((text, section_name) for text in body)
        body.clear()

    for line in validate_lyrics(lyrics):
        match = HEADER.match(line)
        if match:
            header, remaining = match.groups()
            header = header.strip()
            if section_match := SECTION.fullmatch(header):
                finish_section()
                section_type = section_match.group(1).casefold()
                repeated = REPEAT.search(header)
                section_name = header[:repeated.start()] if repeated else header
                repetitions = int(repeated[1]) if repeated else 1
            if not remaining.strip():
                continue
            line = remaining.lstrip()
        if _key(line):
            body.append(line)
    finish_section()
    if len(result) > MAX_LINES or sum(len(text) for text, _ in result) > MAX_LYRICS_LENGTH:
        raise ValueError("Repeated sections expand beyond the lyric sheet limit. Enter fewer repeats.")
    return result


def align_lyrics(segments, lyrics, duration):
    """Return seconds aligned to the source and flag timing that needs a listening pass."""
    duration = _duration(duration)
    language = None
    if isinstance(segments, Mapping):
        language = segments.get("language")
        segments = segments.get("cues", segments.get("segments", segments.get("words", [])))
    if not isinstance(segments, (tuple, list)):
        raise ValueError("The local recognizer did not return a lyric timeline.")
    lines = sectioned_lyrics(lyrics)
    spoken = _source_words(segments, duration)
    unplaced = []
    if not lines:
        if not spoken:
            raise ValueError("No timed vocals were recognized. Try a cleaner vocal stem or enter the lyrics.")
        draft = _recognizer_lines(spoken)
        matched, total = sum(not word.estimated for word in spoken), len(spoken)
    else:
        authored = [[token for token in line.split() if _key(token)] or [line] for line, _ in lines]
        expected = [_key(word) for tokens in authored for word in tokens]
        if len(expected) > MAX_WORDS:
            raise ValueError("Use up to 3,000 words in the lyric sheet.")
        heard = [_key(word.text) for word in spoken]
        anchors = _anchors(expected, heard)
        known = {index for index, source in anchors.items() if not spoken[source].estimated}
        confidence = {index: spoken[source].confidence for index, source in anchors.items()}
        assigned = {index: (spoken[source].start, spoken[source].end)
                    for index, source in anchors.items()}
        approximations = dict(_approximate_spans(expected, heard, spoken, anchors))
        confidence.update((index, .6) for index in approximations)
        assigned.update(approximations)
        _fill_unknown(expected, spoken, assigned, duration)
        draft = []
        cursor = 0
        previous = 0.0
        for (line, section), tokens in zip(lines, authored):
            indices = range(cursor, cursor + len(tokens))
            start = min(duration, max(previous, assigned[cursor][0]))
            end = min(duration, assigned[indices[-1]][1])
            cursor += len(tokens)
            if end - start < .001:
                unplaced.append({"text": line, **({"section": section} if section else {})})
                continue
            words = []
            next_start = start
            for index, token in zip(indices, tokens):
                before, after = assigned[index]
                before, after = max(next_start, before), min(end, after)
                if _key(token) and after > before:
                    words.append({"text": token, "start": before, "end": after,
                                  "confidence": confidence.get(index, .2 if spoken else 0.0)})
                    next_start = after
            score = sum(confidence.get(index, .2 if spoken else 0.0) for index in indices) / len(tokens)
            entry = {"text": line, "start": start, "end": end, "words": words,
                     "needs_review": score < .65 or not all(index in known for index in indices), "confidence": score}
            if section:
                entry["section"] = section
            draft.append(entry)
            previous = end
        matched, total = len(known), len(expected)
    result = {"duration": duration, "lines": validate_timeline(draft, duration),
              "matched_words": matched, "total_words": total}
    if unplaced:
        result.update(unplaced_lines=len(unplaced), unplaced=unplaced)
    if matched < total or result.get("unplaced_lines") or any(line["confidence"] < .65 for line in draft):
        result["review_code"] = "alignment_low_confidence"
    if _text(language, 32):
        result["language"] = language
    return result


def validate_timeline(lines, duration):
    """Validate editable cues and return only the supported fields used by export."""
    duration = _duration(duration)
    if not isinstance(lines, (list, tuple)) or not 1 <= len(lines) <= MAX_LINES:
        raise ValueError("Choose between 1 and 240 lyric lines.")
    result = []
    previous = 0.0
    characters = 0
    count = 0
    # Tolerate millisecond rounding at the end of the selected audio.
    tolerance = .001
    for item in lines:
        if not isinstance(item, Mapping) or not _text(item.get("text")):
            raise ValueError("Each lyric line must contain 1 to 240 characters.")
        start, end = item.get("start"), item.get("end")
        if (not _finite(start) or not _finite(end) or start < previous - tolerance or end <= start
                or end > duration + tolerance or start < 0):
            raise ValueError("Lyric lines must be in order, within the audio, and cannot overlap.")
        start, end = max(previous, start), min(duration, end)
        if end <= start:
            raise ValueError("Each lyric line needs a positive duration within the audio.")
        effect = item.get("effect")
        if effect is not None and effect not in EFFECTS:
            raise ValueError("Choose a supported lyric effect for each line.")
        words = item.get("words", [])
        if not isinstance(words, (list, tuple)):
            raise ValueError("Choose valid word timings for the lyric lines.")
        timed = []
        word_before = start
        for word in words:
            if not isinstance(word, Mapping) or not _text(word.get("text")):
                raise ValueError("Choose valid word timings for the lyric lines.")
            begin, finish = word.get("start"), word.get("end")
            if (not _finite(begin) or not _finite(finish) or begin < word_before - tolerance
                    or finish <= begin or finish > end + tolerance):
                raise ValueError("Word timings must be in order and within their lyric line.")
            begin, finish = max(word_before, begin), min(end, finish)
            if finish > begin:
                entry = {"text": word["text"], "start": begin, "end": finish}
                _copy_confidence(word, entry)
                timed.append(entry)
                word_before = finish
        cue = {"text": item["text"], "start": start, "end": end, "words": timed,
               "needs_review": item.get("needs_review") is True}
        if effect is not None:
            cue["effect"] = effect
        if section := item.get("section"):
            if not _text(section, 60):
                raise ValueError("Choose a valid lyric section name.")
            cue["section"] = section
        _copy_confidence(item, cue)
        characters += len(cue["text"])
        count += len(words)
        previous = end
        result.append(cue)
    if characters > MAX_LYRICS_LENGTH or count > MAX_WORDS:
        raise ValueError("Use up to 12,000 characters and 3,000 timed words.")
    return result


def _copy_confidence(source, result):
    if (confidence := source.get("confidence")) is not None:
        if not _finite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Lyric confidence must be between zero and one.")
        result["confidence"] = float(confidence)
