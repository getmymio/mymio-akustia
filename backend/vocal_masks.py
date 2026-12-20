"""Sample-aligned edits for prepared vocal stems."""

from contextlib import ExitStack
from dataclasses import dataclass
from math import log10
from pathlib import Path
import shutil
import unicodedata

from . import vocal_split


PASSTHROUGH = "singers-original.wav"
MAX_MASKS = 100
MIN_PCM = -(1 << 31)
MAX_PCM = (1 << 31) - 256


@dataclass(frozen=True)
class Mask:
    source: str
    action: str
    first: int
    last: int
    target: str | None


@dataclass(frozen=True)
class MaskPlan:
    sources: tuple[str, ...]
    tracks: dict[str, str]
    frames: int
    rate: int
    edits: tuple[Mask, ...]

    @property
    def masks(self):
        result = []
        for edit in self.edits:
            entry = {"source": edit.source, "action": edit.action,
                     "start": edit.first / self.rate, "end": edit.last / self.rate}
            if edit.action == "move":
                entry["target"] = edit.target
            result.append(entry)
        return result


def plan_masks(masks, sources, frames, rate, *, labels=None):
    """Resolve all source time ranges and target IDs before creating files."""
    allowed = set(sources)
    if not allowed or not allowed <= vocal_split.LABELS.keys():
        raise ValueError("Choose an available prepared vocal track.")
    if type(frames) is not int or type(rate) is not int or min(frames, rate) <= 0:
        raise ValueError("The prepared stems do not have a usable audio timeline.")
    if not isinstance(masks, list) or not 1 <= len(masks) <= MAX_MASKS:
        raise ValueError(f"Add between 1 and {MAX_MASKS} vocal masks before applying them.")

    tracks = {name: (labels or {}).get(name, vocal_split.LABELS[name]) for name in sorted(allowed)}
    free = iter(name for name in vocal_split.LABELS if name not in allowed and name != vocal_split.SHARED)
    reserved = {}
    edits = []
    length = frames / rate
    for row in masks:
        if (not isinstance(row, dict) or set(row) - {"source", "action", "start", "end", "target"}
                or not isinstance(row.get("source"), str) or row["source"] not in allowed):
            raise ValueError("Choose an existing source stem for every mask.")
        source, action = row["source"], row.get("action")
        if action not in ("keep", "mute", "move"):
            raise ValueError("Choose Keep original, Mute, or Move for every mask.")
        start, end = row.get("start"), row.get("end")
        if (type(start) not in (int, float) or type(end) not in (int, float)
                or not 0 <= start < end <= length + 0.5 / rate):
            raise ValueError("The mask start and end must be within the vocal track, with the end after the start.")
        first, last = round(start * rate), min(frames, round(end * rate))
        if first >= last:
            raise ValueError("The selected mask is too short to cover an audio sample.")

        selected = row.get("target")
        if action == "move":
            if not isinstance(selected, str):
                raise ValueError("Choose a different stem or name a new stem for the moved audio.")
            if selected.startswith("new:"):
                name = unicodedata.normalize("NFC", " ".join(selected[4:].split()))
                if not name or len(name) > 48 or not name.isprintable():
                    raise ValueError("Give the new vocal stem a name using up to 48 characters.")
                key = name.casefold()
                if key not in reserved:
                    target = next(free, None)
                    if target is None:
                        raise ValueError(f"A song can have up to {vocal_split.MAX_SINGERS} separate singer stems.")
                    tracks[target] = name
                    reserved[key] = target
                target = reserved[key]
            elif selected in allowed and selected != source:
                target = selected
            else:
                raise ValueError("Choose a different existing stem for the moved audio.")
        else:
            if selected is not None:
                raise ValueError("Only a Move mask has a destination stem.")
            target = PASSTHROUGH if action == "keep" else None
        edits.append(Mask(source, action, first, last, target))

    last_by_source = {}
    for edit in sorted(edits, key=lambda item: (item.source, item.first, item.last)):
        if edit.first < last_by_source.get(edit.source, 0):
            raise ValueError("Masks on the same source stem cannot overlap. Shorten one or choose a different range.")
        last_by_source[edit.source] = edit.last
    return MaskPlan(tuple(sorted(allowed)), tracks, frames, rate, tuple(edits))


def _routing(plan, has_passthrough):
    active = {source: source for source in plan.sources}
    if has_passthrough:
        active[PASSTHROUGH] = PASSTHROUGH
    events = {plan.frames: {}}
    for edit in sorted(plan.edits, key=lambda item: item.first):
        events.setdefault(edit.last, {})[edit.source] = edit.source
        events.setdefault(edit.first, {})[edit.source] = edit.target
    cursor = 0
    for edge, changes in sorted(events.items()):
        if edge > cursor:
            destinations = {}
            for source, target in active.items():
                if target is not None:
                    destinations.setdefault(target, []).append(source)
            yield cursor, edge, destinations
        active.update(changes)
        cursor = edge


def _merge(spans):
    joined = []
    for first, last in sorted(spans):
        if joined and first <= joined[-1][1]:
            joined[-1][1] = max(joined[-1][1], last)
        else:
            joined.append([first, last])
    return joined


def _exclusive_layout(source_layout, sources, frames):
    # The whole raw stem can only be used where a track owned the timeline alone.
    spans = {}
    for source in sources:
        intervals = source_layout.get(source, ())
        if any(not isinstance(pair, (list, tuple)) or len(pair) != 2
               or any(type(edge) is not int for edge in pair) or not 0 <= pair[0] < pair[1] <= frames
               for pair in intervals):
            raise ValueError("The saved singer timing does not match the prepared stems.")
        spans[source] = _merge(intervals)
    exclusive = {}
    for source, intervals in spans.items():
        other = _merge(pair for name, ranges in spans.items() if name != source for pair in ranges)
        ranges = []
        cursor = 0
        for first, last in intervals:
            while cursor < len(other) and other[cursor][1] <= first:
                cursor += 1
            index = cursor
            while index < len(other) and other[index][0] < last:
                start, end = other[index]
                if first < start:
                    ranges.append((first, start))
                first = max(first, end)
                if first >= last:
                    break
                index += 1
            if first < last:
                ranges.append((first, last))
            cursor = index
        exclusive[source] = ranges
    return exclusive


def _mute_fades(plan):
    # Preserve exact silence inside the edit; smooth only its adjacent cut edges.
    limit = round(plan.rate * .004)
    fades = {}
    edits = sorted(plan.edits, key=lambda item: (item.source, item.first))
    for index, edit in enumerate(edits):
        if edit.action != "mute":
            continue
        before = edits[index - 1] if index else None
        after = edits[index + 1] if index + 1 < len(edits) else None
        left = before.last if before and before.source == edit.source else 0
        right = after.first if after and after.source == edit.source else plan.frames
        leading = min(limit, (edit.first - left) // 2 if left else edit.first)
        trailing = min(limit, (right - edit.last) // 2 if right < plan.frames else right - edit.last)
        if leading:
            fades.setdefault(edit.source, []).append((edit.first - leading, edit.first, False))
        if trailing:
            fades.setdefault(edit.source, []).append((edit.last, edit.last + trailing, True))
    return fades


def write_masks(sources, out, plan, stop, *, passthrough=None, raw=None, source_layout=None):
    """Apply all edits against immutable inputs and export aligned 24-bit stems."""
    import numpy as np
    import soundfile as sf

    from .adapters import _check_cancel

    if set(sources) != set(plan.sources):
        raise ValueError("The prepared source stems changed before the masks could be applied.")
    out = Path(out)
    destinations = list(plan.tracks)
    if passthrough is not None or any(edit.action == "keep" for edit in plan.edits):
        destinations.append(PASSTHROUGH)
    if any((out / name).exists() or (out / name).is_symlink() for name in destinations):
        raise ValueError("The destination already has vocal stems. Choose a new output folder.")
    if shutil.disk_usage(out).free < len(destinations) * (plan.frames * 6 + 4096):
        raise RuntimeError("There is not enough disk space to save the masked stems.")

    fades = _mute_fades(plan)
    layout = {name: [] for name in destinations}
    reductions = []
    input_paths = dict(sources)
    if passthrough is not None:
        input_paths[PASSTHROUGH] = passthrough
    exclusive = _exclusive_layout(source_layout, plan.sources, plan.frames) if raw and source_layout else {}
    block_size = 8192

    with ExitStack() as stack:
        def open_audio(path):
            audio = stack.enter_context(sf.SoundFile(path))
            vocal_split._stereo_pcm(audio)
            if (audio.samplerate, audio.frames) != (plan.rate, plan.frames):
                raise ValueError("All masked stems must use the same sample rate and song timing.")
            return audio

        originals = {name: open_audio(path) for name, path in input_paths.items()}
        raw_audio = open_audio(raw) if any(exclusive.values()) else None
        writers = {name: stack.enter_context(sf.SoundFile(out / name, "w", plan.rate, 2, subtype="PCM_24"))
                   for name in destinations}

        def read_at(audio, first, count):
            audio.seek(first)
            return vocal_split._read_pcm(audio, count).astype(np.int64)

        def summed(target, senders, first, count):
            total = np.zeros((count, 2), np.int64)
            for source in senders:
                contribution = read_at(originals[source], first, count)
                if raw_audio is not None and target == PASSTHROUGH:
                    for start, end in exclusive.get(source, ()):
                        left, right = max(start, first), min(end, first + count)
                        if left < right:
                            contribution[left - first:right - first] = read_at(raw_audio, left, right - left)
                        if end >= first + count:
                            break
                if source == target:
                    for start, end, rising in fades.get(source, ()):
                        left, right = max(start, first), min(end, first + count)
                        if left < right:
                            ramp = np.arange(left - start, right - start) / max(1, end - start - 1)
                            gain = ramp if rising else 1 - ramp
                            contribution[left - first:right - first] = np.rint(
                                contribution[left - first:right - first] * gain[:, None] / 256) * 256
                total += contribution
            return total

        for start, end, routing in _routing(plan, passthrough is not None):
            limits = {}
            for target, senders in routing.items():
                if len(senders) < 2:
                    continue
                lower = upper = 0
                for first in range(start, end, block_size):
                    _check_cancel(stop)
                    block = summed(target, senders, first, min(end - first, block_size))
                    lower, upper = min(lower, int(block.min())), max(upper, int(block.max()))
                gain = min(MAX_PCM / upper if upper > MAX_PCM else 1,
                           MIN_PCM / lower if lower < MIN_PCM else 1)
                if gain < 1:
                    limits[target] = gain
                    reductions.append({"stem": target, "start": start / plan.rate, "end": end / plan.rate,
                                       "gain_db": round(20 * log10(gain), 2)})
            for first in range(start, end, block_size):
                _check_cancel(stop)
                count = min(end - first, block_size)
                silence = np.zeros((count, 2), np.int32)
                for target, writer in writers.items():
                    if target not in routing:
                        writer.write(silence)
                        continue
                    block = summed(target, routing[target], first, count)
                    if target in limits:
                        block = np.rint(block * limits[target] / 256) * 256
                        np.clip(block, MIN_PCM, MAX_PCM, out=block)
                    block = block.astype(np.int32)
                    voiced = np.flatnonzero(block.any(axis=1))
                    if voiced.size:
                        left, right = first + int(voiced[0]), first + int(voiced[-1]) + 1
                        if layout[target] and layout[target][-1][1] == left:
                            layout[target][-1][1] = right
                        else:
                            layout[target].append([left, right])
                    writer.write(block)

    names = []
    for name, ranges in layout.items():
        if ranges:
            names.append(name)
        else:
            (out / name).unlink()
    return {"names": names, "tracks": {name: plan.tracks[name] for name in names if name != PASSTHROUGH},
            "masks": plan.masks, "layout": {name: layout[name] for name in names}, "headroom_adjustments": reductions}
