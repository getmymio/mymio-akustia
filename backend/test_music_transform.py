import shutil
from threading import Event

import numpy as np
import pytest
import soundfile as sf

from backend import music_transform as audio
from backend.akustia_runtime import Runtime


def source(number, **details):
    return {"upload_id": f"{number:032x}", **details}


def recipe(kind, sources=None, **settings):
    return audio.parse_transform(kind, sources or [source(1)], {
        "prompt": "An acoustic arrangement", "seed": 17, **settings,
    })


def tone(path, seconds, frequency, magnitude=.35, *, lead=0, rate=audio.RATE, subtype="PCM_16", format=None):
    clock = np.arange(round(seconds * rate)) / rate
    samples = magnitude * np.sin(2 * np.pi * clock * frequency)
    samples[clock < lead] = 0
    sf.write(path, np.column_stack([samples, samples]), rate, subtype=subtype, format=format)
    return path


class FakeEngines:
    def __init__(self):
        self.requests = []
        self.separations = []

    def transform_music(self, source, target, options, work, report, stop):
        self.requests.append((source, options))
        tone(target, options["duration"], 930)
        return {"method": options["kind"], "device": "cpu"}

    def separate(self, source, directory, report, stop):
        self.separations.append(source)
        directory.mkdir()
        seconds = audio._clock(source) / audio.RATE
        return (tone(directory / "vocals.wav", seconds, 360, lead=1, rate=44100),
                tone(directory / "accompaniment.wav", seconds, 520, magnitude=.8, rate=44100))


@pytest.fixture
def runtime(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg required")
    app = Runtime(tmp_path / "store", ffmpeg)
    app.engines = FakeEngines()
    return app


def run(runtime, settings, paths, work, recovery=None, report=lambda *_args, **_kwargs: None):
    return audio.render_transform(runtime, settings, paths, work, report, Event(), recovery=recovery)


def test_transform_recipe_has_one_reproducible_seed_and_rejects_invalid_inputs(tmp_path):
    document = audio.parse_transform("cover", [source(1)], {"prompt": "Warm jazz"})
    assert type(document["seed"]) is int and 0 <= document["seed"] <= 2147483647
    assert recipe("cover", bpm=97, keyscale="B♭ minor", timesignature="6/8")["keyscale"] == "Bb minor"
    with pytest.raises(ValueError, match="different"):
        recipe("mashup", [source(1), source(1)])
    with pytest.raises(ValueError, match="influence"):
        recipe("mashup", [source(1, weight=False), source(2)])
    assert "rights_confirmed" not in recipe("cover", rights_confirmed=False)
    with pytest.raises(ValueError, match="does not apply"):
        recipe("cover", crossfade=.1)
    with pytest.raises(ValueError, match="Flow Edit"):
        recipe("cover", flow_edit_morph=True, flow_edit_source_caption="Piano solo", cover_noise_strength=.2)
    path = tone(tmp_path / "clip.wav", 2, 330)
    with pytest.raises(ValueError, match="past the end"):
        audio.validate_sources(recipe("repaint", start_time=1, end_time=3), [path])


def test_mashup_applies_offsets_and_relative_weights_before_inference(tmp_path, runtime):
    first = tone(tmp_path / "first.wav", 10, 220)
    second = tone(tmp_path / "second.wav", 10, 440, rate=44100)
    settings = recipe("mashup", [source(1, weight=3), source(2, weight=1, offset=1)],
                      duration=10, normalize_inputs=False, auto_align=False)
    work = tmp_path / "render"
    assert run(runtime, settings, [first, second], work) == ["mix.wav", "mashup-guide.wav"]
    assert {sf.info(work / "out" / name).subtype for name in ("mix.wav", "mashup-guide.wav")} == {"PCM_24"}
    guide, rate = sf.read(work / "out" / "mashup-guide.wav")
    assert rate == audio.RATE and len(guide) == 10 * rate
    first_second = abs(np.fft.rfft(guide[:rate, 0]))
    second_second = abs(np.fft.rfft(guide[rate:2 * rate, 0]))
    assert first_second[440] < 1e-4 * first_second[220]
    assert second_second[220] == pytest.approx(3 * second_second[440], rel=.01)
    assert runtime.engines.requests[0][0].name == "mashup-guide.wav"
    assert runtime.engines.requests[0][1]["seed"] == 17


def test_cover_tracks_exact_length_and_reuses_native_completion(tmp_path, runtime):
    path = tone(tmp_path / "clip.wav", 12, 330)
    settings = recipe("cover", [source(1, bpm=80, keyscale="C major")], bpm=100, keyscale="D major",
                      strength=.75, steps=8, lyrics="The moon is up")
    saved = tmp_path / "recovery"
    saved.mkdir()
    assert run(runtime, settings, [path], tmp_path / "first", saved) == ["mix.wav"]
    assert sf.info(tmp_path / "first" / "out" / "mix.wav").frames == round(9.6 * audio.RATE)
    guide, rate = sf.read(runtime.engines.requests[0][0])
    peak_bin = np.argmax(abs(np.fft.rfft(guide[rate:2 * rate, 0])))
    assert peak_bin == pytest.approx(330 * 2 ** (2 / 12), abs=2)
    assert runtime.engines.requests[0][1]["strength"] == .75
    assert runtime.engines.requests[0][1]["lyrics"] == "The moon is up"
    events = []
    assert run(runtime, settings, [path], tmp_path / "retry", saved,
               lambda *_, **updates: events.append(updates)) == ["mix.wav"]
    receipts = [event["transform_details"] for event in events if "transform_details" in event]
    assert receipts[0]["clocks"] == {"source_seconds": 12, "inference_seconds": 9.6, "output_seconds": 9.6}
    assert receipts[1] == {
        "duration": 9.6, "method": "cover", "device": "cpu", "bpm": 100,
        "keyscale": "D major", "seed": 17, "steps": 8,
        "audio_formats": {"conditioned_source": "PCM_24", "validated": "PCM_16", "checkpoint": "PCM_24"},
    }
    assert len(runtime.engines.requests) == 1


def test_accompaniment_checks_multiple_windows_and_reports_correlated_source_audio(tmp_path):
    guide = tone(tmp_path / "vocal-guide.wav", 22, 330, .4)
    backing = tone(tmp_path / "background.wav", 22, 330, .1)
    quality = audio._accompaniment_quality(backing, 22 * audio.RATE, None, None, Event(), guide=guide)
    assert quality["duration_matches"]
    assert quality["retained_guide_db"] == pytest.approx(-12.0, abs=.1)
    assert [(section["start"], section["end"]) for section in quality["sections"]] == [(0, 18), (2, 20), (4, 22)]


def test_music_delivery_clocks_distinguish_live_trim_and_export_padding(tmp_path):
    source = tone(tmp_path / "source.wav", 2, 330)
    short = tone(tmp_path / "trimmed.wav", 1, 330)
    trim = audio.delivery_clocks(source, short, Event())
    assert (trim["cropped_seconds"], trim["padded_seconds"], trim["trim_in_active_audio"]) == (1., 0., True)
    before, rate = sf.read(source)
    long = tmp_path / "padded.wav"
    sf.write(long, np.concatenate((before, np.zeros((rate, 2)))), rate)
    pad = audio.delivery_clocks(source, long, Event())
    assert (pad["cropped_seconds"], pad["padded_seconds"], pad["last_signal_seconds"]) == (0., 1., 2.)


def test_cover_keeps_timbre_reference_separate_and_invalidates_old_audio(tmp_path, runtime):
    path = tone(tmp_path / "source.wav", 8, 330)
    style = tone(tmp_path / "style.wav", 4, 550)
    settings = recipe("cover", [source(1), source(2, role="style_reference")], cover_mode="preserve", music_profile="xl-base")
    saved = tmp_path / "recovery"
    saved.mkdir()
    run(runtime, settings, [path, style], tmp_path / "first", saved)
    guide, request = runtime.engines.requests[-1]
    assert guide != request["style_reference_audio"]
    assert audio._clock(request["style_reference_audio"]) == 4 * audio.RATE
    assert request["cover_mode"] == "preserve" and "steps" not in request
    run(runtime, settings, [path, style], tmp_path / "repeat", saved)
    assert len(runtime.engines.requests) == 1
    tone(style, 4, 660)
    run(runtime, settings, [path, style], tmp_path / "new-style", saved)
    assert len(runtime.engines.requests) == 2
    run(runtime, {**settings, "shift": 2}, [path, style], tmp_path / "new-shift", saved)
    assert len(runtime.engines.requests) == 3


@pytest.mark.parametrize(("format", "subtype", "dtype"), [("WAV", "PCM_16", "int16"), ("WAVEX", "PCM_24", "int32")])
def test_repaint_only_changes_selected_samples_and_uses_local_context(tmp_path, runtime, format, subtype, dtype):
    source_path = tone(tmp_path / "clip.wav", 18, 330, subtype=subtype, format=format)
    settings = recipe("repaint", start_time=6, end_time=10, context=3, crossfade=.1, strength=1)
    work = tmp_path / "edit"
    assert run(runtime, settings, [source_path], work) == ["mix.wav", "repaint-original.wav"]
    context, local = runtime.engines.requests[0]
    assert (local["start_time"], local["end_time"], local["duration"]) == (3, 7, 10)
    original, rate = sf.read(source_path, dtype=dtype)
    result = work / "out" / "mix.wav"
    edited, _ = sf.read(result, dtype=dtype)
    assert sf.info(result).subtype == sf.info(context).subtype == subtype
    if subtype == "PCM_24":
        assert np.any((original[:6 * rate, 0] & 0xff00) != 0)
    assert len(original) == len(edited)
    np.testing.assert_array_equal(original[:6 * rate + 1], edited[:6 * rate + 1])
    np.testing.assert_array_equal(original[10 * rate - 1:], edited[10 * rate - 1:])
    assert not np.array_equal(original[7 * rate:8 * rate], edited[7 * rate:8 * rate])
    assert (work / "out" / "repaint-original.wav").read_bytes() == source_path.read_bytes()


def test_backing_isolated_and_mixed_against_unchanged_vocal_clock(tmp_path, runtime):
    vocal = tone(tmp_path / "song.wav", 8.75, 330, .6, lead=1.0)
    settings = recipe("vocal2bgm", output_mode="mix", vocal_gain=6, backing_gain=0)
    assert settings["extract_vocals"] is True
    assert settings["strength"] == .25
    work = tmp_path / "backing"
    assert run(runtime, settings, [vocal], work) == ["mix.wav", "backing.wav", "vocals.wav"]
    assert len(runtime.engines.separations) == 2
    out = work / "out"
    assert {sf.info(out / part).frames for part in ("mix.wav", "backing.wav", "vocals.wav")} == {round(8.75 * audio.RATE)}
    assert {sf.info(out / part).subtype for part in ("mix.wav", "backing.wav", "vocals.wav")} == {"PCM_24"}
    voice, _ = sf.read(out / "vocals.wav")
    mix, _ = sf.read(out / "mix.wav")
    assert np.max(np.abs(voice[:audio.RATE - 100])) < .0001
    assert .8 < np.max(np.abs(mix)) <= audio.HEADROOM + .0001


def test_tempo_estimation_ignores_silence_and_rejects_weak_periodicity():
    assert audio._infer_tempo(np.zeros(800)) is None
    clicks = np.zeros(1200)
    clicks[20::50] = 1
    inferred = audio._infer_tempo(clicks)
    assert inferred in (60, 120)


def test_cover_manual_length_updates_reference_bpm(tmp_path, runtime):
    recording = tone(tmp_path / "verse.wav", 12, 220)
    options = recipe("cover", duration=10, bpm=100)
    options["conditioning_receipt"] = {"reference_metadata": {"bpm": 100},
                                       "provenance": {"duration_seconds": "manual", "bpm": "reference"}}
    run(runtime, options, [recording], tmp_path / "faster")
    guide, request = runtime.engines.requests[0]
    assert request["bpm"] == 120
    assert audio._clock(guide) == 10 * audio.RATE
    assert request["duration"] == 10


def test_combined_tempo_pitch_falls_back_without_rubberband(tmp_path, runtime, monkeypatch):
    recording = tone(tmp_path / "verse.wav", 8, 330)
    media = runtime._media
    filters = []

    def portable(arguments, *args, **kwargs):
        filters.append(arguments[arguments.index("-af") + 1])
        if "rubberband" in filters[-1]:
            exc = ValueError("portable build")
            exc.diagnostic_tail = "No such filter: 'rubberband'"
            raise exc
        return media(arguments, *args, **kwargs)

    monkeypatch.setattr(runtime, "_media", portable)
    guide = audio._shape(runtime, recording, tmp_path / "guide.wav", Event(),
                         frames=4 * audio.RATE, shift=-6, tempo=2)
    assert filters[-1].count("atempo=") == 2
    samples, rate = sf.read(guide)
    assert len(samples) == 4 * rate
    assert np.argmax(abs(np.fft.rfft(samples[rate:2 * rate, 0]))) == pytest.approx(330 / np.sqrt(2), abs=2)


def test_official_repaint_has_clean_center_and_exact_edges_and_invalidates_legacy_cache(tmp_path, runtime):
    recording = tone(tmp_path / "verse.wav", 6, 330)
    saved = tmp_path / "checkpoints"
    saved.mkdir()
    options = recipe("repaint", start_time=1, end_time=5, strength=.75)
    run(runtime, options, [recording], tmp_path / "legacy", saved)
    options["ace_version"] = "0.1.8"
    work = tmp_path / "official"
    run(runtime, options, [recording], work, saved)
    run(runtime, options, [recording], tmp_path / "resume", saved)
    assert len(runtime.engines.requests) == 2
    assert runtime.engines.requests[-1][1]["strength"] == .75
    original, rate = sf.read(recording)
    rendered, _ = sf.read(work / "out" / "mix.wav")
    np.testing.assert_array_equal(rendered[:rate + 1], original[:rate + 1])
    np.testing.assert_array_equal(rendered[5 * rate - 1:], original[5 * rate - 1:])
    spectrum = abs(np.fft.rfft(rendered[2 * rate:3 * rate, 0]))
    assert spectrum[330] < .0001 * spectrum[930]


def test_repaint_mask_end_covers_the_last_selected_sample():
    for hop in range(1, 100):
        for count in (hop * audio.ACE_HOP, (hop - 1) * audio.ACE_HOP + 1):
            end = audio._ace_window_end(count)
            # Mirror ConditioningMaskMixin's floating-point floor division.
            assert int(end * audio.RATE // audio.ACE_HOP) == hop


@pytest.mark.parametrize("kind", ["cover", "vocal2bgm", "repaint"])
def test_short_native_windows_trim_only_decoder_padding(tmp_path, runtime, monkeypatch, kind):
    recording = tone(tmp_path / "guide.wav", 2.01, 330)
    settings = {"repaint": {"start_time": 1, "end_time": 2.01, "context": .5, "crossfade": 0},
                "vocal2bgm": {"extract_vocals": False, "output_mode": "mix"}}.get(kind, {})
    options = {**recipe(kind, **settings), "ace_version": "0.1.8", "backing_cleanup_applied": False}
    original, rate = sf.read(recording)

    def render(guide, target, request, *_):
        prepared, _ = sf.read(guide)
        expected = original[rate // 2:] if kind == "repaint" else original
        assert len(prepared) % audio.ACE_HOP == 0
        assert 0 < len(prepared) - len(expected) < audio.ACE_HOP
        np.testing.assert_array_equal(prepared[:len(expected)], expected)
        assert not prepared[len(expected):].any()
        assert round(request["duration"] * rate) == len(prepared)
        if kind == "repaint":
            assert (request["start_time"], request["end_time"]) == (.5, 1.52)
        # The official handler returns at least 128 frames at 25 Hz.
        tone(target, 5.12, 930)

    monkeypatch.setattr(runtime.engines, "transform_music", render)
    work = tmp_path / "render"
    events = []
    files = run(runtime, options, [recording], work, report=lambda *_, **details: events.append(details))
    clocks = next(event["transform_details"]["clocks"] for event in events
                  if "audio_formats" in event.get("transform_details", {}))
    assert clocks["source_seconds"] == clocks["output_seconds"] == 2.01
    assert clocks["inference_seconds"] == 5.12
    assert clocks["cropped_seconds"] == (3.61 if kind == "repaint" else 3.11)
    assert {sf.info(work / "out" / name).frames for name in files} == {len(original)}
    result, _ = sf.read(work / "out" / "mix.wav")
    if kind == "repaint":
        np.testing.assert_array_equal(result[:rate], original[:rate])
    assert np.max(abs(result[-480:])) > .2


@pytest.mark.parametrize("wrong_length", [1, 4, 6])
def test_short_native_window_rejects_unexpected_length(tmp_path, runtime, monkeypatch, wrong_length):
    def render(source, target, *_):
        tone(target, wrong_length, 930)

    monkeypatch.setattr(runtime.engines, "transform_music", render)
    options = {**recipe("cover"), "ace_version": "0.1.8"}
    with pytest.raises(RuntimeError, match="timeline"):
        run(runtime, options, [tone(tmp_path / "source.wav", 2, 330)], tmp_path / "render")


def test_mashup_syncs_offbeat_references_and_keeps_longest_auto_duration(tmp_path, runtime):
    sources = []
    for i, seconds in enumerate([10, 12]):
        # Same BPM, with the second kick track lagging by 120 ms.
        signal = np.zeros(seconds * audio.RATE, dtype=np.float32)
        attack = np.hanning(960) * .5
        for pos in range(4800 + i * 5760, len(signal), audio.RATE // 2):
            signal[pos:pos + len(attack)] = attack
        path = tmp_path / f"beat-{i}.wav"
        sf.write(path, np.column_stack([signal, signal]), audio.RATE)
        sources.append(path)
    options = recipe("mashup", [source(1, bpm=120), source(2, bpm=120)], bpm=120, duration=10,
                     normalize_inputs=False, auto_align=True)
    options["conditioning_receipt"] = {"provenance": {"duration_seconds": "reference"}}
    work = tmp_path / "aligned"
    updates = []
    run(runtime, options, sources, work, report=lambda *_, **details: updates.append(details))
    aligned, rate = sf.read(work / "out" / "mashup-guide.wav")
    details = next(x["transform_details"]["reference_alignment"] for x in updates if "transform_details" in x)
    assert details[1]["beat_adjustment_ms"] == pytest.approx(-120, abs=2)
    assert np.max(aligned[:rate, 0]) > .46
    assert len(aligned) / rate == pytest.approx(11.88, abs=.002)
    options["sources"][1]["offset"] = .2
    work = tmp_path / "manual"
    run(runtime, options, sources, work)
    manual, _ = sf.read(work / "out" / "mashup-guide.wav")
    assert len(manual) / rate == 12.2
    assert np.max(manual[:rate, 0]) == pytest.approx(.25, abs=.01)


def test_peak_control_before_pcm_conversion_and_rejects_truncated_stems(tmp_path, runtime):
    recording = tone(tmp_path / "loud.wav", 2, 440, 1.5, subtype="FLOAT", rate=44100)
    converted = audio._aligned_stem(runtime, recording, tmp_path / "ready.wav", 2 * audio.RATE, Event())
    samples, rate = sf.read(converted)
    assert len(samples) == 2 * rate and rate == audio.RATE
    spectrum = abs(np.fft.rfft(samples[:, 0]))
    assert spectrum[3 * 880] < spectrum[880] * .001
    assert .8 < np.max(abs(samples)) <= audio.HEADROOM + 1e-5
    with pytest.raises(RuntimeError, match="out of sync"):
        audio._aligned_stem(runtime, recording, tmp_path / "bad.wav", 4 * audio.RATE, Event())


def test_vocal2bgm_resamples_the_linked_stem_without_pitch_or_length_errors(tmp_path, runtime):
    source_path = tone(tmp_path / "full-mix.wav", 3, 660)
    linked = tone(tmp_path / "linked.wav", 3, 440, rate=44100)
    work = tmp_path / "accompaniment"
    settings = recipe("vocal2bgm", output_mode="mix")
    settings["backing_cleanup_applied"] = False
    audio.render_transform(runtime, settings, [source_path], work, lambda *_, **__: None, Event(),
                           linked_vocal=linked)
    vocal, rate = sf.read(work / "out" / "vocals.wav")
    assert len(vocal) == 3 * audio.RATE and rate == audio.RATE
    assert np.argmax(abs(np.fft.rfft(vocal[-rate:, 0]))) == 440
    assert not runtime.engines.separations


def test_metadata_detects_beats_on_out_of_phase_stereo(tmp_path):
    recording = tmp_path / "antiphase.wav"
    signal = np.zeros(14 * audio.RATE, dtype=np.float32)
    for pos in range(4800, len(signal), audio.RATE // 2):
        signal[pos:pos + 960] = np.hanning(960) * .5
    sf.write(recording, np.column_stack([signal, -signal]), audio.RATE)
    tempo, _ = audio._metadata(recording, Event(), wants_tempo=True, wants_key=True)
    assert tempo == 120
