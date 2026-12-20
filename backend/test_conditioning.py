from pathlib import Path
import shutil
from threading import Event

import numpy as np
import pytest
import soundfile as sf

from backend import conditioning
from backend import music_transform as audio
from backend.akustia_runtime import Runtime
from backend.test_music_transform import tone


def source(identifier, **changes):
    return {"upload_id": f"{identifier:032x}", **changes}


def test_precedence_normalization_and_original_prompt_survive():
    settings = {"rewrite_mode": "creative_expand", "musical": {"bpm": 111, "language": "pl"},
                "inference": {"seed": 0, "guidance_scale": 1.6, "steps": 12}}
    original = "  Folk\nwith a steady beat  "
    draft = "Zwrotka 1:\nŚpiewam nocą\n\n[Refren]\nZa oknami świt"
    result = conditioning.prepare("music", original, draft, settings,
                                  extracted={"bpm": 90, "key_scale": "B♭ minor"}, defaults={"duration_seconds": 30},
                                  rewrite_result={"caption": "Highland folk, frame drum, unison voices",
                                                  "tags": ["Highland folk", "frame drum", "frame drum"],
                                                  "lyrics": "This generated verse may replace a blank draft.",
                                                  "metadata": {"bpm": 144, "language": "en", "key_scale": "G minor",
                                                               "time_signature": "6/8"}})
    assert result["original"] == {"prompt": original, "lyrics": draft}
    assert result["caption"] == "Highland folk, frame drum, unison voices"
    assert result["lyrics"] == "[Verse 1]\nŚpiewam nocą\n\n[Chorus]\nZa oknami świt"
    assert result["metadata"] == {"bpm": 111, "language": "pl", "key_scale": "Bb minor", "time_signature": "6/8",
                                  "duration_seconds": 30, "sections": ["[Verse 1]", "[Chorus]"]}
    assert result["provenance"] == {"bpm": "manual", "language": "manual", "key_scale": "reference",
                                    "time_signature": "rewrite", "duration_seconds": "default", "sections": "lyrics"}
    assert result["tags"][:2] == ["Highland folk", "frame drum"]
    assert "bpm" not in result["suggested_metadata"]
    assert "language" not in result["suggested_metadata"]
    resolved = conditioning.apply({"kind": "music"}, result)
    assert (resolved["seed"], resolved["steps"], resolved["guidance_scale"], resolved["timesignature"]) == (0, 12, 1.6, "6")


def test_unavailable_rewriter_has_reproducible_fallback_and_short_reference_uses_default_clock():
    controls = {"rewrite_mode": "creative_expand", "inference": {"seed": 0}}
    default = {"duration_seconds": 45}
    reference = {"duration_seconds": 3.6, "key_scale": "C major"}
    results = [conditioning.prepare("music", " Fiddle, fiddle; drums ", "", controls, extracted=reference, defaults=default)
               for _ in range(2)]
    assert results[0] == results[1]
    assert results[0]["rewrite_state"] == "fallback"
    assert results[0]["notices"] == ["rewrite_fallback"]
    assert results[0]["tags"] == ["Fiddle", "drums"]
    assert results[0]["metadata"]["duration_seconds"] == 45


@pytest.mark.parametrize(("workflow", "sources", "code"), [
    ("repaint", [source(1, role="style_reference")], "reference_role_invalid"),
    ("cover", [source(1), source(2)], "reference_role_invalid"),
    ("cover", [source(1), source(2), source(3)], "reference_count_invalid"),
    ("music", [source(1, start_time=3, end_time=3.2)], "reference_crop_invalid"),
    ("music", [source(1, weight=3)], "reference_weight_invalid"),
    ("mashup", [source(1), source(1)], "reference_duplicate"),
])
def test_reference_errors_use_machine_readable_codes(workflow, sources, code):
    with pytest.raises(conditioning.ConditioningError) as error:
        conditioning.parse_references(workflow, sources)
    assert error.value.code == code


def test_native_caption_format_preserves_words_locks_and_quality_defaults():
    lyrics = "[Zwrotka]\nŚpiewam, kiedy pada."
    result = conditioning.prepare("cover", "Guitars", lyrics, {
        "rewrite_mode": "ace_format", "musical": {"bpm": 91}, "inference": {"music_profile": "xl-base", "solver": "dpm3m"},
    }, rewrite_result={"caption": "Overdriven electric guitars", "lyrics": "Replaced", "metadata": {"bpm": 160}})
    assert (result["rewrite_state"], result["lyrics"], result["metadata"]["bpm"]) == ("formatted", lyrics, 91)
    assert "steps" not in result["inference"]
    assert conditioning.apply({"kind": "cover"}, result)["solver"] == "dpm3m"


@pytest.mark.parametrize("mode", ["ace_expand", "creative_expand"])
def test_native_expansion_applies_lyrics_and_tags_but_preserves_the_draft_and_locks(mode):
    draft = "[Zwrotka 1 - whispered]\nCichy las"
    locks = {"bpm": 91, "language": "pl", "duration_seconds": 45}
    expansion = {
        "provider": {"kind": "ace_expand"}, "caption": "Bowed fiddle and two voices",
        "tags": ["folk", "fiddle", "FOLK"],
        "lyrics": draft + "\nŚpi już świat (echoes)\n\n[Refren]\nWRACAJ",
        "suggested_metadata": {"bpm": 160, "language": "en", "duration_seconds": 10, "time_signature": "3/4"},
    }
    receipt = conditioning.prepare("music", "Folk", draft, {"rewrite_mode": mode, "musical": locks},
                                   rewrite_result=expansion)
    assert receipt["original"] == {"prompt": "Folk", "lyrics": draft}
    assert receipt["rewrite_state"] == "expanded"
    assert receipt["rewrite_provider"]["kind"] == "ace_expand"
    assert receipt["tags"][:2] == ["folk", "fiddle"]
    assert [tag.casefold() for tag in receipt["tags"]].count("folk") == 1
    assert receipt["suggested_metadata"] == {"time_signature": "3/4"}
    assert all(receipt["provenance"][field] == "manual" for field in locks)
    render = conditioning.apply({"kind": "music"}, receipt)
    assert render["prompt"] == expansion["caption"]
    assert render["lyrics"] == "[Verse 1 - whispered]\nCichy las\nŚpi już świat (echoes)\n\n[Chorus]\nWRACAJ"
    assert (render["bpm"], render["language"], render["duration"], render["timesignature"]) == (91, "pl", 45, "3")


@pytest.mark.parametrize("rewrite", [None, {"caption": "New caption", "lyrics": "[Verse]\n[Chorus]"},
                                     {"caption": "New caption", "lyrics": "x" * 6001}])
def test_failed_expansion_keeps_the_supplied_words_and_caption(rewrite):
    draft = "[Zwrotka]\n  Cichy las\n\n[Refren]\nWRACAJ"
    prompt = "  Quiet\nfolk  "
    receipt = conditioning.prepare("music", prompt, draft, {"rewrite_mode": "ace_expand"},
                                   rewrite_result=rewrite)
    assert receipt["rewrite_state"] == "fallback"
    assert receipt["notices"] == ["rewrite_fallback"]
    assert (receipt["caption"], receipt["lyrics"]) == (prompt, draft)
    assert "rewrite_provider" not in receipt


@pytest.mark.parametrize(("workflow", "instrumental", "draft"), [
    ("music", True, ""), ("cover", False, "[Instrumental]"), ("vocal2bgm", False, "[Zwrotka]\nWitaj"),
])
def test_expansion_protects_instrumentals_and_existing_vocal_timing(workflow, instrumental, draft):
    receipt = conditioning.prepare(workflow, "Piano", draft, {"rewrite_mode": "ace_expand"},
                                   defaults={"instrumental": instrumental, "duration_seconds": 30},
                                   rewrite_result={"caption": "Upright piano", "lyrics": "Unwanted vocals",
                                                   "suggested_metadata": {"duration_seconds": 10}})
    assert receipt["rewrite_state"] == "formatted"
    assert (receipt["caption"], receipt["lyrics"]) == ("Upright piano", draft)
    assert receipt["metadata"]["duration_seconds"] == 30


def test_prompt_tips_never_change_words_and_delivery_cues_survive_normalization():
    words = "[Zwrotka 1 - whispered] Wracam (wracam)\n[Post Chorus - live]\nTERAZ"
    prepared = conditioning.prepare("music", "folk", words, {"rewrite_mode": "normalize_only"})
    assert prepared["lyrics"] == "[Verse 1 - whispered]\nWracam (wracam)\n[Post-Chorus - live]\nTERAZ"
    assert prepared["metadata"]["sections"] == ["[Verse 1 - whispered]", "[Post-Chorus - live]"]
    assert prepared["prompt_tips"] == ["missing_detail"]
    dense = ("Lalalala " * 8 + "\n") * 4
    result = conditioning.prepare("music", "Slow acoustic folk with soft piano", dense,
                                  {"musical": {"duration_seconds": 10}})
    assert result["lyrics"] == dense
    assert set(result["prompt_tips"]) == {"unstructured", "long_lines", "dense_lyrics"}


def test_same_recording_can_supply_two_different_excerpts_and_legacy_weights_still_work():
    explicit = [source(1, role="style_reference", end_time=2, weight=.5),
                source(1, role="style_reference", start_time=2, weight=.3)]
    refs = conditioning.parse_references("mashup", explicit)
    assert [row["weight"] for row in refs] == [.5, .3]
    old = conditioning.parse_references("mashup", [source(1, weight=50), source(2, weight=30)])
    assert [row["weight"] for row in old] == [.5, .3]


def test_locked_repaint_duration_must_match_cropped_clock(tmp_path):
    recording = tone(tmp_path / "recording.wav", 5, 240)
    refs = [source(1, role="inpaint_base", start_time=2, end_time=4)]
    recipe = audio.parse_transform("repaint", refs, {"prompt": "Brush drums", "start_time": .25, "end_time": 1.5})
    receipt = conditioning.prepare("repaint", "Brush drums", "", {"musical": {"duration_seconds": 3}})
    with pytest.raises(conditioning.ConditioningError) as error:
        audio.validate_sources(conditioning.apply(recipe, receipt), [recording])
    assert error.value.code == "metadata_conflict"


def test_reference_crop_keeps_the_original_pcm24_samples(tmp_path):
    recording = tone(tmp_path / "recording.wav", 2, 241, subtype="PCM_24")
    refs = conditioning.parse_references("music", [source(1, start_time=.25, end_time=1.5)])
    cropped, = conditioning.reference_paths(None, refs, [recording], tmp_path, Event())
    assert sf.info(cropped).subtype == "PCM_24"
    original, rate = sf.read(recording, dtype="int32")
    np.testing.assert_array_equal(sf.read(cropped, dtype="int32")[0], original[rate // 4:3 * rate // 2])


def test_style_conditioning_uses_native_reference_with_its_own_clock(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg required")
    a = tone(tmp_path / "a.wav", 4, 220, rate=44100, lead=1)
    b = tone(tmp_path / "b.wav", 4, 440)
    refs = conditioning.parse_references("music", [source(1, start_time=1, end_time=3, weight=.75),
                                                    source(2, end_time=2, weight=.25)])
    settings = {"musical": {"duration_seconds": 12}, "inference": {"seed": 0, "guidance_scale": 1.4}}
    receipt = conditioning.prepare("music", "Reflect the style reference", "", settings)
    workspace = Runtime(tmp_path / "workspace", ffmpeg)
    work = tmp_path / "job"
    requested = {}

    class Engines:
        def music(self, spec, destination, report, stop):
            requested.update(spec)
            tone(destination, spec["duration"], 330)
            return {"generated_lyrics": "New words from the local planner"}

    workspace.engines = Engines()
    events = []
    assert audio.render_style_reference(workspace, receipt, refs, [a, b], work,
                                        lambda *_args, **updates: events.append(updates), Event()) == ["mix.wav", "mashup-guide.wav"]
    guide, rate = sf.read(Path(requested["reference_audio"]))
    assert (rate, len(guide), requested["seed"], requested["guidance_scale"]) == (48000, 96000, 0, 1.4)
    spectrum = np.abs(np.fft.rfft(guide[:, 0]))
    assert spectrum[440] == pytest.approx(spectrum[880] * 3, rel=.01)
    assert sf.info(work / "out" / "mix.wav").duration == 12
    assert events[-1]["transform_details"]["generated_lyrics"] == "New words from the local planner"
