from unittest import TestCase

from backend.lyric_timing import align_lyrics, validate_timeline


def words(text, start, distance=.4, length=.3):
    return [{"word": word, "start": start + index * distance, "end": start + index * distance + length}
            for index, word in enumerate(text.split())]


class LyricTimingTests(TestCase):
    def test_preserves_authored_polish_punctuation_and_repeated_chorus(self):
        chorus = "Zażółć — gęślą jaźń!"
        track = {
            "language": "pl",
            "cues": [{"words": words("Zazolc gesla jazn", 10)},
                     {"words": words("Znowu tutaj razem", 16)},
                     {"words": words("Zazolc gesla jazn", 27)}],
        }
        result = align_lyrics(track, chorus + "\n  Znów tutaj razem.  \n" + chorus, 35)
        one, verse, two = result["lines"]
        self.assertEqual(result["language"], "pl")
        self.assertEqual(one["text"], chorus)
        self.assertEqual(verse["text"], "  Znów tutaj razem.  ")
        self.assertEqual(two["text"], chorus)
        self.assertEqual(one["start"], 10)
        self.assertEqual(two["start"], 27)
        self.assertEqual([word["text"] for word in two["words"]], ["Zażółć", "gęślą", "jaźń!"])
        self.assertFalse(one["needs_review"])
        self.assertFalse(two["needs_review"])
        self.assertTrue(verse["needs_review"])
        self.assertEqual(result["matched_words"], 8)

    def test_missing_sung_word_can_be_estimated_between_adjacent_timed_words(self):
        recognized = words("Mam słowa nowe", 1, distance=.3, length=.3)
        result = align_lyrics(recognized, "Mam jeszcze słowa\nnowe", 4)
        first, second = result["lines"]
        self.assertTrue(first["needs_review"])
        self.assertFalse(second["needs_review"])
        self.assertEqual(result["matched_words"], 3)
        first_word, estimate, last_word = first["words"]
        self.assertLess(estimate["start"], estimate["end"])
        self.assertLessEqual(first_word["end"], estimate["start"])
        self.assertLessEqual(estimate["end"], last_word["start"])
        self.assertLessEqual(first["end"], second["start"])

    def test_unmatched_lyrics_get_a_reviewable_draft_instead_of_suggested_matches(self):
        result = align_lyrics([], "Raz dwa\ntrzy cztery", 8)
        self.assertEqual(result["matched_words"], 0)
        self.assertTrue(all(line["needs_review"] for line in result["lines"]))
        self.assertEqual(result["lines"][0]["start"], 0)
        self.assertEqual(result["lines"][-1]["end"], 8)
        with self.assertRaisesRegex(ValueError, "No timed vocals"):
            align_lyrics([], "", 8)

    def test_unmatched_early_word_does_not_fill_a_long_intro(self):
        recognized = words("intro", 0) + words("Lecimy dalej", 20)
        result = align_lyrics(recognized, "Cicho lecimy dalej", 25)
        before = result["lines"][0]["words"][0]
        self.assertGreater(before["start"], 19)
        self.assertEqual(before["end"], 20)

    def test_words_joined_by_recognizer_keep_the_real_vocal_phrase_bounds(self):
        heard = words("Wiemy", 2) + words("napewno", 3) + words("dokąd", 7)
        draft = align_lyrics(heard, "Wiemy na pewno dokąd.", 10)
        _, first, second, _ = draft["lines"][0]["words"]
        self.assertEqual(first["start"], 3)
        self.assertEqual(first["end"], second["start"])
        self.assertEqual(second["end"], 3.3)
        self.assertTrue(draft["lines"][0]["needs_review"])

    def test_flat_timestamp_and_coarse_cue_inputs_are_usable_without_a_lyric_sheet(self):
        result = align_lyrics([
            {"text": "Cześć!", "timestamp": [2, 2.3]},
            {"text": "Zaczynamy.", "timestamp": [2.5, 2.8]},
            {"text": "Ciężka przerwa", "start": 8, "end": 9, "words": []},
        ], "", 10)
        self.assertEqual([line["text"] for line in result["lines"]], ["Cześć! Zaczynamy.", "Ciężka przerwa"])
        self.assertTrue(result["lines"][-1]["needs_review"])
        self.assertEqual(result["matched_words"], 2)

    def test_validate_timeline_allows_manual_cues_and_blocks_invalid_bounds(self):
        cue = {"text": "Hej!", "start": 1, "end": 2, "effect": "typewriter"}
        self.assertEqual(validate_timeline([cue], 5)[0], {**cue, "words": [], "needs_review": False})
        for invalid in (
            {**cue, "effect": "unknown"},
            {**cue, "start": float("nan")},
            {**cue, "end": 7},
            {**cue, "words": [{"text": "Hej!", "start": .5, "end": 1.5}]},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_timeline([invalid], 5)
        with self.assertRaisesRegex(ValueError, "cannot overlap"):
            validate_timeline([cue, {**cue, "start": 1.5, "end": 3}], 5)
