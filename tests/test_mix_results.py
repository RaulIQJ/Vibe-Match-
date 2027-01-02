"""The results script: what counts as what, both guards (overall scores only, and nothing by source before all 16), and the final count."""
import itertools
import os
import re
import tempfile
import unittest
from collections import Counter
from contextlib import closing
from unittest import mock

import numpy as np
import pandas as pd

from tests import printed
from tests.made_up import add_mix, quick_db, rate_mix
import daily_mix as dm
import mix_db
import mix_results as mr

MIX = ["A"] * 8 + ["B"] * 8 + ["both"] * 2 + ["new"] * 2
ANSWER = {"like": (0, 7), "neutral": (0, 5), "dislike": (0, 4), "knew it": (1, 10)}  # the edge of each kind
GIVEAWAYS = r"(?i)\b(source|method|only|both|slot|new artist\w*|group \d|similar songs|capped|fusion|position|rank\w*|difference)\b"


class Results(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "test.db")
        self.db = quick_db(self.path)
        self.addCleanup(self.db.close)
        for patch in (mock.patch.dict(os.environ, {"VIBEMATCH_DB": self.path}), mock.patch.object(mr, "group_names", lambda: {"1": "Corridos"})):
            patch.start()
            self.addCleanup(patch.stop)

    def rate(self, mix_id, answers, overall=7):
        """Answer a mix's songs in order: kinds, or 'skipped'."""
        for song, answer in zip(mix_db.get_songs(self.db, mix_id), answers, strict=True):
            if answer == "skipped":
                mix_db.save_answer(self.db, mix_id, song["track_key"], skipped=1)
            else:
                mix_db.save_answer(self.db, mix_id, song["track_key"], knew_it=ANSWER[answer][0], rating=ANSWER[answer][1])
        mix_db.save_mix_rating(self.db, mix_id, overall)

    def stage_1(self, kinds, slots=MIX):
        """Four rated mixes with these answers, 20 per mix."""
        for n in range(4):
            mix = add_mix(self.db, stage=1, group=n + 1, slots=slots)
            self.rate(mix["mix_id"], kinds[n * 20:(n + 1) * 20])

    def whole_test(self, answer, mixes=16, slots=MIX, **kwargs):
        """All 16 mixes. answer: slot -> the kinds its songs get, over and over."""
        turns = {slot: itertools.cycle(kinds) for slot, kinds in answer.items()}
        for n in range(mixes):
            mix = add_mix(self.db, stage=1 if n < 4 else 2, group=n % 4 + 1, slots=slots, **kwargs)
            self.rate(mix["mix_id"], [next(turns[slot]) for slot in slots])

    def run_script(self, *args):
        with printed() as out, mock.patch("sys.argv", ["mix_results.py", *args]):
            mr.main()
        return out().replace("\r\n", "\n")


class Counting(Results):
    def test_what_each_answer_counts_as(self):
        def kind(knew_it, rating, skipped=0):
            return mr.kind({"knew_it": knew_it, "rating": rating, "skipped": skipped})
        self.assertEqual([kind(0, r) for r in range(1, 11)], ["dislike"] * 4 + ["neutral"] * 2 + ["like"] * 4)
        self.assertEqual({kind(1, r) for r in range(1, 11)}, {"knew it"})
        self.assertEqual({kind(None, None, 1), kind(0, 10, 1), kind(1, 1, 1)}, {"skipped"})

    def test_score_is_likes_of_all_rated_songs(self):
        self.stage_1(["like"] * 30 + ["neutral"] * 10 + ["dislike"] * 20 + ["knew it"] * 15 + ["skipped"] * 5)
        text = self.run_script()
        self.assertIn("30 likes of 75 rated songs = 40.0%", text)  # "knew it" and neutral count against, skipped not at all
        self.assertIn("Likes 30, neutral 10, dislikes 20, knew it 15, skipped 5", text)
        self.assertIn("6.5 per song, 7.0 per whole mix", text)  # (30*7 + 10*5 + 20*4 + 15*10) / 75 = 6.53
        self.assertIn("give or take 11 points", text)

    def test_passes_at_40_percent_with_more_likes_than_dislikes(self):
        for likes, dislikes, neutral, passed in ((32, 31, 17, True), (31, 20, 29, False), (40, 40, 0, False), (80, 0, 0, True), (0, 0, 80, False)):
            with self.subTest(likes=likes), tempfile.TemporaryDirectory() as folder, closing(quick_db(os.path.join(folder, "x.db"))) as db:
                before, self.db = self.db, db
                self.stage_1(["like"] * likes + ["dislike"] * dislikes + ["neutral"] * neutral)
                self.db = before
                self.assertEqual("  PASSED:" in mr.stage_1(db), passed)
                self.assertEqual("NOT PASSED" in mr.stage_1(db), not passed)

    def test_a_row_without_ratings_shows_dashes(self):
        skipped = pd.DataFrame({"kind": ["skipped"], "rating": [None]})
        for songs in (skipped, skipped.iloc[:0]):
            self.assertRegex(mr.result_table([("nothing", songs)])[1], r"0 +[01] +- +- +-$")


class Guard1(Results):
    """Stage 1 shows overall scores only."""

    def test_nothing_before_all_four_mixes_are_rated(self):
        for n in range(4):
            with self.assertRaisesRegex(SystemExit, f"{n} of stage 1's 4 mixes"):
                self.run_script()
            mix = add_mix(self.db, stage=1, group=n + 1, slots=MIX)
            self.rate(mix["mix_id"], ["like"] * 20)
        self.assertIn("STAGE 1", self.run_script())
        mix_db.save_answer(self.db, 2, mix_db.get_songs(self.db, 2)[5]["track_key"], rating=None)  # one answer is missing again
        with self.assertRaisesRegex(SystemExit, "3 of stage 1's 4 mixes"):
            self.run_script()

    def test_the_output_is_the_same_whatever_the_sources_are(self):
        """Every like came from A and every dislike from B. The output must not show it, in any way."""
        kinds = (["like"] * 8 + ["dislike"] * 8 + ["neutral"] * 4) * 4
        texts = []
        for swap in ({"A": "A", "B": "B"}, {"A": "B", "B": "A"}):
            with tempfile.TemporaryDirectory() as folder, closing(quick_db(os.path.join(folder, "x.db"))) as db:
                before, self.db = self.db, db
                self.stage_1(kinds, [swap.get(s, s) for s in MIX])
                self.db = before
                texts.append(mr.stage_1(db))
        self.assertEqual(texts[0], texts[1])
        self.assertIn("32 likes of 80", texts[0])

    def test_it_never_reads_the_sources_and_names_nothing(self):
        self.stage_1(["like", "dislike"] * 40)
        statements = []
        self.db.set_trace_callback(statements.append)
        with mock.patch.object(mix_db, "unseal", side_effect=AssertionError("sources were read")), \
                mock.patch.object(mix_db, "open_sources", side_effect=AssertionError("sources were read")):
            text = mr.stage_1(self.db)
        self.assertFalse([s for s in statements if "mix_sources" in s])
        text = text.replace("This says nothing about which method is better.", "")  # the one mention, which says exactly that
        self.assertIsNone(re.search(GIVEAWAYS, text))
        self.assertFalse([s["title"] for s in mix_db.get_songs(self.db) if s["title"] in text or s["artist"] in text])


class Guard2(Results):
    """Nothing by source before all 16 mixes are rated."""

    def test_final_refuses_until_all_16_are_rated(self):
        for n in range(16):
            for look in (lambda: self.run_script("--final"), lambda: mr.extra_round_needed(self.db)):
                with self.assertRaisesRegex(mix_db.StillBlind, f"^{n} of 16 mixes are rated") as stop:
                    look()
                self.assertIsNone(re.search(r"(?i)only|capped|fusion|%", str(stop.exception)))
            mix = add_mix(self.db, stage=1 if n < 4 else 2, group=n % 4 + 1, slots=MIX)
            self.rate(mix["mix_id"], ["like"] * 20)
            self.assertFalse(os.path.exists(mix_db.result_path(self.db)))
        self.assertIn("BLIND TEST", self.run_script("--final"))

    def test_one_missing_answer_is_enough_to_refuse(self):
        self.whole_test({slot: ["like"] for slot in set(MIX)})
        for undo, redo in ((lambda: mix_db.save_mix_rating(self.db, 16, None), lambda: mix_db.save_mix_rating(self.db, 16, 5)),
                           (lambda: mix_db.save_answer(self.db, 9, self.key(9), knew_it=None), lambda: mix_db.save_answer(self.db, 9, self.key(9), knew_it=0))):
            undo()
            with self.assertRaises(mix_db.StillBlind):
                self.run_script("--final")
            self.assertIn("STAGE 1", self.run_script())  # the overall scores still work
            redo()
        self.assertIn("BLIND TEST", self.run_script("--final"))

    def key(self, mix_id):
        return mix_db.get_songs(self.db, mix_id)[0]["track_key"]


class Final(Results):
    def test_a_clear_winner_either_way(self):
        good, bad = ["like", "like", "neutral"], ["dislike", "neutral", "knew it", "like"]
        self.whole_test({"A": good, "B": bad, "both": good, "new": bad})
        text = self.run_script("--final")
        self.assertIn("USE rank fusion: clearly better", text)
        self.assertIn("YES. The mixes can be automated", text)

    def test_the_other_way_around(self):
        good, bad = ["like", "like", "neutral"], ["dislike", "neutral", "knew it", "like"]
        self.whole_test({"A": bad, "B": good, "both": good, "new": bad})
        self.assertIn('USE "Same artist, capped": clearly better', self.run_script("--final"))

    def test_no_clear_difference_uses_the_simpler_one_which_can_still_be_too_weak(self):
        weak = ["dislike", "neutral", "knew it", "like"]
        self.whole_test({slot: weak for slot in set(MIX)})
        text = self.run_script("--final")
        self.assertIn('USE "Same artist, capped": no clear difference', text)
        self.assertIn("NO. So do not automate the mixes yet", text)

    def test_decision_follows_the_interval(self):
        self.assertEqual(mr.choose_method(0.01, 0.2)[0], "A")
        self.assertEqual(mr.choose_method(0.0, 0.2)[0], "B")
        self.assertEqual(mr.choose_method(-0.2, 0.1)[0], "B")
        self.assertEqual(mr.choose_method(-0.2, -0.01), ("B", "clearly better"))

    def test_bootstrap_matches_a_slow_version(self):
        """The same draws, worked out song by song."""
        rng = np.random.default_rng(3)
        songs = pd.DataFrame({"artist": rng.choice([f"voz {n}" for n in range(30)], 200), "slot": rng.choice(["A", "B", "both"], 200),
                              "kind": rng.choice(["like", "dislike", "skipped"], 200)})
        rated = songs[(songs["kind"] != "skipped") & (songs["slot"] != "both")]
        artists = sorted(set(rated["artist"]))
        with mock.patch.object(mr, "RESAMPLES", 200):
            diff, low, high, n = mr.compare(songs)
        gaps = []
        for draw in np.random.default_rng(mr.SEED).multinomial(len(artists), [1 / len(artists)] * len(artists), size=200):
            likes, total = Counter(), Counter()
            for song in rated.itertuples():
                times = draw[artists.index(song.artist)]
                total[song.slot] += times
                likes[song.slot] += times * (song.kind == "like")
            gaps.append(likes["A"] / total["A"] - likes["B"] / total["B"])
        share = rated.groupby("slot")["kind"].apply(lambda k: (k == "like").mean())
        np.testing.assert_allclose([diff, low, high, n], [share["A"] - share["B"], *np.percentile(gaps, [2.5, 97.5]), len(artists)])

    def test_a_methods_whole_list_is_weighted_by_hand(self):
        # Mix 1: the list has 12 of its own (2 rated: 1 like) and 8 shared (1 rated: a dislike). Mix 2: 5 own (1 like), 15 shared (3: 2 likes)
        songs = pd.DataFrame([(1, "B", "like"), (1, "B", "neutral"), (1, "B", "skipped"), (1, "both", "dislike"), (1, "A", "like"), (1, "new", "like"),
                              (2, "B", "like"), (2, "both", "like"), (2, "both", "like"), (2, "both", "dislike")], columns=["mix_id", "slot", "kind"])
        sources = {1: {"listed": {"A": 12, "B": 12, "both": 8}}, 2: {"listed": {"A": 5, "B": 5, "both": 15}}}
        score, likes, dislikes = mr.whole_list(songs, sources, "B")
        self.assertAlmostEqual(likes, 6 + 5 + 10)
        self.assertAlmostEqual(dislikes, 8 + 5)
        self.assertAlmostEqual(score, 21 / 40)

    def test_counted_once_and_answers_are_locked(self):
        self.whole_test({slot: ["like", "dislike", "like"] for slot in set(MIX)})
        first = self.run_script("--final")
        with self.assertRaises(mix_db.Locked):
            rate_mix(self.db, 1, answer=(0, 1))
        with self.db:
            self.db.execute("UPDATE ratings SET rating = 1")  # even if someone changes them anyway
        again = self.run_script("--final")
        self.assertIn("Already counted", again)
        self.assertIn(first.split("\n\nSaved to")[0], again)
        with self.assertRaisesRegex(SystemExit, "finished"):
            dm.next_mix(self.db, [1, 2, 3, 4], 3)

    def test_it_never_lists_single_songs(self):
        self.whole_test({slot: ["like", "dislike", "like"] for slot in set(MIX)})
        text = self.run_script("--final")
        self.assertFalse([s["title"] for s in mix_db.get_songs(self.db) if s["title"] in text or s["artist"] in text or s["track_key"] in text])
        self.assertIn("Group 1: Corridos", text)

    def test_says_so_when_one_method_loses_many_more_picks(self):
        likes = {slot: ["like"] for slot in set(MIX)}
        self.whole_test(likes, mixes=15)
        mix = add_mix(self.db, stage=2, group=4, slots=MIX, missed={**{f"a{n}": "A" for n in range(13)}, "b1": "B", "x": "both"})
        self.rate(mix["mix_id"], ["like"] * 20)
        text = self.run_script("--final")
        self.assertIn('13 of rank fusion, 1 of "Same artist, capped"', text)
        self.assertIn("Careful: rank fusion lost many more picks", text)


class ExtraRound(Results):
    """Too many skips: one more mix per group, then count. No other extensions."""

    def test_only_when_skips_leave_fewer_than_110_ratings(self):
        # 8 songs per source and mix are 128 ratings, so 18 skips leave exactly 110
        for skips, needed in ((18, False), (19, True)):
            with self.subTest(skips=skips), tempfile.TemporaryDirectory() as folder, closing(quick_db(os.path.join(folder, "x.db"))) as db:
                before, self.db = self.db, db
                self.whole_test({"A": ["like"], "B": ["skipped"] * skips + ["like"] * (128 - skips), "both": ["like"], "new": ["like"]})
                self.db = before
                self.assertEqual(mr.extra_round_needed(db), needed)

    def test_the_whole_way(self):
        self.whole_test({"A": ["like"], "B": ["skipped", "like", "like"], "both": ["like"], "new": ["like"]})
        with self.assertRaises(mr.NotYet) as stop:
            self.run_script("--final")
        self.assertIn("--stage 3", str(stop.exception))
        self.assertIsNone(re.search(r"(?i)rank fusion|capped|\bA\b|\bB\b", str(stop.exception)))  # it doesn't say which source
        for n in range(4):
            _, stage, group = dm.next_mix(self.db, [1, 2, 3, 4], 3)
            self.assertEqual((stage, group), (3, n + 1))
            mix = add_mix(self.db, stage=3, group=group, slots=MIX)
            with self.assertRaisesRegex(mr.NotYet, "extra round has started"):
                self.run_script("--final")
            self.rate(mix["mix_id"], ["skipped"] * 20)
        with self.assertRaisesRegex(SystemExit, "All 4 mixes of stage 3"):  # no second extension
            dm.next_mix(self.db, [1, 2, 3, 4], 3)
        self.assertIn("BLIND TEST, counted once", self.run_script("--final"))

    def test_not_before_the_16_are_rated_and_not_without_need(self):
        with self.assertRaises(mix_db.StillBlind):
            dm.next_mix(self.db, [1, 2, 3, 4], 3)
        self.whole_test({slot: ["like"] for slot in set(MIX)})
        with self.assertRaisesRegex(SystemExit, "enough ratings"):
            dm.next_mix(self.db, [1, 2, 3, 4], 3)


class NoMixes(Results):
    def test_without_a_database_it_says_what_to_do(self):
        missing = os.path.join(os.path.dirname(self.path), "missing.db")
        with mock.patch.dict(os.environ, {"VIBEMATCH_DB": missing}), self.assertRaisesRegex(SystemExit, "no mixes yet"):
            self.run_script()
        self.assertFalse(os.path.exists(missing))


if __name__ == "__main__":
    unittest.main()
