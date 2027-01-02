"""Groups: clustering, numbering, my moves, and the check that real mixes wait for."""
import os
import re
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from tests import printed
import taste_groups as tg

STYLES = ["corridos", "rap", "latin", "soul"]


def made_up_similarity(per_style=12, extra=2, styles=STYLES):
    """Clear styles of made-up artists, plus a few not-yet-liked ones in each. Returns (table, liked, songs)."""
    rng = np.random.default_rng(1)
    names = [f"{s} artist {n:02}" for s in styles for n in range(per_style + extra)]
    style = np.array([s for s in range(len(styles)) for _ in range(per_style + extra)])
    base = np.where(style[:, None] == style[None, :], 0.6, 0.05) + rng.uniform(0, 0.05, (len(names), len(names)))
    table = (base + base.T) / 2
    np.fill_diagonal(table, 1.0)
    liked = [n for n in names if int(n[-2:]) < per_style]
    # corridos has the most songs, then rap, latin, soul; within a style, artist 00 has the most
    songs = {n: (len(styles) - styles.index(n.split()[0])) * 20 - int(n[-2:]) for n in liked}
    return pd.DataFrame(table, index=names, columns=names), liked, songs


class Clustering(unittest.TestCase):
    def setUp(self):
        self.table, self.liked, self.songs = made_up_similarity()

    def groups(self, **kwargs):
        rows = tg.make_groups(self.table, self.songs, self.liked, **kwargs)
        return rows, {r["artist"]: r["group"] for r in rows}

    def test_finds_the_styles_and_numbers_them_by_songs(self):
        rows, group = self.groups()
        for number, style in enumerate(STYLES, start=1):
            self.assertEqual({g for a, g in group.items() if a.startswith(style)}, {number})
        self.assertEqual(len(rows), len(self.table))  # artists I haven't liked get their closest group

    def test_moves_an_artist_that_is_closer_to_another_group(self):
        labels = np.repeat([0, 1], 5)
        labels[0] = 1  # the clustering got the first artist wrong
        table = np.full((10, 10), 0.1)
        table[:5, :5] = table[5:, 5:] = 0.8
        np.fill_diagonal(table, 1.0)
        with mock.patch.object(tg, "SpectralClustering") as fake:
            fake.return_value.fit_predict.return_value = labels
            self.assertEqual(tg.cluster(table, 2).tolist(), [0] * 5 + [1] * 5)

    def test_closeness_leaves_the_artist_itself_out(self):
        table = np.array([[1.0, 0.2, 0.4], [0.2, 1.0, 0.6], [0.4, 0.6, 1.0]])
        close = tg.closeness(table, np.array([0, 0, 1]), 2)
        np.testing.assert_allclose(close, [[0.2, 0.4], [0.2, 0.6], [0.5, 0.0]])

    def test_my_moves_survive_a_new_build(self):
        rows, group = self.groups(moves={"rap artist 03": 4})
        self.assertEqual(group["rap artist 03"], 4)
        row = next(r for r in rows if r["artist"] == "rap artist 03")
        self.assertEqual(row["script_group"], 2)  # the script's own answer is kept apart

    def test_numbers_stay_the_same_when_song_counts_change(self):
        rows, before = self.groups()
        previous = {r["artist"]: r["script_group"] for r in rows}
        self.songs = {a: 500 if a.startswith("soul") else n for a, n in self.songs.items()}  # soul is now the biggest
        self.assertNotEqual(self.groups()[1], before)
        self.assertEqual(self.groups(previous=previous)[1], before)

    def test_three_and_six_groups_work(self):
        for n in (3, 6):
            self.table, self.liked, self.songs = made_up_similarity(styles=(STYLES + ["jazz", "metal"])[:n])
            rows, group = self.groups(n_groups=n)
            self.assertEqual(set(group.values()), set(range(1, n + 1)))

    def test_a_move_to_a_group_that_is_gone_is_ignored(self):
        _, group = self.groups(moves={"rap artist 03": 9})
        self.assertEqual(group["rap artist 03"], 2)


class Check(unittest.TestCase):
    """The files go to a temporary folder."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        paths = {name: os.path.join(folder.name, file) for name, file in
                 (("GROUPS_JSON", "groups.json"), ("MOVES_CSV", "moves.csv"), ("CHECK_MD", "check.md"))}
        patch = mock.patch.multiple(tg, **paths)
        patch.start()
        self.addCleanup(patch.stop)

        self.table, self.liked, self.songs = made_up_similarity(per_style=16)
        self.songs = {a: max(n, 3) for a, n in self.songs.items()}
        self.state = self.build()
        self.script = {r["artist"]: r["script_group"] for r in self.state["artists"]}

    def build(self, plan_text="", **kwargs):
        old = tg.load_state()
        previous = {r["artist"]: r["script_group"] for r in old["artists"]} if old else None
        moves = tg.load_moves()
        return tg.save_groups(tg.make_groups(self.table, self.songs, self.liked, moves, previous, **kwargs), moves, plan_text)

    def text(self):
        with open(tg.CHECK_MD, encoding="utf-8") as f:
            return f.read()

    def fill_in(self, wrong=0, names=("Corridos", "Rap", "Latin", "Soul"), leave_blank=None):
        text = self.text()
        for g, name in enumerate(names, start=1):
            text = text.replace(f"Name of group {g}:", f"Name of group {g}: {name}")
        for n, artist in enumerate(self.state["asked"]):
            answer = self.script[artist] % 4 + 1 if n < wrong else self.script[artist]
            if artist != leave_blank:
                text = text.replace(f"| {artist} | |", f"| {artist} | {answer} |")
        with open(tg.CHECK_MD, "w", encoding="utf-8") as f:
            f.write(text)

    def record(self, answer="yes"):
        with printed() as out:
            tg.check(ask=lambda _: answer)
        return out()

    def test_new_groups_are_provisional_and_block_real_mixes(self):
        self.assertEqual(self.state["status"], "provisional")
        with self.assertRaises(tg.GroupCheckNeeded):
            tg.checked_groups()

    def test_no_groups_at_all_blocks_real_mixes(self):
        os.remove(tg.GROUPS_JSON)
        with self.assertRaises(tg.GroupCheckNeeded):
            tg.checked_groups()

    def test_the_file_does_not_give_the_answers_away(self):
        text, asked = self.text(), self.state["asked"]
        self.assertEqual(len(asked), 10)
        self.assertEqual(asked, sorted(asked))  # alphabetical, not in order of group or margin
        for artist in asked:
            lines = [line for line in text.splitlines() if artist in line]
            self.assertEqual(lines, [f"| {artist} | |"])  # not in any top 10, and no number next to it

    def test_artists_named_in_the_plan_or_moved_by_hand_are_not_asked(self):
        first, second = self.state["asked"][:2]
        tg.save_moves({second: 1})
        os.remove(tg.GROUPS_JSON)
        asked = self.build(plan_text=f"It moved 1 artist: {first} from Latin to soul.")["asked"]
        self.assertNotIn(first, asked)
        self.assertNotIn(second, asked)

    def test_eight_of_ten_passes(self):
        self.fill_in(wrong=2)
        out = self.record()
        self.assertIn("PASSED", out)
        self.assertNotIn("NOT PASSED", out)
        state = tg.checked_groups()
        self.assertEqual(state["names"]["2"], "Rap")
        self.assertIn("Status: passed", self.text())

    def test_seven_of_ten_fails(self):
        self.fill_in(wrong=3)
        self.assertIn("NOT PASSED", self.record())
        with self.assertRaises(tg.GroupCheckNeeded):
            tg.checked_groups()

    def test_a_group_i_cannot_name_fails(self):
        self.fill_in(names=("Corridos", "Rap", "none", "Soul"))
        self.assertIn("NOT PASSED", self.record())
        self.assertEqual(tg.load_state()["status"], "failed")

    def test_an_unknown_artist_counts_as_no_match(self):
        self.fill_in(wrong=2)
        text = self.text().replace(f"| {self.state['asked'][-1]} | {self.script[self.state['asked'][-1]]} |",
                                   f"| {self.state['asked'][-1]} | ? |")
        with open(tg.CHECK_MD, "w", encoding="utf-8") as f:
            f.write(text)
        self.assertIn("7 of 10", self.record())

    def test_names_work_as_answers(self):
        self.fill_in()
        names = {1: "corridos", 2: "RAP", 3: "Latin", 4: "soul"}
        text = re.sub(r"\| (\d) \|$", lambda m: f"| {names[int(m[1])]} |", self.text(), flags=re.M)
        with open(tg.CHECK_MD, "w", encoding="utf-8") as f:
            f.write(text)
        self.assertIn("10 of 10", self.record())

    def test_unfinished_answers_are_not_recorded(self):
        missing = self.state["asked"][4]
        self.fill_in(names=("Corridos", "", "Latin", "Soul"), leave_blank=missing)
        with self.assertRaises(SystemExit) as error:
            self.record()
        self.assertIn("group 2 has no name yet", str(error.exception))
        self.assertIn(missing, str(error.exception))
        self.assertEqual(tg.load_state()["status"], "provisional")

    def test_saying_no_records_nothing_and_shows_no_answers(self):
        self.fill_in(wrong=3)
        with self.assertRaises(SystemExit):
            self.record("no")
        self.assertEqual(tg.load_state()["status"], "provisional")

    def test_a_check_is_recorded_only_once(self):
        self.fill_in(wrong=3)
        self.record()
        with self.assertRaises(SystemExit):
            self.record()

    def test_a_new_build_keeps_the_check_only_if_the_groups_are_the_same(self):
        self.fill_in()
        self.record()
        self.assertEqual(self.build()["status"], "passed")
        # Two artists swap styles, so the check no longer describes these groups
        names = list(self.table.index)
        a, b = names.index("corridos artist 05"), names.index("rap artist 05")
        names[a], names[b] = names[b], names[a]
        self.table = self.table.set_axis(names).set_axis(names, axis=1)
        self.assertEqual(self.build()["status"], "provisional")
        self.assertEqual(len(tg.load_state()["checks"]), 1)  # the old result stays on record

    def test_a_new_build_does_not_erase_answers(self):
        self.fill_in(names=("none", "", "", ""), leave_blank=None)
        before = self.text()
        with self.assertRaises(SystemExit):
            self.build()
        self.assertEqual(self.text(), before)

    def test_move_and_undo(self):
        self.fill_in()
        self.record()
        with printed():
            tg.move("RAP artist 03", 4)  # upper/lower case doesn't matter
        self.assertEqual({r["artist"]: r["group"] for r in self.build()["artists"]}["rap artist 03"], 4)
        self.assertEqual(tg.load_state()["status"], "passed")  # my own move doesn't undo my check
        with printed():
            tg.move("rap artist 03", None)
        self.assertEqual({r["artist"]: r["group"] for r in tg.load_state()["artists"]}["rap artist 03"], 2)
        for artist, group in (("nobody", 1), ("rap artist 03", 7)):
            with self.assertRaises(SystemExit):
                tg.move(artist, group)


if __name__ == "__main__":
    unittest.main()
