"""The mix builder: slots, limits, new artists, no repeats, stopping and continuing, and the group check it waits for."""
import os
import re
import tempfile
import unittest
from collections import Counter, defaultdict
from contextlib import closing
from unittest import mock

import numpy as np
import pandas as pd

from tests import printed
from tests.made_up import add_mix, describe, fake_lastfm, find_everything, library, rate_mix, world
import blocklist as bl
import daily_mix as dm
import mix_db
import taste_groups as tg
from spotify_ids import Miss, SearchStopped

SLOTS = {"A": 8, "B": 8, "both": 2, "new": 2}


def ranked(a, b, n=200):
    """Two rankings of songs 0..n-1 that start with the given songs; the rest follows in order."""
    return {m: list(top) + [i for i in range(n) if i not in top] for m, top in (("A", a), ("B", b))}


class Slots(unittest.TestCase):
    """choose(): songs are plain numbers here. Unless a test says otherwise, every song has its own artist."""

    def choose(self, a, b, labels=None, new=(150, 151, 152), a_first=True):
        labels = np.arange(200) if labels is None else np.array(labels)
        new_artist = np.isin(np.arange(200), new)
        mix, listed = dm.choose(ranked(a, b), labels, new_artist, a_first)
        self.assertEqual((listed["A"] + listed["both"], listed["B"] + listed["both"]), (20, 20))
        self.assertEqual(len({song for song, _ in mix}), len(mix))
        self.assertLessEqual(max(Counter(labels[song] for song, _ in mix).values()), 2)
        return mix, listed["both"]

    def songs(self, mix, slot):
        return [song for song, s in mix if s == slot]

    def test_eight_of_each_two_both_two_new(self):
        # 5 songs on both lists (0-4), then 15 of its own each
        mix, shared = self.choose([*range(10, 25), 0, 1, 2, 3, 4], [*range(30, 45), 4, 3, 2, 1, 0])
        self.assertEqual((Counter(slot for _, slot in mix), shared), (SLOTS, 5))
        self.assertEqual(self.songs(mix, "A"), list(range(10, 18)))  # the highest-ranked ones
        self.assertEqual(self.songs(mix, "B"), list(range(30, 38)))
        self.assertEqual(self.songs(mix, "new"), [150, 151])

    def test_songs_on_both_lists_go_by_their_place_on_both(self):
        # song 5 is 1st and 3rd, song 6 is 2nd and 1st, song 7 is 3rd and 2nd
        mix, _ = self.choose([5, 6, 7, *range(10, 27)], [6, 7, 5, *range(30, 47)])
        self.assertEqual(self.songs(mix, "both"), [6, 5])

    def test_a_and_b_take_turns(self):
        for a_first in (True, False):
            mix, _ = self.choose(range(10, 30), range(40, 60), a_first=a_first)
            self.assertEqual([slot for _, slot in mix[:16]], (["A", "B"] if a_first else ["B", "A"]) * 8)

    def test_both_methods_get_the_same_smaller_number_when_one_runs_out(self):
        # They share 14 songs, so each has 6 of its own. B's last two are by an artist who already has two songs in the mix, from A
        labels = list(range(200))
        labels[20] = labels[21] = labels[34] = labels[35]
        mix, shared = self.choose([*range(20, 26), *range(14)], [*range(30, 36), *range(14)], labels)
        self.assertEqual(shared, 14)
        self.assertEqual(Counter(slot for _, slot in mix), {"A": 4, "B": 4, "both": 10, "new": 2})

    def test_the_two_lists_can_be_the_same(self):
        mix, shared = self.choose(range(20), range(20))
        self.assertEqual((Counter(slot for _, slot in mix), shared), ({"both": 18, "new": 2}, 20))

    def test_at_most_two_songs_per_artist_in_the_whole_mix(self):
        # Only 10 artists, so the 20 songs must be exactly two by each, whatever slot they're in
        labels = [n % 10 for n in range(200)]
        mix, _ = self.choose(range(0, 40), range(5, 45), labels, new=range(100, 200))
        self.assertEqual(set(Counter(labels[song] for song, _ in mix).values()), {2})
        self.assertEqual(len(mix), 20)

    def test_new_artists_come_from_as_ranking_even_far_down(self):
        order = ranked(range(10, 30), range(40, 60))
        order["A"].remove(190)
        order["A"].insert(100, 190)  # the first new artist is at place 101 for A, and nearly last for B
        new_artist = np.isin(np.arange(200), [150, 190])
        mix, _ = dm.choose(order, np.arange(200), new_artist, True)
        self.assertEqual(self.songs(mix, "new"), [190, 150])

    def test_without_new_artists_songs_on_both_lists_fill_up(self):
        mix, _ = self.choose([*range(10, 25), *range(5)], [*range(30, 45), *range(5)], new=[])
        self.assertEqual(Counter(slot for _, slot in mix), {"A": 8, "B": 8, "both": 4})

    def test_a_small_group_gives_a_shorter_mix(self):
        mix, _ = dm.choose({"A": [0, 1, 2], "B": [2, 1, 0]}, np.arange(3), np.array([False] * 3), True)
        self.assertEqual(len(mix), 3)


class Replacing(unittest.TestCase):
    """choose_playable(): a song that can't be used is replaced by the next one from the same source."""

    def run_it(self, unusable=(), stop_after=None):
        asked = []

        def find(song):
            if stop_after is not None and len(asked) >= stop_after:
                raise SearchStopped("limit")
            asked.append(song)
            if song in unusable:
                raise Miss("not found")
            return f"id{song}", None
        order = ranked([*range(10, 27), 0, 1, 2], [*range(30, 47), 0, 1, 2])
        result = dm.choose_playable(order, np.arange(200), np.isin(np.arange(200), [150, 151, 152]), True, find, np.random.default_rng(1))
        return result, asked

    def test_the_replacement_comes_from_the_same_source(self):
        (mix, _, found, missed), asked = self.run_it(unusable=[10, 12, 31, 0, 150])
        by_slot = defaultdict(list)
        for song, slot in mix:
            by_slot[slot].append(song)
        self.assertEqual(by_slot["A"], [11, 13, 14, 15, 16, 17, 18, 19])
        self.assertEqual(by_slot["B"], [30, 32, 33, 34, 35, 36, 37, 38])
        self.assertEqual(by_slot["both"], [1, 2])
        self.assertEqual(by_slot["new"], [151, 152])
        self.assertEqual({song: m["slot"] for song, m in missed.items()}, {10: "A", 12: "A", 31: "B", 0: "both", 150: "new"})
        self.assertEqual(len(asked), len(set(asked)))  # nothing is looked up twice
        self.assertEqual(set(found), {song for song, _ in mix})

    def test_songs_are_not_looked_up_source_by_source(self):
        (mix, *_), asked = self.run_it()
        slot = dict(mix)
        self.assertNotEqual([slot[s] for s in asked], sorted(slot[s] for s in asked))
        self.assertNotEqual(asked, [song for song, _ in mix])

    def test_running_out_of_searches_stops_everything(self):
        with self.assertRaises(SearchStopped):
            self.run_it(stop_after=3)


class Building(unittest.TestCase):
    """build_mix() on a made-up world, in a temporary database."""

    @classmethod
    def setUpClass(cls):
        cls.world = world()
        cls.taste = describe(cls.world)
        cls.songs = cls.taste["songs"].set_index("track_key")

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.db = self.open("test.db")
        patch = fake_lastfm(self.world["catalog"]["tracks"])
        patch.__enter__()
        self.addCleanup(patch.__exit__, None, None, None)

    def open(self, name):
        db = mix_db.connect(os.path.join(self.folder, name))
        self.addCleanup(db.close)
        return db

    def build(self, group=1, look_up=find_everything, db=None, taste=None, stage=1):
        db = db or self.db
        return dm.build_mix(db, taste or self.taste, mix_db.start_mix(db, stage, group, "2027-01-01", dm.RULES), look_up)

    def rows(self, mix, db=None):
        return [s["track_key"] for s in mix_db.get_songs(db or self.db, mix["mix_id"])]

    def sources(self, mix, db=None):
        block = (db or self.db).execute("SELECT sealed FROM mix_sources WHERE mix_id = ?", (mix["mix_id"],)).fetchone()[0]
        return mix_db.unseal(block)

    def test_sixteen_mixes_keep_every_rule(self):
        titles, recordings = [], []
        for n in range(16):
            group = n % 4 + 1
            mix = self.build(group, stage=1 if n < 4 else 2)
            keys = self.rows(mix)
            songs = self.songs.loc[keys]
            slots = Counter(slot for slot, *_ in self.sources(mix)["songs"].values())
            self.assertEqual((mix["status"], mix["liked_songs"], len(keys)), ("ready", 36, 20))
            self.assertEqual(set(songs["group"]), {group})
            self.assertLessEqual(songs["label"].value_counts().max(), 2)
            self.assertGreaterEqual(songs["new_artist"].sum(), 2)
            self.assertFalse((songs["blocked"] | songs["liked"]).any())
            self.assertEqual((slots["A"], slots["new"], slots.total()), (slots["B"], 2, 20))
            self.assertEqual({key: bool(new) for key, (*_, new) in self.sources(mix)["songs"].items()}, songs["new_artist"].to_dict())
            titles += songs["title_key"].tolist()
        self.assertEqual(len(titles), len(set(titles)))
        recordings = [s["spotify_id"] for s in mix_db.get_songs(self.db)]
        self.assertEqual(len(recordings), len(set(recordings)))

    def test_the_order_hides_the_slots(self):
        patterns = []
        for group in (1, 2, 3, 4):
            mix = self.build(group)
            sources = self.sources(mix)["songs"]
            patterns.append("".join(sources[k][0][0] for k in self.rows(mix)))
        self.assertEqual(len(set(patterns)), 4)
        self.assertFalse([p for p in patterns if re.search("AAAAAAAA|BBBBBBBB|ABABABABABABABAB|BABABABABABABABA", p)])

    def test_both_methods_are_the_planned_ones(self):
        """Work out both rankings again, separately and step by step."""
        catalog, songs = self.taste["catalog"], self.taste["songs"]
        got, n_liked = dm.rankings(catalog, songs, 2)
        tracks, sims = catalog["tracks"], catalog["sims"]["combined"]
        pool = [i for i in range(len(songs)) if songs.at[i, "group"] == 2 and not songs.at[i, "blocked"]]
        liked = [i for i in range(len(songs)) if songs.at[i, "group"] == 2 and songs.at[i, "liked"]]
        self.assertEqual(n_liked, len(liked))

        def first_two_per_artist(order):
            seen, kept = Counter(), []
            for i in order:
                seen[tracks.at[i, "artist"]] += 1
                if seen[tracks.at[i, "artist"]] <= 2:
                    kept.append(i)
            return kept[:200]

        fusion, best_place = Counter(), {}
        for q in liked:
            me = tracks.at[q, "artist"]
            together = {f"{a.lower()} :: {t.lower()}": m for a, t, m in dm.ev.lastfm.similar_tracks(me, tracks.at[q, "track_name"])}
            score = {i: 0.5 * together.get(tracks.at[i, "track_key"], 0) + 0.4 * sims.at[tracks.at[i, "artist"], me]
                     + 0.1 * tracks.at[i, "popularity"] for i in pool}
            for place, i in enumerate(first_two_per_artist(sorted(pool, key=lambda i: (-score[i], i))), start=1):
                fusion[i] += 1 / (60 + place)
            same_artist_first = sorted(pool, key=lambda i: (tracks.at[i, "artist"] != me, -sims.at[tracks.at[i, "artist"], me], i))
            for place, i in enumerate(first_two_per_artist(same_artist_first), start=1):
                best_place[i] = min(place, best_place.get(i, 999))
        # Songs in no list at all come last, by listeners (the songs are numbered by listeners)
        self.assertEqual(got["A"], sorted(pool, key=lambda i: (-round(fusion[i], 12), i)))
        self.assertEqual(got["B"], sorted(pool, key=lambda i: (best_place.get(i, 999), i)))

    def test_an_interrupted_mix_continues_exactly_where_it_stopped(self):
        whole = self.open("whole.db")
        expected = self.build(db=whole, look_up=self.sometimes_missing)
        mix = mix_db.start_mix(self.db, 1, 1, "2027-01-01", dm.RULES)
        for allowed in (0, 3, 9):
            left = iter(range(allowed))

            def limited(song):
                if next(left, None) is None:
                    raise SearchStopped("limit")
                return self.sometimes_missing(song)
            with self.assertRaises(SearchStopped):
                dm.build_mix(self.db, self.taste, mix, limited)
            self.assertEqual(mix_db.get_mix(self.db, 1)["status"], "unfinished")
            self.assertEqual([self.db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("mix_songs", "mix_sources", "lookup_misses")],
                             [0, 0, 0])
        finished = dm.build_mix(self.db, self.taste, mix, self.sometimes_missing)
        self.assertEqual(self.rows(finished), self.rows(expected, whole))
        self.assertEqual(self.sources(finished), self.sources(expected, whole))
        self.assertEqual(mix_db.missed_songs(self.db), mix_db.missed_songs(whole))
        self.assertTrue(mix_db.missed_songs(self.db))

    @staticmethod
    def sometimes_missing(song):
        if song.name % 5 == 0:
            raise Miss("not found on Spotify")
        return find_everything(song)

    def test_a_missed_song_never_comes_back(self):
        first = self.build(look_up=self.sometimes_missing)
        missed = mix_db.missed_songs(self.db)
        self.assertEqual(missed, set(self.sources(first)["missed"]))
        asked = []
        self.build(look_up=lambda song: (asked.append(song["track_key"]), find_everything(song))[1])
        self.assertFalse(missed & set(asked))

    def test_a_song_known_under_another_name_is_dropped_after_the_lookup(self):
        other = self.open("plain.db")
        plain = self.rows(self.build(db=other), other)
        mine, twin = plain[0], plain[1]
        my_song = self.world["kept"].iloc[0]

        def look_up(song):  # the first is a recording from my library, the second gets the same ISRC as the third
            if song["track_key"] == mine:
                return my_song["track_id"], "X1"
            if song["track_key"] in (twin, plain[2]):
                return f"another {song['track_key']}", "SAMERECORDING"
            return find_everything(song)
        mix = self.build(look_up=look_up)
        self.assertNotIn(mine, self.rows(mix))
        self.assertEqual(len({twin, plain[2]} & set(self.rows(mix))), 1)
        self.assertEqual(len(self.rows(mix)), 20)
        # A recording from an earlier mix is dropped too
        shown = mix_db.get_songs(self.db, mix["mix_id"])[0]
        asked = []

        def copy(song):
            asked.append(song["track_key"])
            return (shown["spotify_id"], None) if len(asked) == 1 else find_everything(song)
        second = self.build(look_up=copy)
        self.assertNotIn(asked[0], self.rows(second))

    def test_no_second_version_of_a_song_in_any_mix(self):
        """Give the songs of one group the titles of another: only one of each pair can ever be shown."""
        w = world()
        tracks = w["catalog"]["tracks"]
        for column in ("track_name",):
            tracks[column] = [f"{t.replace('Tema 2', 'Tema 1')} (En Vivo)" if t.startswith("Tema 2") else t for t in tracks[column]]
        tracks["track_key"] = dm.ev.track_keys(tracks) + " " + tracks["artist"]
        taste = describe(w)
        with fake_lastfm(tracks):
            keys = [k for group in (1, 2, 1, 2) for k in self.rows(self.build(group, taste=taste))]
        titles = taste["songs"].set_index("track_key").loc[keys, "title_key"]
        self.assertTrue(titles.is_unique)
        self.assertEqual(len(titles), 80)

    def test_songs_without_a_saved_lastfm_list_still_count(self):
        tracks = self.world["catalog"]["tracks"]
        liked = self.taste["songs"]["liked"]
        never_asked = set(zip(tracks.loc[liked, "artist"], tracks.loc[liked, "track_name"]))
        with fake_lastfm(tracks, missing=never_asked):
            self.assertEqual(len(self.rows(self.build())), 20)

    def test_a_group_with_nothing_left_saves_nothing(self):
        taste = {**self.taste, "songs": self.taste["songs"].assign(blocked=True)}
        with self.assertRaises(SystemExit):
            self.build(taste=taste)
        self.assertEqual(mix_db.get_mix(self.db, 1)["status"], "unfinished")


class SongFacts(unittest.TestCase):
    def test_new_artists_have_no_song_in_my_library_and_no_credit(self):
        w = world(n_groups=1, artists=4, known=1)
        w["kept"] = pd.concat([w["kept"], library([("Otra Cosa", "Alguien Más;VOZ 1 01", "x1", "X1")])], ignore_index=True)
        songs = describe(w)["songs"]
        self.assertEqual(set(songs.loc[songs["new_artist"], "label"]), {"Voz 1 02", "Voz 1 03"})


class Gate(unittest.TestCase):
    """No real mix before my group check, and the stages come in order."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "vibematch.db")
        for patch in (mock.patch.dict(os.environ, {"VIBEMATCH_DB": self.path}),
                      mock.patch.object(tg, "GROUPS_JSON", os.path.join(folder.name, "groups.json"))):
            patch.start()
            self.addCleanup(patch.stop)
        self.world = world()

    def save_state(self, status, groups=(1, 2, 3, 4)):
        artists = [{"artist": a, "group": g, "script_group": g, "liked": True} for a, g in self.world["groups"].items()]
        tg.save_json(tg.GROUPS_JSON, {"status": status, "groups": list(groups), "artists": artists,
                                      "names": {str(g): f"Nombre {g}" for g in groups}})

    def build(self, stage=1, look_up=find_everything, update=lambda: "Likes are up to date: 2 new."):
        fake = mock.Mock(side_effect=look_up, made=3)
        with printed() as out, mock.patch.object(dm, "load_songs", lambda groups: describe({**self.world, "groups": groups})), \
                mock.patch.object(dm, "LookUp", lambda: fake), mock.patch.object(dm.ev, "block_network"), \
                mock.patch.object(dm.update_likes, "update", update), fake_lastfm(self.world["catalog"]["tracks"]):
            dm.build(stage)
        return out()

    def test_refuses_until_my_group_check_is_passed(self):
        with self.assertRaises(tg.GroupCheckNeeded):
            self.build()  # no groups at all
        for status in ("provisional", "failed"):
            self.save_state(status)
            with self.assertRaises(tg.GroupCheckNeeded):
                self.build()
        self.assertFalse(os.path.exists(self.path))  # not even an empty database
        self.save_state("passed")
        self.build()
        with closing(mix_db.connect()) as db:
            self.assertEqual([m["status"] for m in mix_db.get_mixes(db)], ["ready"])

    def test_nothing_else_can_start_a_mix_in_the_real_database_either(self):
        self.save_state("provisional")
        with mock.patch.object(mix_db, "DB_PATH", self.path), closing(mix_db.connect()) as db:
            self.assertTrue(mix_db.is_real(db))
            with self.assertRaises(tg.GroupCheckNeeded):
                dm.start_mix(db, 1, 1)
            self.assertEqual(mix_db.get_mixes(db), [])
            self.save_state("passed")
            self.assertEqual(dm.start_mix(db, 1, 1)["mix_id"], 1)

    def test_only_with_four_groups(self):
        self.save_state("passed", groups=(1, 2, 3))
        with self.assertRaises(SystemExit) as stop:
            self.build()
        self.assertIn("planned for 4 groups", str(stop.exception))

    def test_stage_1_is_one_mix_per_group_and_stage_2_waits_for_its_ratings(self):
        self.save_state("passed")
        for _ in range(4):
            self.build()
        with closing(mix_db.connect()) as db:
            self.assertEqual([m["taste_group"] for m in mix_db.get_mixes(db, 1)], [1, 2, 3, 4])
            with self.assertRaises(SystemExit) as stop:
                self.build()
            self.assertIn("--stage 2", str(stop.exception))
            for mix in mix_db.get_mixes(db):
                with self.assertRaises(SystemExit):
                    self.build(stage=2)
                rate_mix(db, mix["mix_id"])
            self.build(stage=2)
            self.assertEqual([m["taste_group"] for m in mix_db.get_mixes(db, 2)], [1])

    def test_stage_2_is_three_more_per_group(self):
        with closing(mix_db.connect()) as db:
            for group in (1, 2, 3, 4):
                rate_mix(db, add_mix(db, stage=1, group=group)["mix_id"])
            for _ in range(12):
                _, stage, group = dm.next_mix(db, [1, 2, 3, 4], 2)
                add_mix(db, stage, group)
            self.assertEqual(Counter(m["taste_group"] for m in mix_db.get_mixes(db, 2)), {1: 3, 2: 3, 3: 3, 4: 3})
            with self.assertRaises(SystemExit):
                dm.next_mix(db, [1, 2, 3, 4], 2)

    def test_an_unfinished_mix_goes_first(self):
        self.save_state("passed")

        def out_of_searches(song):
            raise SearchStopped("the daily limit is used up")
        with self.assertRaises(SystemExit) as stop:
            self.build(look_up=out_of_searches)
        self.assertIn("the daily limit is used up", str(stop.exception))
        self.build()
        with closing(mix_db.connect()) as db:
            self.assertEqual([(m["mix_id"], m["taste_group"], m["status"]) for m in mix_db.get_mixes(db)], [(1, 1, "ready")])

    def test_no_mix_when_my_likes_cannot_be_updated(self):
        self.save_state("passed")

        def fail():
            raise dm.update_likes.NotUpdated("My likes couldn't be updated: no internet")
        with self.assertRaises(dm.update_likes.NotUpdated):
            self.build(update=fail)
        with closing(mix_db.connect()) as db:
            self.assertEqual(mix_db.get_mixes(db), [])

    def test_what_it_prints_gives_nothing_away(self):
        self.save_state("passed")
        likes, text = self.build().split("\n", 1)
        self.assertIn("2 new", likes)  # about my library, not about the mix
        self.assertIn("Mix 1 (stage 1, group 1: Nombre 1) is ready: 20 songs, 3 Spotify searches.", text)
        with closing(mix_db.connect()) as db:
            songs = mix_db.get_songs(db)
        self.assertFalse([s["title"] for s in songs if s["title"] in text or s["artist"] in text])
        self.assertIsNone(re.search(r"\b(A|B|both|new|only|similar|capped|fusion|method|source|slot|rank\w*)\b", text))


if __name__ == "__main__":
    unittest.main()
