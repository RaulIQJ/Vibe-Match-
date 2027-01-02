"""The Daily Mix database: what it holds, what it refuses, and that sources stay unreadable until the test is over."""
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing

from tests.made_up import add_mix, rate_mix
import mix_db


class Database(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "test.db")
        self.db = mix_db.connect(self.path)
        self.addCleanup(self.db.close)  # runs before the folder is deleted


class Tables(Database):
    def test_columns_are_the_ones_in_the_plan(self):
        columns = {t: [c["name"] for c in self.db.execute(f"PRAGMA table_info({t})")] for (t,) in
                   self.db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        self.assertEqual(columns, {
            "mixes": ["mix_id", "stage", "taste_group", "date", "seed", "rules", "liked_songs", "status", "mix_rating"],
            "mix_songs": ["mix_id", "position", "track_key", "title", "artist", "spotify_id", "isrc"],
            "mix_sources": ["mix_id", "sealed"],
            "ratings": ["mix_id", "track_key", "knew_it", "rating", "skipped", "comment", "rated_at"],
            "lookup_misses": ["track_key", "mix_id", "date", "reason"]})

    def test_sources_are_unreadable_in_the_file(self):
        mix = add_mix(self.db, slots=["A", "B", "both", "new"])
        block = self.db.execute("SELECT sealed FROM mix_sources").fetchone()[0]
        with self.assertRaises(ValueError):
            json.loads(block)
        keys = [s["track_key"] for s in mix_db.get_songs(self.db, mix["mix_id"])]
        self.assertFalse([k for k in keys if k in block])
        self.assertEqual([slot for slot, _, _ in mix_db.unseal(block)["songs"].values()], ["A", "B", "both", "new"])
        with open(self.path, "rb") as f:
            self.assertNotIn(b"on_both_lists", f.read())

    def test_a_finished_mix_is_saved_completely_or_not_at_all(self):
        add_mix(self.db)
        mix = mix_db.start_mix(self.db, 1, 2, "2027-01-02", "test")
        shown = dict(mix_db.get_songs(self.db, 1)[0])
        fresh = {"track_key": "nueva", "title": "Nueva", "artist": "Voz", "spotify_id": "nuevo", "isrc": None}
        for repeated in ({**shown, "spotify_id": "another"}, {**shown, "track_key": "another"}):  # the same song, or the same recording
            with self.assertRaises(sqlite3.IntegrityError):
                mix_db.finish_mix(self.db, mix["mix_id"], 10, [fresh, repeated], {}, {"x": "not found"}, "2027-01-02")
        self.assertEqual(mix_db.get_mix(self.db, mix["mix_id"])["status"], "unfinished")
        self.assertEqual(mix_db.get_songs(self.db, mix["mix_id"]), [])
        self.assertEqual(mix_db.missed_songs(self.db), set())

    def test_this_is_not_the_real_database(self):
        self.assertFalse(mix_db.is_real(self.db))
        with closing(mix_db.connect()) as default:
            self.assertFalse(mix_db.is_real(default))
        self.assertNotEqual(os.path.abspath(mix_db.db_path()), os.path.abspath(mix_db.DB_PATH))


class Answers(Database):
    def setUp(self):
        super().setUp()
        self.mix = add_mix(self.db)["mix_id"]
        self.keys = [s["track_key"] for s in mix_db.get_songs(self.db, self.mix)]

    def song(self, n=0):
        return mix_db.get_songs(self.db, self.mix)[n]

    def rated(self):
        return mix_db.is_rated(self.db, mix_db.get_mix(self.db, self.mix))

    def test_each_answer_is_saved_at_once_and_keeps_the_others(self):
        mix_db.save_answer(self.db, self.mix, self.keys[0], knew_it=0)
        self.assertFalse(mix_db.is_answered(self.song()))  # both answers are needed
        mix_db.save_answer(self.db, self.mix, self.keys[0], rating=9)
        mix_db.save_answer(self.db, self.mix, self.keys[0], comment="otra vez")
        with closing(mix_db.connect(self.path)) as other:  # as if the page was closed and opened again
            song = mix_db.get_songs(other, self.mix)[0]
        self.assertEqual((song["knew_it"], song["rating"], song["comment"], song["skipped"]), (0, 9, "otra vez", 0))
        self.assertTrue(mix_db.is_answered(song))

    def test_answers_can_be_changed(self):
        mix_db.save_answer(self.db, self.mix, self.keys[0], knew_it=1, rating=3)
        mix_db.save_answer(self.db, self.mix, self.keys[0], rating=4)
        mix_db.save_answer(self.db, self.mix, self.keys[0], skipped=1)
        self.assertEqual(tuple(self.song()[c] for c in ("knew_it", "rating", "skipped")), (1, 4, 1))

    def test_impossible_answers_are_refused(self):
        for answer in ({"rating": 0}, {"rating": 11}, {"knew_it": 2}, {"skipped": 5}):
            with self.assertRaises(sqlite3.IntegrityError):
                mix_db.save_answer(self.db, self.mix, self.keys[0], **answer)
        with self.assertRaises(sqlite3.IntegrityError):
            mix_db.save_answer(self.db, self.mix, "not in this mix", rating=5)
        with self.assertRaises(sqlite3.IntegrityError):
            mix_db.save_mix_rating(self.db, self.mix, 11)
        for answer in ({}, {"slot": "A"}):
            with self.assertRaises(ValueError):
                mix_db.save_answer(self.db, self.mix, self.keys[0], **answer)

    def test_a_mix_is_rated_when_every_song_and_the_whole_mix_are(self):
        for key in self.keys[:-1]:
            mix_db.save_answer(self.db, self.mix, key, knew_it=0, rating=5)
        mix_db.save_mix_rating(self.db, self.mix, 6)
        self.assertFalse(self.rated())
        mix_db.save_answer(self.db, self.mix, self.keys[-1], skipped=1)
        self.assertTrue(self.rated())
        mix_db.save_mix_rating(self.db, self.mix, None)
        self.assertFalse(self.rated())

    def test_answers_are_locked_once_the_final_result_exists(self):
        with open(mix_db.result_path(self.db), "w") as f:
            f.write("counted")
        with self.assertRaises(mix_db.Locked):
            mix_db.save_answer(self.db, self.mix, self.keys[0], rating=5)
        with self.assertRaises(mix_db.Locked):
            mix_db.save_mix_rating(self.db, self.mix, 5)


class StillBlind(Database):
    def test_sources_open_only_when_all_16_mixes_are_rated(self):
        for n in range(16):
            with self.assertRaises(mix_db.StillBlind):
                mix_db.open_sources(self.db)
            mix = add_mix(self.db, stage=1 if n < 4 else 2, group=n % 4 + 1)
            with self.assertRaises(mix_db.StillBlind):  # built, but not rated
                mix_db.open_sources(self.db)
            rate_mix(self.db, mix["mix_id"])
        self.assertEqual(len(mix_db.open_sources(self.db)), 16)

        mix_db.save_mix_rating(self.db, 16, None)  # one missing answer closes it again
        with self.assertRaises(mix_db.StillBlind):
            mix_db.open_sources(self.db)

    def test_mixes_of_the_extra_round_do_not_count_toward_the_16(self):
        for n in range(16):
            rate_mix(self.db, add_mix(self.db, stage=3 if n > 11 else 2)["mix_id"])
        with self.assertRaises(mix_db.StillBlind):
            mix_db.open_sources(self.db)


if __name__ == "__main__":
    unittest.main()
