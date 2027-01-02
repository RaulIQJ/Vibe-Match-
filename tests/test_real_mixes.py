"""One mix for each of the 4 groups, from my real catalog and library. About a minute.

Nothing real comes out of it: a temporary database, made-up Spotify IDs, and only counts when something fails.
Skipped where my data isn't there.
"""
import os
import tempfile
import unittest
from collections import Counter

import tests  # noqa: F401  (sets up the path and blocks the internet)
import daily_mix as dm
import mix_db
import taste_groups as tg
from fetch_library import TRACKS_OUT
from spotify_ids import Miss, from_catalog

os.chdir(tests.ROOT)


@unittest.skipUnless(os.path.exists(tg.GROUPS_JSON) and os.path.exists(TRACKS_OUT), "needs my own data")
class RealMixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = {r["artist"]: r["group"] for r in tg.load_state()["artists"]}
        cls.taste = dm.load_songs(cls.groups)

    def test_one_mix_for_each_group(self):
        songs = self.taste["songs"].set_index("track_key")
        searches = Counter()

        def look_up(song):
            codes = from_catalog(song)
            if codes is None:
                searches[song["group"]] += 1
                if searches[song["group"]] % 7 == 0:
                    raise Miss("made-up miss")
            return codes or (f"made-up {song.name}", None)

        with tempfile.TemporaryDirectory() as folder:
            db = mix_db.connect(os.path.join(folder, "trial.db"))
            self.addCleanup(db.close)
            try:
                numbers = sorted(set(self.groups.values()))
                self.assertEqual(len(numbers), 4)
                titles = []
                for group in numbers:
                    with self.subTest(group=group):
                        mix = dm.build_mix(db, self.taste, mix_db.start_mix(db, 1, group, "2027-01-01", "trial"), look_up)
                        rows = songs.loc[[s["track_key"] for s in mix_db.get_songs(db, mix["mix_id"])]]
                        sources = mix_db.unseal(db.execute("SELECT sealed FROM mix_sources WHERE mix_id = ?", (mix["mix_id"],)).fetchone()[0])
                        slots = Counter(slot for slot, _, _ in sources["songs"].values())
                        self.assertEqual(len(rows), 20)
                        self.assertTrue((rows["group"] == group).all(), "a song from another group")
                        self.assertEqual(rows["blocked"].sum() + rows["liked"].sum(), 0, "songs I already know")
                        self.assertLessEqual(rows["label"].value_counts().max(), 2)
                        self.assertGreaterEqual(rows["new_artist"].sum(), 2)
                        self.assertEqual(slots["A"], slots["B"])
                        self.assertGreaterEqual(slots["A"], 5)
                        self.assertEqual(slots["new"], 2)
                        self.assertEqual(mix["liked_songs"], (self.taste["songs"]["liked"] & (self.taste["songs"]["group"] == group)).sum())
                        self.assertLessEqual(searches[group], 50)
                        titles += rows["title_key"].tolist()
                self.assertEqual(len(titles), len(set(titles)), "two versions of one song")
                self.assertFalse(mix_db.is_real(db))
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
