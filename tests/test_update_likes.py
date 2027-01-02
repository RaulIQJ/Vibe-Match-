"""The likes update, against a fake Spotify: what it asks for, what it saves, and that it stops at the first 429."""
import os
import tempfile
import unittest
from datetime import datetime, timedelta
from unittest import mock

import pandas as pd
import requests

from tests import printed
import blocklist as bl
import fetch_library as lib
import rate_limit
import update_likes as ul


def entry(n, day=None, title=None):
    """One song as Spotify lists it. Higher numbers were liked later, unless a day is given."""
    liked = day or (datetime(2026, 1, 1) + timedelta(hours=n)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"added_at": liked, "track": {"id": f"id{n}", "name": title or f"Tema {n}", "type": "track", "artists": [{"name": f"Voz {n % 7}"}],
                                         "external_ids": {"isrc": f"ISRC{n}"}}}


class FakeSpotify:
    """Answers like Spotify's library pages, from lists in memory. It can fail at a chosen request."""

    def __init__(self, n_liked):
        self.liked = [entry(n) for n in range(n_liked, 0, -1)]  # newest first
        self.playlists = {"Mía": [entry(n) for n in range(5001, 5061)]}
        self.asked, self.fail_at, self.headers = [], {}, {}

    def get(self, url, params=None, headers=None, timeout=None):
        path, offset = url.removeprefix(lib.API), (params or {}).get("offset", 0)
        self.asked.append(f"{path} {offset}")
        response = mock.Mock(status_code=self.fail_at.get(len(self.asked), 200), headers=self.headers, text="problem")
        response.ok = response.status_code == 200
        listed = {"/me/tracks": self.liked, "/me/playlists": [{"id": name, "name": name, "owner": {"id": "me"}} for name in self.playlists],
                  **{f"/playlists/{name}/items": songs for name, songs in self.playlists.items()}}
        if path == "/me":
            response.json.return_value = {"id": "me"}
        else:
            end = offset + params["limit"]
            response.json.return_value = {"items": listed[path][offset:end], "next": "more" if end < len(listed[path]) else None}
        return response


class Likes(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.spotify = FakeSpotify(120)
        for target, values in ((lib, {"PAGES_DIR": self.file("pages"), "OUT_DIR": self.folder, "TRACKS_OUT": self.file("tracks.csv"),
                                      "PLAYLISTS_OUT": self.file("playlists.csv"), "SECONDS_BETWEEN_CALLS": 0}),
                               (bl, {"REMOVED_CSV": self.file("removed.csv")}), (rate_limit, {"PAUSE_FILE": self.file("pause.json")}),
                               (requests, {"get": lambda *args, **kwargs: self.spotify.get(*args, **kwargs)})):
            patch = mock.patch.multiple(target, **values)
            patch.start()
            self.addCleanup(patch.stop)
        self.auth = mock.Mock()
        self.update()  # the first time fetches everything
        self.spotify.asked.clear()

    def file(self, name):
        return os.path.join(self.folder, name)

    def update(self, **kwargs):
        with printed():
            return ul.update(self.auth, **kwargs)

    def saved(self):
        """Saved song IDs, as the rest of the project reads them."""
        songs = pd.read_csv(lib.TRACKS_OUT, keep_default_na=False)
        return songs.loc[songs["playlist_id"] == "", "track_id"].tolist()

    def a_week_later(self):
        me = f"{lib.PAGES_DIR}/me.json"
        long_ago = os.path.getmtime(me) - 8 * 86400
        os.utime(me, (long_ago, long_ago))

    def test_the_first_time_everything_is_fetched(self):
        self.assertEqual(self.saved(), [f"id{n}" for n in range(120, 0, -1)])

    def test_nothing_new_takes_one_request(self):
        before = self.saved()
        self.assertIn("0 new", self.update())
        self.assertEqual((self.spotify.asked, self.saved()), (["/me/tracks 0"], before))

    def test_new_likes_go_on_top(self):
        self.spotify.liked[:0] = [entry(n) for n in (123, 122, 121)]
        self.assertIn("3 new", self.update())
        self.assertEqual(len(self.spotify.asked), 1)
        self.assertEqual(self.saved(), [f"id{n}" for n in range(123, 0, -1)])
        self.update()
        self.assertEqual(len(self.saved()), 123)  # and only once

    def test_reads_on_until_a_saved_song(self):
        self.spotify.liked[:0] = [entry(n) for n in range(240, 120, -1)]
        self.assertIn("120 new", self.update())
        self.assertEqual(self.spotify.asked, ["/me/tracks 0", "/me/tracks 50", "/me/tracks 100"])
        self.assertEqual(len(set(self.saved())), 240)

    def test_an_old_song_liked_again_does_not_hide_new_ones(self):
        again = entry(60, day="2026-12-31T10:00:00Z")
        self.spotify.liked = [again, entry(121), *[e for e in self.spotify.liked if e["track"]["id"] != "id60"]]
        self.update()
        self.assertEqual(self.saved()[:3], ["id60", "id121", "id120"])

    def test_a_429_stops_at_once_and_saves_nothing(self):
        before = self.saved()
        self.spotify.liked[:0] = [entry(n) for n in range(200, 120, -1)]
        self.spotify.fail_at = {2: 429}
        with self.assertRaises(ul.NotUpdated) as stop:
            self.update()
        self.assertIn("429", str(stop.exception))
        self.assertEqual(len(self.spotify.asked), 2)  # no retry
        self.assertEqual(self.saved(), before)
        self.assertEqual(sum(len(p["items"]) for p in lib.saved_pages("liked")), 120)

        with self.assertRaises(ul.NotUpdated):  # running it again right away asks nothing
            self.update()
        self.assertEqual(len(self.spotify.asked), 2)
        os.remove(rate_limit.PAUSE_FILE)  # a day later
        self.assertIn("80 new", self.update())
        self.assertEqual(len(set(self.saved())), 200)

    def test_other_problems_stop_it_too_but_without_a_pause(self):
        self.spotify.fail_at = {1: 500}
        with self.assertRaises(ul.NotUpdated):
            self.update()
        self.auth.get_access_token.side_effect = requests.ConnectionError("no internet")
        with self.assertRaises(ul.NotUpdated):
            self.update()
        self.assertFalse(os.path.exists(rate_limit.PAUSE_FILE))

    def test_every_week_it_fetches_everything_again(self):
        self.a_week_later()
        del self.spotify.liked[10]  # I removed a like (id110)
        self.spotify.playlists["Nueva"] = [entry(9001)]
        self.assertIn("whole library", self.update())
        self.assertNotIn("id110", self.saved())
        self.assertIn("id9001", pd.read_csv(lib.TRACKS_OUT)["track_id"].tolist())
        self.assertEqual(bl.load_removed()["track_id"].tolist(), ["id110"])
        self.spotify.asked.clear()
        self.update()
        self.assertEqual(self.spotify.asked, ["/me/tracks 0"])  # not due again for a week

    def test_removed_songs_stay_blocked_until_they_are_back(self):
        self.a_week_later()
        gone = self.spotify.liked.pop(10)
        self.update()
        catalog = pd.DataFrame({"track_key": ["a", "b"], "track_name": [gone["track"]["name"] + " (En Vivo)", "Otra"],
                                "artist": [gone["track"]["artists"][0]["name"], "Nadie"], "spotify_id": [None, gone["track"]["id"]], "isrc": None})
        nothing = pd.DataFrame(columns=["track_id", "track_name", "artist", "artists", "isrc", "track_key", "song_key"])
        blocked = bl.find_blocked(catalog, nothing, nothing, nothing, nothing)
        self.assertEqual(blocked["rule"].tolist(), ["removed", "removed"])
        self.spotify.liked.insert(0, entry(110, day="2026-12-31T10:00:00Z"))
        self.update()
        self.assertTrue(bl.load_removed().empty)

    def test_an_interrupted_refresh_changes_nothing_and_continues(self):
        self.a_week_later()
        before = self.saved()
        self.spotify.liked[:0] = [entry(121)]
        self.spotify.fail_at, self.spotify.headers = {4: 429}, {"Retry-After": "200000"}
        with self.assertRaises(ul.NotUpdated):
            self.update()
        self.assertEqual(self.saved(), before)
        self.assertEqual(ul.count_likes(), 120)
        until = datetime.fromisoformat(lib.load_json(rate_limit.PAUSE_FILE)["until"])
        self.assertGreater(until, datetime.now() + timedelta(seconds=199_000))  # Spotify's own time, when it's longer than a day

        first = self.spotify.asked[:3]
        self.spotify.asked.clear()
        os.remove(rate_limit.PAUSE_FILE)
        self.spotify.fail_at = {}
        self.update()
        self.assertFalse(set(first) - {"/me/tracks 0"} & set(self.spotify.asked))  # pages that arrived aren't asked for again
        self.assertEqual(len(self.saved()), 121)

    def test_a_list_that_suddenly_shrinks_is_not_trusted(self):
        self.a_week_later()
        del self.spotify.liked[20:]
        with self.assertRaises(ul.NotUpdated):
            self.update()
        self.assertEqual(len(self.saved()), 120)
        self.update(accept_fewer=True)
        self.assertEqual(len(self.saved()), 20)
        self.assertEqual(len(bl.load_removed()), 100)

    def test_recovers_when_stopped_between_swapping_the_folders(self):
        os.replace(lib.PAGES_DIR, lib.PAGES_DIR + ul.OLD_SUFFIX)
        self.assertIn("0 new", self.update())
        self.assertEqual(len(self.saved()), 120)


if __name__ == "__main__":
    unittest.main()
