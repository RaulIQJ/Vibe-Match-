"""Looking up Spotify IDs with a fake Spotify: the limits, the stop at the first 429, and continuing later."""
import json
import logging
import os
import re
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

import pandas as pd
import requests
import spotipy

from tests.made_up import describe, fake_lastfm, world
import daily_mix as dm
import evaluate as ev
import fetch_library as lib
import match_spotify as ms
import mix_db
import rate_limit
import spotify_ids as si


def song(title="Cielo Roto", artist="Ana Ficticia", match=None, spotify_id=None, isrc=None):
    return pd.Series({"title": title, "artist": artist, "spotify_match": match, "spotify_id": spotify_id, "isrc": isrc})


def result(title, artist):
    return {"id": f"id of {title}", "name": title, "artists": [{"name": artist}], "external_ids": {"isrc": f"ISRC of {title}"}, "album": {}}


class FakeClient:
    """Finds every song, except titles in `missing`. `fail` maps a request number to an error."""

    def __init__(self, missing=(), fail=None, rename=None):
        self.asked, self.missing, self.fail, self.rename = [], missing, fail or {}, rename or {}

    def search(self, q, type, limit):
        self.asked.append(q)
        error = self.fail.get(len(self.asked), self.fail.get("always"))
        if error:
            raise error
        strict = re.fullmatch(r'track:"(.*)" artist:"(.*)"', q)
        if not strict or strict[1] in self.missing:
            return {"tracks": {"items": []}}
        return {"tracks": {"items": [result(self.rename.get(strict[1], strict[1]), strict[2])]}}


def http_error(status, headers=None):
    return spotipy.SpotifyException(status, -1, "made-up error", headers=headers)


class Offline(unittest.TestCase):
    """The cache and the remembered 429 go to a temporary folder, and there is no real client."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        for target, values in ((ms, {"CACHE_DIR": os.path.join(self.folder, "cache"), "MIN_SECONDS_BETWEEN_CALLS": 0, "_searches_made": 0,
                                     "_blocked": False}),
                               (si, {"get_client": mock.Mock(side_effect=AssertionError("no real client in tests"))}),
                               (ms.time, {"sleep": lambda seconds: None}),
                               (rate_limit, {"PAUSE_FILE": os.path.join(self.folder, "pause.json")})):
            patch = mock.patch.multiple(target, **values)
            patch.start()
            self.addCleanup(patch.stop)


class Lookups(Offline):
    def test_songs_the_catalog_knows_need_no_search(self):
        look_up = si.LookUp()  # without a client: asking for one fails
        self.assertEqual(look_up(song(match="exact", spotify_id="x", isrc="X")), ("x", "X"))
        self.assertEqual(look_up(song(match="history", spotify_id="y")), ("y", None))
        for match in ("none", "fuzzy"):
            with self.assertRaises(si.Miss):
                look_up(song(match=match, spotify_id="z"))
        self.assertEqual(look_up.made, 0)

    def test_a_search_is_saved_and_never_repeated(self):
        client = FakeClient()
        self.assertEqual(si.LookUp(client)(song()), ("id of Cielo Roto", "ISRC of Cielo Roto"))
        again = si.LookUp()
        self.assertEqual(again(song()), ("id of Cielo Roto", "ISRC of Cielo Roto"))
        self.assertEqual((len(client.asked), again.made), (1, 0))

    def test_no_match_and_inexact_matches_are_misses(self):
        client = FakeClient(missing=["Nada"], rename={"Cielo Roto": "Cielos Rotos"})
        with self.assertRaisesRegex(si.Miss, "not found"):
            si.LookUp(client)(song("Nada"))
        self.assertEqual(len(client.asked), 2)  # a second try with looser words
        with self.assertRaisesRegex(si.Miss, "inexact"):
            si.LookUp(client)(song())

    def test_never_more_than_50_requests_for_one_mix(self):
        for client in (FakeClient(), FakeClient(fail={"always": http_error(500)})):  # repeats after a server error count too
            look_up = si.LookUp(client)
            stopped = 0
            for n in range(80):
                try:
                    look_up(song(f"Tema {len(client.asked)} {n}"))
                except si.SearchStopped:
                    stopped += 1
            self.assertEqual((len(client.asked), look_up.made), (50, 50))
            self.assertGreaterEqual(stopped, 30)

    def test_the_first_429_ends_it_and_is_remembered(self):
        client = FakeClient(fail={3: http_error(429)})
        look_up = si.LookUp(client)
        for n in range(2):
            look_up(song(f"Tema {n}"))
        for _ in range(3):
            with self.assertRaisesRegex(si.SearchStopped, "429"):
                look_up(song("Tema 3"))
        self.assertEqual(len(client.asked), 3)  # never retried
        later = si.LookUp(FakeClient())  # running the script again
        self.assertEqual(later(song("Tema 0"))[0], "id of Tema 0")  # finished searches still work
        with self.assertRaisesRegex(si.SearchStopped, "nothing is sent before"):
            later(song("Tema 3"))
        self.assertEqual(later.made, 0)
        until = datetime.fromisoformat(lib.load_json(rate_limit.PAUSE_FILE)["until"])
        self.assertAlmostEqual((until - datetime.now()).total_seconds(), 86400, delta=60)
        lib.save_json(rate_limit.PAUSE_FILE, {"until": (datetime.now() - timedelta(minutes=1)).isoformat()})  # a day later
        self.assertEqual(later(song("Tema 3"))[0], "id of Tema 3")

    def test_waits_longer_when_spotify_says_so(self):
        for sent, seconds in (("200000", 200_000), ("5", 86_400), (None, 86_400), ("soon", 86_400)):
            until = rate_limit.remember(sent)
            self.assertAlmostEqual((until - datetime.now()).total_seconds(), seconds, delta=60)

    def test_300_a_day_together_with_match_spotify(self):
        os.makedirs(ms.CACHE_DIR)
        for n in range(310):
            path = os.path.join(ms.CACHE_DIR, f"{n}.json")
            open(path, "w").close()
            if n >= 298:  # 298 from today, 12 from two days ago
                os.utime(path, (time.time() - 2 * 86400,) * 2)
        self.assertEqual(si.searches_today(), 298)
        client = FakeClient()
        look_up = si.LookUp(client)
        look_up(song("Uno"))
        look_up(song("Dos"))
        with self.assertRaisesRegex(si.SearchStopped, "300"):
            look_up(song("Tres"))
        self.assertEqual(len(client.asked), 2)

    def test_other_errors_stop_it_cleanly(self):
        for error in (http_error(403), http_error(500), requests.ConnectionError("no internet"), spotipy.SpotifyOauthError("bad key")):
            with self.assertRaises(si.SearchStopped):
                si.LookUp(FakeClient(fail={"always": error}))(song(f"Tema {error}"))
        self.assertFalse(os.path.exists(rate_limit.PAUSE_FILE))

    def test_one_request_per_second(self):
        for patch in (mock.patch.object(ms, "MIN_SECONDS_BETWEEN_CALLS", 1.0), mock.patch.object(ms, "_last_call", 0.0)):
            patch.start()
            self.addCleanup(patch.stop)
        waits = []
        with mock.patch.object(ms.time, "sleep", waits.append):
            look_up = si.LookUp(FakeClient())
            for n in range(4):
                look_up(song(f"Tema {n}"))
        self.assertEqual(len(waits), 3)
        self.assertGreater(min(waits), 0.8)


class RealClient(Offline):
    """The real spotipy client against a made-up server on this computer: what it does with errors is easy to get wrong."""

    get_client = staticmethod(si.get_client)  # kept here, because Offline replaces it

    def setUp(self):
        super().setUp()
        test = self
        self.answers, self.asked = [], 0

        class Server(BaseHTTPRequestHandler):
            def reply(self, status, body, headers=None):
                data = json.dumps(body).encode()
                self.send_response(status)
                for name, value in {"Content-Type": "application/json", "Content-Length": len(data), **(headers or {})}.items():
                    self.send_header(name, str(value))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):  # the login
                self.rfile.read(int(self.headers["Content-Length"]))
                self.reply(200, {"access_token": "made-up", "token_type": "Bearer", "expires_in": 3600})

            def do_GET(self):
                test.asked += 1
                self.reply(*test.answers.pop(0))

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.address = f"http://127.0.0.1:{server.server_port}/"
        logging.disable(logging.ERROR)  # spotipy logs every error it raises
        self.addCleanup(logging.disable, logging.NOTSET)

    def ask(self, *answers):
        """Look up one song while the server gives these answers. Returns (the result or why it stopped, requests, paused?)."""
        self.answers, self.asked = list(answers), 0
        client = self.get_client()
        client.prefix, client.auth_manager.OAUTH_TOKEN_URL = self.address, self.address + "token"
        client.auth_manager.cache_handler = spotipy.MemoryCacheHandler()
        try:
            result = si.LookUp(client)(song(f"Tema {len(answers)} {answers[0][0]}"))
        except si.SearchStopped as stop:
            result = str(stop)
        return result, self.asked, os.path.exists(rate_limit.PAUSE_FILE)

    def found(self, title):
        return 200, {"tracks": {"items": [result(title, "Ana Ficticia")]}}

    def test_works_after_the_network_block_for_last_fm(self):
        with mock.patch.object(requests, "get"):  # put back afterwards
            ev.block_network()
            self.assertEqual(self.ask(self.found("Tema 1 200")), (("id of Tema 1 200", "ISRC of Tema 1 200"), 1, False))

    def test_a_server_error_is_tried_again_and_isnt_a_429(self):
        self.assertEqual(self.ask((502, {}), self.found("Tema 2 502")), (("id of Tema 2 502", "ISRC of Tema 2 502"), 2, False))
        result, asked, paused = self.ask(*[(503, {})] * 4)
        self.assertIn("can't be reached", result)
        self.assertEqual((asked, paused), (4, False))

    def test_a_429_is_sent_once_and_keeps_how_long_to_wait(self):
        result, asked, paused = self.ask((429, {"error": {"status": 429, "message": "slow down"}}, {"Retry-After": 200_000}))
        self.assertIn("429", result)
        self.assertEqual((asked, paused), (1, True))
        until = datetime.fromisoformat(lib.load_json(rate_limit.PAUSE_FILE)["until"])
        self.assertAlmostEqual((until - datetime.now()).total_seconds(), 200_000, delta=60)


class WholeMix(Offline):
    """A mix whose songs all need a search, stopped again and again by a small limit."""

    def test_continues_until_it_is_done_without_repeating_a_search(self):
        w = world()
        w["catalog"]["tracks"][["spotify_match", "spotify_id", "isrc"]] = None
        taste = describe(w)
        titles = w["catalog"]["tracks"]["track_name"]
        missing = set(titles[::6])
        dbs = [mix_db.connect(os.path.join(self.folder, name)) for name in ("whole.db", "pieces.db")]
        for db in dbs:
            self.addCleanup(db.close)
        whole, pieces = FakeClient(missing), FakeClient(missing)
        with fake_lastfm(w["catalog"]["tracks"]):
            dm.build_mix(dbs[0], taste, mix_db.start_mix(dbs[0], 1, 1, "2027-01-01", "test"), si.LookUp(whole))
            self.assertLessEqual(len(whole.asked), 50)
            mix, runs = mix_db.start_mix(dbs[1], 1, 1, "2027-01-01", "test"), 0
            with mock.patch.object(ms, "CACHE_DIR", os.path.join(self.folder, "other cache")), mock.patch.object(si, "MAX_PER_MIX", 7):
                while mix_db.get_mix(dbs[1], 1)["status"] == "unfinished":
                    runs += 1
                    before = len(pieces.asked)
                    try:
                        dm.build_mix(dbs[1], taste, mix, si.LookUp(pieces))
                    except si.SearchStopped:
                        self.assertEqual(len(pieces.asked) - before, 7)
                        self.assertEqual(mix_db.get_songs(dbs[1]), [])
        self.assertGreater(runs, 2)
        self.assertEqual(pieces.asked, whole.asked)  # the same searches in the same order, none of them twice
        self.assertEqual(len(set(pieces.asked)), len(pieces.asked))
        mine, theirs = ([tuple(s) for s in mix_db.get_songs(db, 1)] for db in dbs)
        self.assertEqual(mine, theirs)
        self.assertEqual(len(mine), 20)
        self.assertTrue(mix_db.missed_songs(dbs[1]))


if __name__ == "__main__":
    unittest.main()
