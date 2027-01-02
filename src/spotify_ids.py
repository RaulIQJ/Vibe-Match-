"""Spotify IDs for the songs a mix picked. Only those are searched, never the whole catalog. Plan: notes/DAILY_MIX_PLAN.md, section 4

Limits: 50 searches per mix each time it's built or continued, 1 per second, 300 a day together with match_spotify.py, and a stop at
the first 429. Searches are saved in match_spotify.py's cache, so an unfinished mix continues without repeating any.
This never writes to the catalog.
"""
import os
from datetime import datetime

import pandas as pd
import requests
import spotipy

import match_spotify as ms
import rate_limit

MAX_PER_MIX = 50
MAX_PER_DAY = ms.DEFAULT_MAX_SEARCHES  # 300


class Miss(Exception):
    """This song can't be used in a mix. The message says why."""


class SearchStopped(Exception):
    """No more searches for now. The mix stays unfinished and can be continued later."""


def get_client():
    """The same login as match_spotify.py (no browser needed), but this one tells a 429 from a server error.

    spotipy reports every status on its retry list as a 429, and drops Retry-After. That list can't be empty, so it gets a number
    that no server sends. Without this, one hiccup at Spotify would pause everything for a day.
    """
    return spotipy.Spotify(auth_manager=spotipy.SpotifyClientCredentials(), retries=0, status_retries=0, status_forcelist=[0],
                           requests_timeout=15)


def from_catalog(song):
    """(Spotify ID, ISRC) if the catalog already has them, None if the song was never searched."""
    if pd.isna(song["spotify_match"]):
        return None
    if song["spotify_match"] in ("exact", "history"):
        return song["spotify_id"], song["isrc"] if isinstance(song["isrc"], str) else None  # an empty cell reads as NaN
    raise Miss("only an inexact match on Spotify" if song["spotify_match"] == "fuzzy" else "not found on Spotify")


def searches_today():
    """Each search leaves one file in the cache, so this includes the ones match_spotify.py made today."""
    if not os.path.isdir(ms.CACHE_DIR):
        return 0
    midnight = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    with os.scandir(ms.CACHE_DIR) as files:
        return sum(f.stat().st_mtime >= midnight for f in files)


class LookUp:
    """look_up(song) -> (Spotify ID, ISRC). Make a new one for each mix: it counts that mix's searches."""

    def __init__(self, client=None):
        self.client = client  # None: log in when the first search is really needed
        self.made = 0
        self.earlier_today = None

    def __call__(self, song):
        codes = from_catalog(song)
        if codes:
            return codes
        try:
            item, kind = ms.match_track(self, song["artist"], song["title"])
        except ms.StopSearching as stop:
            raise SearchStopped(str(stop))
        except spotipy.SpotifyException as error:
            raise SearchStopped(f"Spotify answered with an error (HTTP {error.http_status})")
        except (requests.RequestException, spotipy.SpotifyOauthError, RuntimeError) as error:
            raise SearchStopped(f"Spotify can't be reached ({type(error).__name__})")
        if kind != "exact":
            raise Miss("only an inexact match on Spotify" if kind == "fuzzy" else "not found on Spotify")
        return item["id"], item["isrc"]

    def search(self, **query):
        """What match_spotify.py calls for every request it really sends, repeats after a server error included."""
        try:
            rate_limit.check()
        except rate_limit.Paused as pause:
            raise SearchStopped(str(pause))
        if self.earlier_today is None:
            self.earlier_today = searches_today()
        if self.made >= MAX_PER_MIX:
            raise SearchStopped(f"it used its {MAX_PER_MIX} searches")
        if self.earlier_today + self.made >= MAX_PER_DAY:
            raise SearchStopped(f"today's {MAX_PER_DAY} searches are used up (match_spotify.py's count too). Continue tomorrow")
        self.client = self.client or get_client()
        self.made += 1
        try:
            return self.client.search(**query)
        except spotipy.SpotifyException as error:
            if error.http_status == 429:  # never retried
                until = rate_limit.remember((error.headers or {}).get("Retry-After"))
                raise SearchStopped(f"Spotify said 'too many requests' (429). Nothing is sent before {until:%Y-%m-%d %H:%M}")
            raise
