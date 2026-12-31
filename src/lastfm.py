"""Tiny Last.fm API client. Every response is cached on disk so re-runs are free and fast."""
import hashlib
import json
import os
import re
import time
import unicodedata

import requests
from dotenv import load_dotenv

load_dotenv()

API_URL = "https://ws.audioscrobbler.com/2.0/"
CACHE_DIR = "data/cache/lastfm"
MIN_SECONDS_BETWEEN_CALLS = 0.25  # Last.fm asks for at most ~5 requests per second

# Last.fm error codes worth retrying (temporary problems); anything else is a real answer
RETRYABLE_ERRORS = {8, 11, 16, 29}  # operation failed, service offline, temporary error, rate limit
NOT_FOUND_ERROR = 6  # the artist/track doesn't exist on Last.fm; a valid answer, so it's cached by default
RATE_LIMIT_ERROR = 29
CACHE_NOT_FOUND = True  # a bulk job can set this False so that no error response is ever saved

_last_call = 0.0


class LastfmError(RuntimeError):
    """Last.fm answered with an error. `code` is its error number (e.g. 29 = rate limit, 33 = Pro required)."""

    def __init__(self, message, code=None):
        super().__init__(message)
        self.code = code


def _cache_path(method, params):
    """One JSON file per (method, params) combination, named by a hash of the request."""
    key = json.dumps({"method": method, **params}, sort_keys=True)
    return os.path.join(CACHE_DIR, hashlib.sha1(key.encode("utf-8")).hexdigest() + ".json")


def call(method, **params):
    """Call a Last.fm method (e.g. 'artist.getSimilar') and return the JSON response.

    Checks the cache first. "Not found" style errors are cached too, so we don't ask again.
    """
    path = _cache_path(method, params)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    global _last_call
    query = {"method": method, "api_key": os.getenv("LASTFM_API_KEY"),
             "format": "json", "autocorrect": 1, **params}

    for attempt in range(4):
        wait = MIN_SECONDS_BETWEEN_CALLS - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.time()

        try:
            response = requests.get(API_URL, params=query, timeout=15)
            if response.status_code == 429:  # never retry this one, whatever the body says
                raise LastfmError(f"Last.fm {method} hit the rate limit (HTTP 429)", RATE_LIMIT_ERROR)
            data = response.json()
        except (requests.RequestException, ValueError):
            time.sleep(2 ** attempt)
            continue

        if data.get("error") in RETRYABLE_ERRORS:
            time.sleep(2 ** attempt)
            continue
        if not response.ok and "error" not in data:  # a failed request must not be cached as an answer
            time.sleep(2 ** attempt)
            continue
        break
    else:
        raise RuntimeError(f"Last.fm {method} kept failing for {params}")

    # Only cache real answers. A bad API key must not get saved as if it were the result.
    if data.get("error") not in (None, NOT_FOUND_ERROR):
        raise LastfmError(f"Last.fm {method} failed: {data.get('message')}", data["error"])
    if data.get("error") == NOT_FOUND_ERROR and not CACHE_NOT_FOUND:
        return data

    os.makedirs(CACHE_DIR, exist_ok=True)
    # Write to a temporary file, then rename: stopping mid-write can't leave a half-written cache entry
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(path + ".tmp", path)
    return data


def _words(name):
    """'Los Enanitos Verdes' -> {'los', 'enanitos', 'verdes'} (no accents, no punctuation)."""
    text = unicodedata.normalize("NFKD", name)
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold()
    return set(re.sub(r"[^\w]+", " ", text).split())


def _artist_call(method, artist, result_key, **params):
    """Call an artist.* method, but undo autocorrect when it jumps to a *different* artist.

    Autocorrect fixes typos, but it turned 'LUCKI' (Chicago rapper) into 'Lucky Twice' (Swedish pop):
    wrong top tracks, and tags mixing both acts. Last.fm reports the name it answered for in '@attr'.
    If one name's words contain the other's ('Los Enanitos Verdes' -> 'Enanitos Verdes') it's a spelling
    fix; otherwise ask again without autocorrect. Used for top tracks and tags, not similar artists.
    """
    data = call(method, artist=artist, **params)
    answered = data.get(result_key, {}).get("@attr", {}).get("artist")
    if answered:
        asked, got = _words(artist), _words(answered)
        if not (asked <= got or got <= asked):
            data = call(method, artist=artist, autocorrect=0, **params)
    return data


def _as_list(value):
    """Last.fm returns a bare object instead of a list when there's only one item."""
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def similar_artists(artist, limit=30):
    """[(name, match 0-1), ...] — artists whose listeners overlap with this one."""
    # No autocorrect guard here: for LUCKI, the autocorrected similar list was the right one (Young Thug,
    # Future, Playboi Carti), and without autocorrect Last.fm returned nothing.
    data = call("artist.getSimilar", artist=artist, limit=limit)
    items = _as_list(data.get("similarartists", {}).get("artist"))
    return [(a["name"], float(a.get("match", 0))) for a in items]


def artist_top_tracks(artist, limit=25):
    """[{track_name, artist, listeners, playcount, mbid}, ...] — the artist's most played songs."""
    data = _artist_call("artist.getTopTracks", artist, "toptracks", limit=limit)
    items = _as_list(data.get("toptracks", {}).get("track"))
    return [{
        "track_name": t["name"],
        "artist": t.get("artist", {}).get("name", artist),
        "listeners": int(t.get("listeners", 0)),
        "playcount": int(t.get("playcount", 0)),
        "mbid": t.get("mbid") or None,
    } for t in items]


def similar_tracks(artist, track, limit=100):
    """[(artist, track, match 0-1), ...] — songs Last.fm listeners play alongside this one."""
    data = call("track.getSimilar", artist=artist, track=track, limit=limit)
    items = _as_list(data.get("similartracks", {}).get("track"))
    return [(t.get("artist", {}).get("name", ""), t["name"], float(t.get("match", 0))) for t in items]


def track_info(artist, track):
    """{listeners, playcount, mbid} for one song. Zeros if Last.fm doesn't know it."""
    info = call("track.getInfo", artist=artist, track=track).get("track", {})
    return {
        "listeners": int(info.get("listeners", 0)),
        "playcount": int(info.get("playcount", 0)),
        "mbid": info.get("mbid") or None,
    }


def artist_top_tags(artist, limit=10):
    """[(tag, weight 0-100), ...] — genre/mood labels listeners put on this artist."""
    data = _artist_call("artist.getTopTags", artist, "toptags")
    items = _as_list(data.get("toptags", {}).get("tag"))
    return [(t["name"].lower(), int(t.get("count", 0))) for t in items[:limit]]
