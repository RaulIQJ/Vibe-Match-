"""Find a Spotify ID + ISRC for every catalog track by searching Spotify for artist + title.

Writes the IDs back into data/catalog/core_tracks.csv. Every search is cached, so if this stops
partway (rate limit, closed laptop) just run it again; it picks up where it left off.
If you re-run build_catalog.py, run this again too (it'll be fast, everything is cached).
"""
import argparse
import hashlib
import json
import os
import time
from difflib import SequenceMatcher

import pandas as pd
import requests
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials
from dotenv import load_dotenv

from build_catalog import normalize

load_dotenv()

CATALOG_CSV = "data/catalog/core_tracks.csv"
CACHE_DIR = "data/cache/spotify"
# Development Mode apps get a small, unpublished request budget. 2.5 requests/second for ~5 minutes
# (~700 searches) got the app blocked for 24 hours, so go slow and cap each run.
MIN_SECONDS_BETWEEN_CALLS = 1.0
DEFAULT_MAX_SEARCHES = 300
FUZZY_THRESHOLD = 0.85     # how similar two titles must be (0-1) to count as the same song

_last_call = 0.0
_searches_made = 0
_blocked = False  # set after a 429: no more API calls this run, but cached lookups still work
max_searches = DEFAULT_MAX_SEARCHES


class StopSearching(Exception):
    """Raised when a search would need the API but we can't call it (rate limit or budget used up)."""


def get_client():
    """Search doesn't need a user login, so use app-only credentials (no browser pop-up).

    retries=0: we handle rate limits ourselves, because spotipy would silently sleep for
    however long Spotify asks, which can be hours.
    """
    return spotipy.Spotify(auth_manager=SpotifyClientCredentials(),
                           retries=0, status_retries=0, requests_timeout=15)


def search(sp, query):
    """Search Spotify tracks; return a short list of {id, name, artists, isrc, release_date}."""
    path = os.path.join(CACHE_DIR, hashlib.sha1(query.encode("utf-8")).hexdigest() + ".json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    global _last_call, _searches_made, _blocked
    if _blocked:
        raise StopSearching("Spotify rate limit hit earlier this run")
    if _searches_made >= max_searches:
        raise StopSearching(f"used this run's budget of {max_searches} searches")

    for attempt in range(4):
        wait = MIN_SECONDS_BETWEEN_CALLS - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.time()
        _searches_made += 1

        try:
            items = sp.search(q=query, type="track", limit=5)["tracks"]["items"]
            break
        except spotipy.SpotifyException as e:
            if e.http_status == 429:
                # Never retry a 429: retrying makes it worse, and the block can last a day.
                # (spotipy often drops the Retry-After header, so we can't always say how long.)
                _blocked = True
                retry_after = e.headers.get("Retry-After")
                wait_for = f"{retry_after}s" if retry_after else "unknown, often ~24h"
                raise StopSearching(f"Spotify rate limit hit (retry after: {wait_for})")
            if e.http_status < 500:
                raise
            time.sleep(2 ** attempt)
        except requests.RequestException:
            time.sleep(2 ** attempt)
    else:
        raise RuntimeError(f"Spotify search kept failing for {query!r}")

    # Keep only what we use; full track objects are ~5 KB each
    results = [{
        "id": t["id"],
        "name": t["name"],
        "artists": [a["name"] for a in t["artists"]],
        "isrc": t.get("external_ids", {}).get("isrc"),
        "release_date": t.get("album", {}).get("release_date"),
    } for t in items if t]

    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False)
    return results


def best_match(items, artist, title):
    """Pick the result by the right artist whose title is closest. Returns (item, 'exact'|'fuzzy'|'none')."""
    want_artist, want_title = normalize(artist), normalize(title)
    best, best_score = None, 0.0
    for item in items:
        if want_artist not in {normalize(a) for a in item["artists"]}:
            continue
        score = SequenceMatcher(None, want_title, normalize(item["name"])).ratio()
        if score > best_score:
            best, best_score = item, score

    if best_score == 1.0:
        return best, "exact"
    if best_score >= FUZZY_THRESHOLD:
        return best, "fuzzy"
    return None, "none"


def match_track(sp, artist, title):
    """Try a strict field search first, then a loose one (field filters can miss on accents/symbols)."""
    a, t = artist.replace('"', ""), title.replace('"', "")
    for query in (f'track:"{t}" artist:"{a}"', f"{a} {t}"):
        item, kind = best_match(search(sp, query), artist, title)
        if item:
            return item, kind
    return None, "none"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only search this many tracks (for testing)")
    parser.add_argument("--max-searches", type=int, default=DEFAULT_MAX_SEARCHES,
                        help="stop after this many Spotify API calls (cached lookups are free)")
    args = parser.parse_args()
    global max_searches
    max_searches = args.max_searches

    tracks = pd.read_csv(CATALOG_CSV)
    for col in ["spotify_id", "isrc", "release_date", "spotify_match"]:
        if col not in tracks:
            tracks[col] = None
        tracks[col] = tracks[col].astype(object)
    # Rows from my history already have IDs from my Spotify pull
    tracks.loc[tracks["spotify_id"].notna() & tracks["spotify_match"].isna(), "spotify_match"] = "history"

    # Most likely recommendations first: my artists, then the closest similar artists, then popular songs
    todo = (tracks[tracks["spotify_match"].isna()]
            .sort_values(["artist_is_seed", "artist_score", "listeners"], ascending=False)
            .index[:args.limit])
    print(f"{len(todo)} tracks need a Spotify ID (this run makes at most {max_searches} searches)...")

    sp = get_client()
    stopped, skipped = None, 0
    try:
        for n, i in enumerate(todo, start=1):
            try:
                item, kind = match_track(sp, tracks.at[i, "artist"], tracks.at[i, "track_name"])
            except StopSearching as e:
                # Can't search this one now, but keep going: later tracks may be in the cache
                # (e.g. after build_catalog.py rewrote the CSV and every ID needs restoring)
                stopped, skipped = stopped or str(e), skipped + 1
                continue
            tracks.at[i, "spotify_match"] = kind
            if item:
                tracks.at[i, "spotify_id"] = item["id"]
                tracks.at[i, "isrc"] = item["isrc"]
                tracks.at[i, "release_date"] = item["release_date"]
            if n % 500 == 0:
                print(f"  {n}/{len(todo)}")
    finally:
        # Save whatever we got, even if we stopped early
        tracks.to_csv(CATALOG_CSV, index=False)

    if stopped:
        print(f"\nStopped searching: {stopped}. {skipped} tracks left for the next run "
              f"(cached ones were still restored).")

    counts = tracks["spotify_match"].value_counts(dropna=False)
    print(f"\nMatch results ({len(tracks)} tracks):")
    for kind, count in counts.items():
        print(f"  {str(kind):8} {count}")

    for kind in ["fuzzy", "none"]:
        sample = tracks[tracks["spotify_match"] == kind].head(5)
        if len(sample):
            print(f"\nA few '{kind}' matches to eyeball:")
            for _, row in sample.iterrows():
                print(f"  - {row['track_name']} — {row['artist']}")


if __name__ == "__main__":
    main()
