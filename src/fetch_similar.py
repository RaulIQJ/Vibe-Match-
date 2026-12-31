"""Cache Last.fm's track.getSimilar for every catalog track: my top tracks first, then by listeners.

Usage: python src/fetch_similar.py             (everything not cached yet)
       python src/fetch_similar.py --limit 5   (try a few first)

Safe to stop (Ctrl+C) and run again: cached tracks are skipped and nothing half-written is left.
"""
import argparse
import os
import sys

import pandas as pd

import lastfm
from build_catalog import get_listening_history, track_keys
from similar_songs import TRACKS_CSV

SIMILAR_LIMIT = 100  # must match what similar_songs.py asks for, or it won't find the cached file
SECONDS_BETWEEN_CALLS = 1.0
# Errors where asking again can't help: invalid key, suspended key, rate limit, Pro required
STOP_CODES = {10, 26, lastfm.RATE_LIMIT_ERROR, 33}
MAX_FAILURES_IN_A_ROW = 5  # other errors skip that track, but this many in a row means something is wrong
PROGRESS_EVERY = 100


def fetch_order():
    """All catalog tracks: my top tracks first, then the rest, both by listeners (highest first)."""
    tracks = pd.read_csv(TRACKS_CSV)
    tracks["mine"] = tracks["track_key"].isin(track_keys(get_listening_history()))
    return tracks.sort_values(["mine", "listeners"], ascending=False, kind="stable")


def is_cached(artist, title):
    params = {"artist": artist, "track": title, "limit": SIMILAR_LIMIT}
    return os.path.exists(lastfm._cache_path("track.getSimilar", params))


def main():
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="stop after this many requests")
    args = parser.parse_args()

    # Slower than the client's default, stop on a rate limit instead of retrying, and save no errors
    lastfm.MIN_SECONDS_BETWEEN_CALLS = SECONDS_BETWEEN_CALLS
    lastfm.RETRYABLE_ERRORS = lastfm.RETRYABLE_ERRORS - {lastfm.RATE_LIMIT_ERROR}
    lastfm.CACHE_NOT_FOUND = False

    tracks = fetch_order()
    todo = [(r.artist, r.track_name) for r in tracks.itertuples() if not is_cached(r.artist, r.track_name)]
    print(f"{len(tracks)} tracks, {len(tracks) - len(todo)} already cached, {len(todo)} to fetch "
          f"(about {len(todo) * SECONDS_BETWEEN_CALLS / 60:.0f} minutes)")
    todo = todo[:args.limit]

    done = saved = not_found = failed = in_a_row = 0
    stopped = None
    try:
        for artist, title in todo:
            try:
                lastfm.similar_tracks(artist, title, limit=SIMILAR_LIMIT)
            except RuntimeError as error:
                if getattr(error, "code", None) in STOP_CODES:
                    stopped = str(error)
                    break
                failed += 1
                in_a_row += 1
                print(f"  failed: {title} — {artist}: {error}")
                if in_a_row == MAX_FAILURES_IN_A_ROW:
                    stopped = f"{in_a_row} failures in a row"
                    break
            else:
                in_a_row = 0
                if is_cached(artist, title):
                    saved += 1
                else:  # "track not found" is an error response, so it isn't saved
                    not_found += 1
            done += 1
            if done % PROGRESS_EVERY == 0:
                print(f"  {done}/{len(todo)}: {saved} saved, {not_found} not found, {failed} failed")
    except KeyboardInterrupt:
        stopped = "interrupted"

    print(f"{'Stopped' if stopped else 'Done'}: {saved} saved, {not_found} not found, {failed} failed"
          + (f"\n  {stopped}\n  Run the same command again to continue." if stopped else ""))
    if stopped:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
