"""Bring my saved likes up to date, so a song I liked yesterday is never shown as new. daily_mix.py runs this before every mix.

Usage: python src/update_likes.py
       python src/update_likes.py --accept-fewer    use a new full list even though it's less than half of the saved one

Liked Songs come newest first, so it reads until it meets one that's already saved: usually 1 request. Once a week it fetches
everything again (about 100 requests), to catch playlist changes and removed likes. Nothing is replaced until everything has
arrived. On a 429 it stops and doesn't retry; the next run continues.
"""
import argparse
import contextlib
import os
import re
import shutil
import sys
import time

import pandas as pd
import requests
from spotipy.oauth2 import SpotifyOauthError

import blocklist as bl
import fetch_library as lib
import rate_limit
from spotify_pull import get_auth

DAYS_BETWEEN_REFRESHES = 7
NEW_SUFFIX, OLD_SUFFIX = "_new", "_before"  # a refresh in progress, and the pages it replaced last time


class NotUpdated(SystemExit):
    """My likes couldn't be brought up to date, so no mix should be built."""


def add_newest(auth):
    """Read Liked Songs from the top down to the first entry that's already saved. Returns how many are new.

    An entry is a song plus the moment I liked it: an old song that I liked again is new, and doesn't hide the ones below it.
    """
    known = {(s["track_id"], s["added_at"]) for page in lib.saved_pages("liked") for s in page["items"] if "skip" not in s}
    new, offset, reached = {}, 0, False
    while not reached:
        data = lib.api_get(auth, "/me/tracks", limit=lib.PAGE_SIZE, offset=offset)
        for song in (lib.slim_song(x) for x in data["items"] if x):
            if "skip" in song:
                continue
            entry = (song["track_id"], song["added_at"])
            if entry in known:
                reached = True
                break
            new.setdefault(entry, song)
        reached = reached or not data.get("next")
        offset += lib.PAGE_SIZE

    if new:  # saved only now: stopping halfway would leave a gap that the next update can't see
        file = f"{lib.PAGES_DIR}/liked_{0:06d}.json"
        page = lib.load_json(file)
        lib.save_json(file, {**page, "items": [*new.values(), *page["items"]]})
    return len(new)


def refresh_due():
    """Is the last full fetch a week old, or was there never a complete one?"""
    me, liked = f"{lib.PAGES_DIR}/me.json", lib.saved_pages("liked")
    if not os.path.exists(me) or not liked or liked[-1]["next"]:
        return True
    return time.time() - os.path.getmtime(me) > DAYS_BETWEEN_REFRESHES * 86400


@contextlib.contextmanager
def pages_in(folder):
    """Let fetch_library.py work in another folder for a moment."""
    usual, lib.PAGES_DIR = lib.PAGES_DIR, folder
    try:
        yield
    finally:
        lib.PAGES_DIR = usual


def count_likes():
    return sum("skip" not in s for page in lib.saved_pages("liked") for s in page["items"])


def refresh(auth, accept_fewer=False):
    """Fetch everything again into a new folder, and use it only once it's complete."""
    usual, new, old = lib.PAGES_DIR, lib.PAGES_DIR + NEW_SUFFIX, lib.PAGES_DIR + OLD_SUFFIX
    had = count_likes()
    with pages_in(new):
        lib.fetch(auth)  # raises Stop if it can't finish; the pages that arrived are kept for the next run
        has = count_likes()
    if has < had / 2 and not accept_fewer:
        raise NotUpdated(f"Spotify now lists {has} Liked Songs and {had} were saved, which looks wrong. Nothing was replaced. "
                         "If it's right, run: python src/update_likes.py --accept-fewer")
    shutil.rmtree(old, ignore_errors=True)
    if os.path.exists(usual):
        os.replace(usual, old)
    os.replace(new, usual)


def remember_removed(before, after):
    """Songs that left my library are still songs I know, so they go on a list that keeps them blocked."""
    gone = pd.concat([bl.load_removed(), before], ignore_index=True).drop_duplicates("track_id")
    gone = gone[~gone["track_id"].isin(after["track_id"])]
    if len(gone) or os.path.exists(bl.REMOVED_CSV):
        gone[bl.REMOVED_COLUMNS].to_csv(bl.REMOVED_CSV, index=False)


def update(auth=None, accept_fewer=False):
    """Update the saved likes, or raise NotUpdated. Returns a line about what changed."""
    new, old = lib.PAGES_DIR + NEW_SUFFIX, lib.PAGES_DIR + OLD_SUFFIX
    if not os.path.exists(lib.PAGES_DIR) and os.path.exists(old):  # stopped in the middle of swapping the folders
        os.replace(old, lib.PAGES_DIR)
    before = pd.read_csv(lib.TRACKS_OUT, keep_default_na=False) if os.path.exists(lib.TRACKS_OUT) else pd.DataFrame(columns=lib.COLUMNS)
    try:
        rate_limit.check()
        auth = auth or get_auth()
        full = refresh_due()
        if full:
            print("Fetching my whole library again" + (" (continuing)" if os.path.exists(new) else "") + ". This happens once a week.")
            refresh(auth, accept_fewer)
        added = add_newest(auth)
    except rate_limit.Paused as pause:
        raise NotUpdated(f"My likes couldn't be updated. {pause}")
    except lib.Stop as stop:
        if "429" in str(stop):
            seconds = re.search(r"Retry-After: (\d+)", str(stop))
            rate_limit.remember(seconds and seconds[1])
        raise NotUpdated(f"My likes couldn't be updated: {stop}")
    except (requests.RequestException, SpotifyOauthError) as error:
        raise NotUpdated(f"My likes couldn't be updated: the Spotify login failed ({type(error).__name__}).")
    after, _, _ = lib.build_tables()
    remember_removed(before, after)
    return f"Likes are up to date: {'the whole library was fetched again' if full else f'{added} new'}."


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--accept-fewer", action="store_true")
    print(update(accept_fewer=parser.parse_args().accept_fewer))
