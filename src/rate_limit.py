"""Remembers when Spotify answered "too many requests" (429), so that nothing asks again too early, even in a later run."""
import os
from datetime import datetime, timedelta

from fetch_library import load_json, save_json

PAUSE_FILE = "data/cache/spotify_pause.json"
# Spotify often doesn't say how long to wait, and the last block took a day. So: "continue another day", or later if it says so
SHORTEST_PAUSE = timedelta(hours=24)


class Paused(Exception):
    """Spotify asked us to wait, and it isn't time yet."""


def remember(retry_after=None):
    """Call this on a 429. retry_after: the seconds Spotify sent, if it did. Returns until when to wait."""
    asked = timedelta(seconds=int(retry_after)) if str(retry_after).isdecimal() else timedelta()
    until = datetime.now() + max(asked, SHORTEST_PAUSE)
    save_json(PAUSE_FILE, {"until": until.isoformat(timespec="seconds")})
    return until


def check():
    """Call this before asking Spotify anything."""
    if os.path.exists(PAUSE_FILE):
        until = datetime.fromisoformat(load_json(PAUSE_FILE)["until"])
        if datetime.now() < until:
            raise Paused(f"Spotify said 'too many requests' (429), so nothing is sent before {until:%Y-%m-%d %H:%M}.")
