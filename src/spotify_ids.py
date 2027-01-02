"""Spotify IDs for the songs a mix picked."""
import pandas as pd


class Miss(Exception):
    """This song can't be used in a mix. The message says why."""


class OutOfSearches(Exception):
    """No more searches for now. The mix stays unfinished and can be continued later."""


def from_catalog(song):
    """(Spotify ID, ISRC) if the catalog already has them, None if the song was never searched."""
    if pd.isna(song["spotify_match"]):
        return None
    if song["spotify_match"] in ("exact", "history"):
        return song["spotify_id"], song["isrc"]
    raise Miss("only an inexact match on Spotify" if song["spotify_match"] == "fuzzy" else "not found on Spotify")


def look_up(song):
    codes = from_catalog(song)
    if codes is None:
        raise OutOfSearches("searching Spotify isn't written yet")
    return codes
