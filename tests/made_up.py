"""A small made-up music world for the Daily Mix tests: 4 groups of invented artists, their songs, and an invented library."""
import contextlib
from unittest import mock

import numpy as np
import pandas as pd

import tests  # noqa: F401  (sets up the path and blocks the internet)
import blocklist as bl
import daily_mix as dm
import evaluate as ev
import lastfm
import mix_db
from build_catalog import track_keys
from spotify_ids import from_catalog

LIBRARY_COLUMNS = ["track_id", "track_name", "artist", "artists", "isrc", "track_key", "song_key"]


def library(songs):
    """Library rows from (title, 'Main;Featured', track_id, isrc)."""
    table = pd.DataFrame(songs, columns=["track_name", "artists", "track_id", "isrc"])
    table["artist"] = table["artists"].str.split(";").str[0]
    table["track_key"] = table["song_key"] = track_keys(table) if len(table) else []
    return table[LIBRARY_COLUMNS]


def world(n_groups=4, artists=16, known=12, songs_each=12, liked_each=3):
    """Per group: `artists` artists with `songs_each` songs each. I've liked `liked_each` songs by the first `known` of them."""
    rng = np.random.default_rng(7)
    names = [f"Voz {g} {a:02}" for g in range(1, n_groups + 1) for a in range(artists)]
    group_of = {name: int(name.split()[1]) for name in names}
    rows = [{"track_name": f"Tema {name[4:]} {s:02}", "artist": name, "catalog_artist": name, "liked": int(name[-2:]) < known and s < liked_each}
            for name in names for s in range(songs_each)]
    tracks = pd.DataFrame(rows)
    tracks["track_key"] = track_keys(tracks)
    tracks["listeners"] = rng.integers(1_000, 1_000_000, len(tracks))
    tracks["popularity"] = np.log1p(tracks["listeners"]) / np.log1p(tracks["listeners"].max())
    tracks["spotify_match"] = rng.choice(["exact", "none", "fuzzy", None], len(tracks), p=[0.4, 0.03, 0.02, 0.55])
    found = tracks["spotify_match"] == "exact"
    tracks["spotify_id"] = np.where(found, "id " + tracks["track_key"], None)
    tracks["isrc"] = np.where(found, "ISRC " + tracks["track_key"], None)
    tracks = tracks.sort_values(["listeners", "track_key"], ascending=[False, True]).reset_index(drop=True)

    style = np.array([group_of[n] for n in names])
    close = np.where(style[:, None] == style[None, :], 0.5, 0.02) + rng.uniform(0, 0.4, (len(names), len(names)))
    sims = pd.DataFrame((close + close.T) / 2, index=names, columns=names)
    mine = tracks[tracks["liked"]]
    kept = library([(s.track_name, s.artist, f"id {s.track_key}", f"ISRC {s.track_key}") for s in mine.itertuples()])
    history = kept.head(5)[["track_id", "track_name", "artist", "isrc", "track_key"]]
    played, removed = pd.DataFrame(columns=["track_id", "track_name", "artist"]), pd.DataFrame(columns=bl.REMOVED_COLUMNS)
    catalog = {"tracks": tracks.drop(columns="liked"), "sims": {"combined": sims, "lastfm": sims}, "tags": {}}
    return {"catalog": catalog, "groups": group_of, "kept": kept, "dropped": library([]), "history": history, "played": played,
            "removed": removed}


def describe(w):
    return dm.describe_songs(w["catalog"], w["groups"], w["kept"], w["dropped"], w["history"], w["played"], w["removed"])


@contextlib.contextmanager
def fake_lastfm(tracks, missing=()):
    """Invented co-listening: every song has 15 'similar' ones. Songs in `missing` were never asked about, and asking fails loudly."""
    songs = list(zip(tracks["artist"], tracks["track_name"]))
    position = {song: i for i, song in enumerate(songs)}
    same_group = {prefix: [s for s in songs if s[0].startswith(prefix)] for prefix in {artist[:5] for artist, _ in songs}}

    def similar(artist, title, limit=100):
        if (artist, title) in missing:
            raise AssertionError("building a mix must not ask Last.fm about a song it has no saved list for")
        rng = np.random.default_rng(position[artist, title])
        near = same_group[artist[:5]]
        picked = rng.choice(len(near), 15, replace=False)
        return [(*near[i], float(m)) for i, m in zip(picked, np.sort(rng.uniform(0.05, 1, 15))[::-1])]

    with mock.patch.object(lastfm, "similar_tracks", similar), \
            mock.patch.object(ev, "has_similar_tracks", lambda row: (row["artist"], row["track_name"]) not in missing):
        yield


def quick_db(path):
    """A test database that doesn't wait for the disk after every answer: 16 rated mixes are about 370 saves."""
    db = mix_db.connect(path)
    db.execute("PRAGMA synchronous = OFF")
    db.execute("PRAGMA journal_mode = MEMORY")
    return db


def find_everything(song):
    """A fake lookup that finds every song, except those the catalog already marks as not found."""
    return from_catalog(song) or (f"new id {song['track_key']}", f"NEW ISRC {song['track_key']}")


def add_mix(db, stage=mix_db.STAGE_1, group=1, songs=4, slots=None, title="Tema", listed=None, missed=None):
    """A finished made-up mix, without building it. slots: where each song came from (default: taking turns)."""
    mix = mix_db.start_mix(db, stage, group, "2027-01-01", "test")
    n = mix["mix_id"]
    slots = slots or ["AB"[i % 2] for i in range(songs)]
    rows = [{"track_key": f"voz {n} {i} :: {title} {i}", "title": f"{title} {n}-{i}", "artist": f"Voz {n} {i}",
             "spotify_id": f"id-{n}-{i}", "isrc": None} for i in range(len(slots))]
    sources = {"songs": {r["track_key"]: [slot, 1, 1, int(slot == "new")] for r, slot in zip(rows, slots)},
               "listed": listed or {"A": 9, "B": 9, "both": 11}, "missed": missed or {}}
    mix_db.finish_mix(db, n, 10, rows, sources, {}, "2027-01-01")
    return mix_db.get_mix(db, n)


def rate_mix(db, mix_id, answer=(0, 8), overall=7):
    """Answer every song of a mix. answer: (knew it, rating), or a function of the song."""
    for song in mix_db.get_songs(db, mix_id):
        knew_it, rating = answer(song) if callable(answer) else answer
        mix_db.save_answer(db, mix_id, song["track_key"], knew_it=knew_it, rating=rating)
    mix_db.save_mix_rating(db, mix_id, overall)
