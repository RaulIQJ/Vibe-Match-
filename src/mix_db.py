"""The Daily Mix database: the mixes, their songs and my ratings. Plan: notes/DAILY_MIX_PLAN.md

The real one is data/user/vibematch.db (gitignored). VIBEMATCH_DB points to another file instead; the tests always set it.
Which method picked which song is only kept as one scrambled block per mix, so looking around in the database can't
give it away. open_sources() is the only thing that reads those blocks, and it refuses until the blind test is over.
"""
import base64
import json
import os
import sqlite3
import zlib
from datetime import datetime

DB_PATH = "data/user/vibematch.db"

STAGE_1, STAGE_2, EXTRA = 1, 2, 3
MIXES = {STAGE_1: 4, STAGE_2: 12}  # one per group, then three more per group. EXTRA is only for too many skips

TABLES = """
CREATE TABLE IF NOT EXISTS mixes (
    mix_id      INTEGER PRIMARY KEY,
    stage       INTEGER NOT NULL,
    taste_group INTEGER NOT NULL,
    date        TEXT NOT NULL,
    seed        TEXT NOT NULL,
    rules       TEXT NOT NULL,      -- version of the mix rules
    liked_songs INTEGER,            -- how many of my songs it was built from
    status      TEXT NOT NULL DEFAULT 'unfinished' CHECK (status IN ('unfinished', 'ready')),
    mix_rating  INTEGER CHECK (mix_rating BETWEEN 1 AND 10)
);
CREATE TABLE IF NOT EXISTS mix_songs (
    mix_id      INTEGER NOT NULL REFERENCES mixes,
    position    INTEGER NOT NULL,
    track_key   TEXT NOT NULL UNIQUE,   -- unique over all mixes: a song is shown once in the whole test
    title       TEXT NOT NULL,
    artist      TEXT NOT NULL,
    spotify_id  TEXT NOT NULL UNIQUE,
    isrc        TEXT,
    PRIMARY KEY (mix_id, track_key),
    UNIQUE (mix_id, position)
);
CREATE TABLE IF NOT EXISTS mix_sources (
    mix_id      INTEGER PRIMARY KEY REFERENCES mixes,
    sealed      TEXT NOT NULL       -- see seal()
);
CREATE TABLE IF NOT EXISTS ratings (
    mix_id      INTEGER NOT NULL,
    track_key   TEXT NOT NULL,
    knew_it     INTEGER CHECK (knew_it IN (0, 1)),
    rating      INTEGER CHECK (rating BETWEEN 1 AND 10),
    skipped     INTEGER NOT NULL DEFAULT 0 CHECK (skipped IN (0, 1)),
    comment     TEXT,
    rated_at    TEXT NOT NULL,
    PRIMARY KEY (mix_id, track_key),
    FOREIGN KEY (mix_id, track_key) REFERENCES mix_songs (mix_id, track_key)
);
CREATE TABLE IF NOT EXISTS lookup_misses (
    track_key   TEXT PRIMARY KEY,
    mix_id      INTEGER NOT NULL REFERENCES mixes,
    date        TEXT NOT NULL,
    reason      TEXT NOT NULL
);
"""
ANSWERS = ("knew_it", "rating", "skipped", "comment")


class StillBlind(SystemExit):
    """The blind test isn't over, so nothing about where songs came from can be read."""


class Locked(SystemExit):
    """The final result has been counted, so my answers can't change anymore."""


# ---------------------------------------------------------------- opening it

def db_path():
    return os.environ.get("VIBEMATCH_DB") or DB_PATH


def connect(path=None):
    """Open the database, and create it on first use. Close it when done: Windows can't delete an open file."""
    path = path or db_path()
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript(TABLES)
    return db


def file_of(db):
    return db.execute("PRAGMA database_list").fetchone()["file"]


def is_real(db):
    """Is this the real vibematch.db, and not one from a test?"""
    return os.path.normcase(os.path.abspath(file_of(db))) == os.path.normcase(os.path.abspath(DB_PATH))


def result_path(db):
    """The final result is saved next to the database it was counted from. Once it exists, the test is closed."""
    return os.path.join(os.path.dirname(file_of(db)), "mix_result.txt")


# ---------------------------------------------------------------- building a mix

def start_mix(db, stage, group, day, rules):
    """Add a mix as unfinished, so it keeps its number, date and seed if the lookup has to stop halfway."""
    with db:
        mix_id = db.execute("SELECT COALESCE(MAX(mix_id), 0) + 1 FROM mixes").fetchone()[0]
        db.execute("INSERT INTO mixes (mix_id, stage, taste_group, date, seed, rules) VALUES (?, ?, ?, ?, ?, ?)",
                   (mix_id, stage, group, day, f"{day.replace('-', '')}-{group}-{mix_id}", rules))
    return get_mix(db, mix_id)


def finish_mix(db, mix_id, liked_songs, songs, sources, misses, day):
    """Save everything about a finished mix at once: either all of it is saved, or nothing.

    songs: dicts in the order they're shown. sources: where they came from (scrambled before saving).
    misses: track key -> why the song couldn't be used.
    """
    with db:
        db.executemany("INSERT INTO mix_songs (mix_id, position, track_key, title, artist, spotify_id, isrc) VALUES (?, ?, ?, ?, ?, ?, ?)",
                       [(mix_id, n, s["track_key"], s["title"], s["artist"], s["spotify_id"], s["isrc"]) for n, s in enumerate(songs, start=1)])
        db.execute("INSERT INTO mix_sources (mix_id, sealed) VALUES (?, ?)", (mix_id, seal(sources)))
        db.executemany("INSERT INTO lookup_misses (track_key, mix_id, date, reason) VALUES (?, ?, ?, ?)",
                       [(key, mix_id, day, reason) for key, reason in misses.items()])
        db.execute("UPDATE mixes SET status = 'ready', liked_songs = ? WHERE mix_id = ?", (liked_songs, mix_id))


def seal(data):
    """One unreadable block of text. Not a secret code: it only keeps me from seeing the answer by accident."""
    return base64.b64encode(zlib.compress(json.dumps(data).encode("utf-8"))).decode("ascii")


def unseal(block):
    return json.loads(zlib.decompress(base64.b64decode(block)))


def open_sources(db):
    """mix_id -> where its songs came from. Refuses until all 16 mixes are rated."""
    rated = sum(is_rated(db, m) for m in get_mixes(db) if m["stage"] in MIXES)
    planned = sum(MIXES.values())
    if rated < planned:
        raise StillBlind(f"{rated} of {planned} mixes are rated. Nothing by source can be shown before all {planned} are.")
    return {row["mix_id"]: unseal(row["sealed"]) for row in db.execute("SELECT mix_id, sealed FROM mix_sources")}


# ---------------------------------------------------------------- reading

def get_mix(db, mix_id):
    return db.execute("SELECT * FROM mixes WHERE mix_id = ?", (mix_id,)).fetchone()


def get_mixes(db, stage=None):
    return db.execute("SELECT * FROM mixes WHERE ? IS NULL OR stage = ? ORDER BY mix_id", (stage, stage)).fetchall()


def get_songs(db, mix_id=None):
    """A mix's songs in the order they're shown, with my answers so far. Without a mix_id: the songs of every mix."""
    return db.execute("""SELECT s.*, r.knew_it, r.rating, COALESCE(r.skipped, 0) AS skipped, r.comment
                         FROM mix_songs s LEFT JOIN ratings r USING (mix_id, track_key)
                         WHERE ? IS NULL OR s.mix_id = ? ORDER BY s.mix_id, s.position""", (mix_id, mix_id)).fetchall()


def missed_songs(db):
    return {row["track_key"] for row in db.execute("SELECT track_key FROM lookup_misses")}


def is_answered(song):
    """Skipped, or rated: a song only counts as rated when both answers are in."""
    return bool(song["skipped"]) or (song["knew_it"] is not None and song["rating"] is not None)


def is_rated(db, mix):
    """A mix counts as rated when every song is rated or skipped, and the whole-mix rating is in."""
    return mix["status"] == "ready" and mix["mix_rating"] is not None and all(map(is_answered, get_songs(db, mix["mix_id"])))


# ---------------------------------------------------------------- my answers, saved one by one

def check_open(db):
    if os.path.exists(result_path(db)):
        raise Locked(f"The final result is already counted ({result_path(db)}), so answers can't change anymore.")


def save_answer(db, mix_id, track_key, **answer):
    """Save one change right away. My other answers about the song stay as they are."""
    unknown = set(answer) - set(ANSWERS)
    if unknown or not answer:
        raise ValueError(f"expected one or more of {ANSWERS}, got {sorted(answer)}")
    check_open(db)
    columns = list(answer)
    with db:
        db.execute(f"""INSERT INTO ratings (mix_id, track_key, rated_at, {', '.join(columns)})
                       VALUES (?, ?, ?, {', '.join('?' * len(columns))})
                       ON CONFLICT (mix_id, track_key) DO UPDATE SET rated_at = excluded.rated_at,
                       {', '.join(f'{c} = excluded.{c}' for c in columns)}""",
                   (mix_id, track_key, datetime.now().isoformat(timespec="seconds"), *answer.values()))


def save_mix_rating(db, mix_id, rating):
    check_open(db)
    with db:
        db.execute("UPDATE mixes SET mix_rating = ? WHERE mix_id = ? AND status = 'ready'", (rating, mix_id))
