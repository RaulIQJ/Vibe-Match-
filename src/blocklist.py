"""Which catalog songs a mix must never show: songs I already know, and other versions of them.

Usage: python src/blocklist.py        count each rule and write notes/BLOCKED_SONGS.md, with examples to check

Offline. The rules are decision 4 in notes/DAILY_MIX_PLAN.md. Two songs count as versions of each other when their titles
are the same once version wording, accents, upper/lower case and punctuation are ignored.
"""
import glob
import os
import re
import sys
import unicodedata
from datetime import date

import pandas as pd

from build_catalog import normalize
from fetch_library import load_json

HISTORY_DIR = "data/user/streaming_history"  # put Spotify's "extended streaming history" files here when they arrive
BLOCKED_MD = "notes/BLOCKED_SONGS.md"        # both hold my listening data, so neither goes into git
BLOCKED_CSV = "data/user/blocked_songs.csv"
REMOVED_CSV = "data/user/library_removed.csv"  # songs that left my library; update_likes.py keeps this list
REMOVED_COLUMNS = ["track_id", "track_name", "artist", "isrc"]

MIN_PLAYED_MS = 30_000
EXAMPLES = 15
SEED = 2027

# The rules, in the order they're checked. A song is counted under the first one that applies
RULES = {
    "library": "Already in my library or top tracks (same Spotify ID, ISRC, or artist + title)",
    "version": "Another version of a library song, by the same artist",
    "credited": "Same title, by another artist credited on my library song",
    "title": "Same title as a library song, by a different artist",
    "excluded": "Only in the two excluded playlists (or another version of one of those)",
    "removed": "Was in my library and isn't anymore (or another version of one of those)",
    "played": "Played for 30 seconds or more (or another version of one of those)",
}

# ---------------------------------------------------------------- titles

# Version wording that counts anywhere inside a (bracket) or after a " - ". Accents are already gone here
VERSION_WORDS = re.compile(r"""(?<!\w)(?:
      en\ vivo | en\ directo | live(?=\s*$|\W*\s(?:at|from|in|on|en|desde|sessions?|version|performance|acoustic|recording|\d))
    | acoustic | acustic[oa]s? | unplugged | sesion(?:es)? | sessions? | colors\ show
    | version(?:es)? | ver\. | v\.\ | remix(?:es)? | rmx | mix | mixed | edit | mashup | flip(?=\s*$) | cover(?=\s*$|\s+(?:version|de|of|by)\b)
    | remaster\w* | sped\ up | slowed | reverb | nightcore
    | feat | feats | featuring | ft | prod | dueto | duet
    | instrumental | karaoke | a\ ?cappella | a\ ?capella | demo | extended | deluxe | bonus | singles | single\ (?:version|edit)
    | (?:alt|alternate)\ take | take\ \d+ | explicit | originale? | official | oficial | visualizer
    )(?!\w)""", re.VERBOSE)
# These only count at the start of the part ("with Ana"), or as the whole part ("Banda", "Con Banda", "Cumbia")
STARTS = re.compile(r"(?:with|con|from|&)\s")
STYLES = r"banda|norten[oa]s?|mariachi|sierren[oa]s?|trio|cumbia|bolero|tololoche|corrido tumbado"
WHOLE = re.compile(rf"\s*(?:(?:con|en|a|version)\s)?(?:{STYLES}|single)\s*")
# Without brackets or a dash, only clear cases at the end: "Cielo Roto ft. Ana", but not "Grab a Feat"
LOOSE_FEAT = re.compile(r"(?<=\S)\s+(?:feat|ft|featuring)\b\.?\s+\S.*$")
LOOSE_END = re.compile(rf"(?<=\S)\s+(?:remix|rmx|en vivo|en directo|sped up|slowed|acoustic|acustic[oa]|remaster\w*"
                       rf"|version (?:{STYLES}|acustica|original|extendida))\s*$")


def plain(text):
    """Lowercase, no accents: 'Acústico' -> 'acustico'."""
    text = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in text if not unicodedata.combining(c)).casefold()


def is_version_wording(part):
    return bool(VERSION_WORDS.search(part) or STARTS.match(part.strip()) or WHOLE.fullmatch(part))


def bare_title(title, artist=""):
    """The title without version wording: 'Cielo Roto (En Vivo) - Remix' -> 'cielo roto'."""
    text = re.sub(r"[(\[]([^()\[\]]*)[)\]]?", lambda m: " " if is_version_wording(m[1]) else f" {m[1]} ", plain(title))
    parts = re.split(r"\s+[-–—]\s+", text.strip())
    while len(parts) > 1 and (is_version_wording(parts[-1]) or not parts[-1].strip()):
        parts.pop()
    if len(parts) > 1 and artist and plain(artist) in parts[0]:
        parts = parts[1:]  # Last.fm sometimes has 'Artist - Title' as the title
    text = LOOSE_FEAT.sub("", " - ".join(parts))
    return LOOSE_END.sub("", text).strip()


def words(text):
    """Only the words: "Don't!" = 'dont', 'S.O.S' = 'sos', '5-7' = '5 7'."""
    return " ".join(re.findall(r"\w+", re.sub(r"[.'’‘`´]", "", plain(text))))


def title_key(title, artist=""):
    """What two versions of one song have in common. Falls back on the full title, for titles like '(Remix)' or '♡'."""
    return words(bare_title(title, artist)) or words(title) or plain(title).strip()


# ---------------------------------------------------------------- my streaming history, once it arrives

def load_played(folder=None):
    """Every song I played for 30+ seconds in one go: a table of track_id, track_name, artist. Empty until the files arrive."""
    files = sorted(glob.glob(os.path.join(folder or HISTORY_DIR, "**", "*.json"), recursive=True))
    plays = [e for path in files for e in load_json(path)]
    if files and not any("ms_played" in e for e in plays):
        raise SystemExit(f"The files in {folder or HISTORY_DIR} aren't Spotify's extended streaming history, so they'd block nothing.")
    rows = {}
    for e in plays:
        title, artist = e.get("master_metadata_track_name"), e.get("master_metadata_album_artist_name")
        if title and artist and (e.get("ms_played") or 0) >= MIN_PLAYED_MS:  # podcasts have no track name
            track_id = (e.get("spotify_track_uri") or "").removeprefix("spotify:track:")
            rows[track_id or (title, artist)] = (track_id, title, artist)
    return pd.DataFrame(rows.values(), columns=["track_id", "track_name", "artist"])


def load_removed():
    """Songs that were in my library once. I still know them, so they stay blocked."""
    if not os.path.exists(REMOVED_CSV):
        return pd.DataFrame(columns=REMOVED_COLUMNS)
    return pd.read_csv(REMOVED_CSV, keep_default_na=False)


# ---------------------------------------------------------------- the rules

def known_songs(kept, history):
    """My library and top tracks as one list of songs: who, what, and every name they can be matched by."""
    columns = ["track_id", "track_name", "artist", "artists", "isrc", "track_key", "song_key"]
    top = history.assign(artists=history["artist"], song_key=history["track_key"])
    return pd.concat([kept[columns], top[columns]], ignore_index=True).fillna("")


def describe(title, names):
    return f"{title} — {names.replace(';', ', ')}"


def by_title(songs):
    """title_key -> the songs with that title, as (main artist, all credited artists, full title, description)."""
    found = {}
    artists = songs["artists"] if "artists" in songs else songs["artist"]
    for title, artist, names in zip(songs["track_name"], songs["artist"], artists):
        found.setdefault(title_key(title, artist), []).append(
            (normalize(artist), {normalize(a) for a in names.split(";")}, words(title), describe(title, names)))
    return found


def by_code(songs):
    """Spotify ID, ISRC or track key -> the song's description. The three can't be confused with each other."""
    found = {}
    for s in songs.fillna("").to_dict("records"):
        for code in (s["track_id"], s.get("isrc"), s.get("track_key"), s.get("song_key")):
            if code:
                found.setdefault(code, describe(s["track_name"], s.get("artists") or s["artist"]))
    return found


def find_blocked(tracks, kept, dropped, history, played=None, removed=None):
    """One row per blocked catalog song: track_key, rule, and the song of mine that caused it.

    kept, dropped: my library and the excluded playlists, from evaluate_v2.load_library. history: my top tracks.
    """
    mine = known_songs(kept, history)
    my_codes, titles = by_code(mine), by_title(mine)
    others = {"excluded": dropped, "removed": load_removed() if removed is None else removed,
              "played": load_played() if played is None else played}
    others = {rule: (by_code(songs), by_title(songs)) for rule, songs in others.items()}

    rows = []
    for t in tracks.itertuples():
        who, full = normalize(t.artist), words(t.track_name)
        key = title_key(t.track_name, t.artist)
        same_title = titles.get(key, [])
        same_code = my_codes.get(t.spotify_id) or my_codes.get(t.isrc)
        version = next((text for main, _, _, text in same_title if main == who), None)
        credited = next((text for _, names, _, text in same_title if who in names), None)

        if same_code:
            rule, because = "library", same_code
        elif version and any(main == who and title == full for main, _, title, _ in same_title):
            rule, because = "library", version
        elif version:
            rule, because = "version", version
        elif t.track_key in my_codes:  # the same song under a spelling only the library matching knows
            rule, because = "library", my_codes[t.track_key]
        elif credited:
            rule, because = "credited", credited
        elif same_title:
            rule, because = "title", same_title[0][3]
        else:  # the other lists only block the song itself and the same artist's versions of it
            for rule, (codes_, titles_) in others.items():
                because = (codes_.get(t.spotify_id) or codes_.get(t.isrc) or codes_.get(t.track_key)
                           or next((text for _, names, _, text in titles_.get(key, []) if who in names), None))
                if because:
                    break
            else:
                continue
        rows.append({"track_key": t.track_key, "track_name": t.track_name, "artist": t.artist, "rule": rule, "because": because})
    return pd.DataFrame(rows, columns=["track_key", "track_name", "artist", "rule", "because"])


def codes(pairs):
    """The Spotify IDs and ISRCs in (ID, ISRC) pairs, as one set. Two songs that share one are the same recording."""
    pairs = list(pairs)
    return ({i for i, _ in pairs if isinstance(i, str)} | {c.upper() for _, c in pairs if isinstance(c, str)}) - {""}


def known_codes(*lists):
    """The codes of every song in these lists. For checking a pick again once its Spotify ID is known."""
    return codes(pair for songs in lists for pair in zip(songs["track_id"], songs.get("isrc", [None] * len(songs))))


def title_keys(tracks):
    return pd.Series([title_key(t, a) for t, a in zip(tracks["track_name"], tracks["artist"])], index=tracks.index, dtype=object)


def one_version_each(tracks):
    """Of several catalog songs with the same title, keep the first (the tables are sorted by listeners)."""
    return tracks[~title_keys(tracks).duplicated()]


# ---------------------------------------------------------------- the report

def examples(songs):
    """Up to 15 songs to look at. Titles that aren't written like mine come first: that's where a wrong match would be."""
    songs = songs.sample(frac=1, random_state=SEED)
    differs = [words(title) != words(because.rsplit(" — ", 1)[0]) for title, because in zip(songs["track_name"], songs["because"])]
    picked = songs.assign(differs=differs).sort_values("differs", ascending=False, kind="stable").head(EXAMPLES)
    return picked.sort_values("track_name", key=lambda names: names.map(plain))


def report(tracks, blocked, played_songs):
    """notes/BLOCKED_SONGS.md: counts per rule and 15 examples each."""
    left = tracks[~tracks["track_key"].isin(blocked["track_key"])]
    first = one_version_each(left)
    twins = left[~left.index.isin(first.index)]
    shown = dict(zip(title_keys(first), zip(first["track_name"], first["artist"])))
    twins = twins.assign(because=[describe(*shown[key]) for key in title_keys(twins)])
    counts = blocked["rule"].value_counts()

    lines = ["# Blocked songs", "",
             f"Written by `python src/blocklist.py` on {date.today().isoformat()}. All {len(blocked):,} blocked songs are in `{BLOCKED_CSV}`.", "",
             "**What to look for:** rows where the two songs are clearly different songs. Tell me which ones, and I'll adjust that rule.", "",
             "| Rule | Songs blocked |", "|---|---|"]
    lines += [f"| {text} | {counts.get(rule, 0):,} |" for rule, text in RULES.items()]
    lines += [f"| **Left for the mixes** | **{len(left):,}** of {len(tracks):,} catalog songs |", "",
              f"{len(twins)} of those {len(left):,} share their title with a more popular song that is also left. Two songs with the same title "
              "never both appear, and the more popular one goes first.", ""]
    if not played_songs:
        lines += [f"Your extended streaming history hasn't arrived, so its rule blocks nothing yet. When it does, put the files in `{HISTORY_DIR}/` "
                  "and run this again.", ""]

    sections = [(text, blocked[blocked["rule"] == rule]) for rule, text in RULES.items()]
    sections.append(("Same title twice among the songs that are left", twins))
    for title, songs in sections:
        lines += [f"## {title}: {len(songs):,}", ""]
        if songs.empty:
            lines += ["None.", ""]
            continue
        lines += ["All of them:" if len(songs) <= EXAMPLES else f"{EXAMPLES} examples, titles that aren't written the same first:", "",
                  "| Blocked song | Because of |", "|---|---|"]
        lines += [f"| {describe(s.track_name, s.artist)} | {s.because} |".replace("\n", " ") for s in examples(songs).itertuples()]
        lines.append("")
    return "\n".join(lines)


def main():
    import evaluate as ev  # slow to load, and only needed here
    from evaluate_v2 import load_library
    sys.stdout.reconfigure(encoding="utf-8")
    ev.block_network()
    catalog, history = ev.load_data()
    tracks = catalog["tracks"]
    kept, dropped = load_library(tracks)
    played = load_played()
    blocked = find_blocked(tracks, kept, dropped, history, played)

    blocked.to_csv(BLOCKED_CSV, index=False)
    os.makedirs(os.path.dirname(BLOCKED_MD), exist_ok=True)
    with open(BLOCKED_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write(report(tracks, blocked, len(played)))
    counts = blocked["rule"].value_counts()
    for rule, text in RULES.items():
        print(f"{counts.get(rule, 0):>6}  {text}")
    print(f"{len(tracks) - len(blocked):>6}  left for the mixes, of {len(tracks)}\nExamples to check: {BLOCKED_MD}")


if __name__ == "__main__":
    main()
