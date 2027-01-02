"""Save my Liked Songs and the songs in playlists I own, then report how they line up with the catalog.

Usage: python src/fetch_library.py                     fetch (or resume), then report
       python src/fetch_library.py --report            report again from the saved files, offline
       python src/fetch_library.py --report --exclude "Party" --exclude "Road trip"
       python src/fetch_library.py --refresh           forget the saved pages and fetch everything again

Every page is saved as it arrives, so a stopped run continues where it left off. On a rate limit (429)
it stops, prints Retry-After and does not retry. It only reads the catalog; it never changes it.
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import pandas as pd
import requests

from build_catalog import get_listening_history, normalize, track_keys
from similar_songs import ARTISTS_CSV, TRACKS_CSV
from spotify_pull import get_auth

API = "https://api.spotify.com/v1"
PAGE_SIZE = 50
SECONDS_BETWEEN_CALLS = 1.0

OUT_DIR = "data/user"  # personal data: gitignored
PAGES_DIR = f"{OUT_DIR}/library_pages"
TRACKS_OUT = f"{OUT_DIR}/library_tracks.csv"
PLAYLISTS_OUT = f"{OUT_DIR}/library_playlists.csv"
DUPLICATES_OUT = f"{OUT_DIR}/library_duplicates.csv"
REPORT_OUT = f"{OUT_DIR}/library_report.txt"
COLUMNS = ["track_id", "track_name", "artist", "artists", "isrc", "added_at", "source", "playlist_id"]

_last_call = 0.0


class Stop(Exception):
    """Fetching can't go on. Whatever arrived so far is already saved."""


class NotFound(Stop):
    pass


# ---------------------------------------------------------------- fetching

def api_get(auth, path, **params):
    """One paced GET. No retries of any kind: running the script again resumes."""
    global _last_call
    token = auth.get_access_token(as_dict=False)  # logs in or refreshes when needed
    wait = SECONDS_BETWEEN_CALLS - (time.time() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.time()

    try:
        response = requests.get(API + path, params=params, timeout=30,
                                headers={"Authorization": f"Bearer {token}"})
    except requests.RequestException as error:
        raise Stop(f"network problem on {path}: {type(error).__name__}")

    if response.status_code == 429:
        raise Stop(f"rate limited (429). Retry-After: {response.headers.get('Retry-After', 'not sent')} "
                   "seconds. Nothing was retried; don't run again before then.")
    if response.status_code == 404:
        raise NotFound(f"{path} not found (404)")
    if not response.ok:
        raise Stop(f"{path} failed with HTTP {response.status_code}: {response.text[:200]}")
    return response.json()


def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(path + ".tmp", path)  # stopping mid-write can't leave a half-written page


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def slim_song(entry):
    """One Liked Songs or playlist entry -> the fields I keep, or why it's skipped."""
    # Playlist entries call it 'item' now ('track' before February 2026); Liked Songs still use 'track'
    song = entry.get("item") or entry.get("track")
    if not isinstance(song, dict):
        return {"skip": "unavailable"}
    if entry.get("is_local") or song.get("is_local"):
        return {"skip": "local file"}
    if song.get("type", "track") != "track":
        return {"skip": "podcast"}
    names = [a.get("name") or "" for a in song.get("artists") or []]
    if not song.get("id") or not names or not names[0]:
        return {"skip": "unavailable"}
    return {"track_id": song["id"], "track_name": song.get("name") or "", "artists": names,
            "isrc": (song.get("external_ids") or {}).get("isrc"), "added_at": entry.get("added_at")}


def slim_playlist(p):
    total = (p.get("items") or p.get("tracks") or {}).get("total")
    return {"id": p["id"], "name": p.get("name") or "(no name)", "owner_id": (p.get("owner") or {}).get("id"),
            "total": total}


def pages(auth, name, path, slim):
    """All pages of one list. Saved pages are read from disk; only missing ones are requested."""
    offset = 0
    while True:
        file = f"{PAGES_DIR}/{name}_{offset:06d}.json"
        if os.path.exists(file):
            page = load_json(file)
        else:
            data = api_get(auth, path, limit=PAGE_SIZE, offset=offset)
            page = {"items": [slim(x) for x in data["items"] if x], "next": bool(data.get("next"))}
            save_json(file, page)
            print(f"  saved {name} from {offset} ({len(page['items'])} entries)")
        yield page
        if not page["next"]:
            return
        offset += PAGE_SIZE


def my_id(auth):
    file = f"{PAGES_DIR}/me.json"
    if not os.path.exists(file):
        save_json(file, {"id": api_get(auth, "/me")["id"]})
    return load_json(file)["id"]


def fetch(auth):
    me = my_id(auth)
    print("Liked Songs...")
    for _ in pages(auth, "liked", "/me/tracks", slim_song):
        pass

    print("Playlists...")
    playlists = [p for page in pages(auth, "playlists", "/me/playlists", slim_playlist) for p in page["items"]]
    for p in (p for p in playlists if p["owner_id"] == me):
        try:
            for _ in pages(auth, f"playlist_{p['id']}", f"/playlists/{p['id']}/items", slim_song):
                pass
        except NotFound as error:
            print(f"  skipped '{p['name']}': {error}")


# ---------------------------------------------------------------- saved pages -> CSV files

def saved_pages(name):
    files = sorted(glob.glob(f"{PAGES_DIR}/{glob.escape(name)}_[0-9][0-9][0-9][0-9][0-9][0-9].json"))
    return [load_json(f) for f in files]


def build_tables():
    """Turn the saved pages into (songs, playlists). Safe to run on a partial fetch."""
    me_file = f"{PAGES_DIR}/me.json"
    if not os.path.exists(me_file):
        raise SystemExit("Nothing fetched yet. Run: python src/fetch_library.py")
    me = load_json(me_file)["id"]

    listed = [p for page in saved_pages("playlists") for p in page["items"]]
    owned = [p for p in listed if p["owner_id"] == me]
    sources = [("liked", "", saved_pages("liked"))]
    sources += [(p["name"], p["id"], saved_pages(f"playlist_{p['id']}")) for p in owned]

    rows, playlists = [], []
    for source, playlist_id, its_pages in sources:
        entries = [e for page in its_pages for e in page["items"]]
        songs = [e for e in entries if "skip" not in e]
        rows += [{**e, "artist": e["artists"][0], "artists": ";".join(e["artists"]),
                  "source": source, "playlist_id": playlist_id} for e in songs]
        skipped = pd.Series([e["skip"] for e in entries if "skip" in e], dtype=object).value_counts()
        playlists.append({"playlist_id": playlist_id, "name": source, "songs": len(songs),
                          "skipped": "; ".join(f"{n} {why}" for why, n in skipped.items()),
                          "complete": bool(its_pages) and not its_pages[-1]["next"]})

    songs = pd.DataFrame(rows, columns=COLUMNS)
    playlists = pd.DataFrame(playlists)
    os.makedirs(OUT_DIR, exist_ok=True)
    songs.to_csv(TRACKS_OUT, index=False)
    playlists.to_csv(PLAYLISTS_OUT, index=False)
    listing_done = bool(saved_pages("playlists")) and not saved_pages("playlists")[-1]["next"]
    return songs, playlists, {"not_owned": len(listed) - len(owned), "listing_done": listing_done}


# ---------------------------------------------------------------- matching and dedupe

def match(songs, catalog):
    """Add the catalog row each entry matches (by Spotify ID, then track_key) and a key naming the song."""
    songs = songs.copy()
    songs["track_key"] = track_keys(songs)

    by_key = {k: i for i, k in enumerate(catalog["track_key"])}
    by_id = {}
    for i in catalog.sort_values("listeners", ascending=False).index:
        if isinstance(catalog.at[i, "spotify_id"], str):
            by_id.setdefault(catalog.at[i, "spotify_id"], i)

    rows, how = [], []
    for s in songs.itertuples():
        if s.track_id in by_id:
            rows.append(by_id[s.track_id])
            how.append("id")
        elif s.track_key in by_key:
            rows.append(by_key[s.track_key])
            how.append("track_key")
        else:
            rows.append(-1)
            how.append("none")
    songs["catalog_row"], songs["matched_by"] = rows, how

    # One key per song: the catalog's key if matched; entries sharing an ISRC are one recording
    key = [catalog.at[r, "track_key"] if r >= 0 else k for r, k in zip(rows, songs["track_key"])]
    songs["song_key"] = key
    known = songs[songs["isrc"].notna() & (songs["isrc"] != "")]
    first = (known.assign(unmatched=known["catalog_row"] < 0).sort_values("unmatched", kind="stable")
             .drop_duplicates("isrc").set_index("isrc"))
    for column in ("song_key", "catalog_row", "matched_by"):
        songs.loc[known.index, column] = known["isrc"].map(first[column])
    return songs


def base_key(artist, title):
    """artist + title with every remix / live / feat. / version wording removed."""
    title = str(title).casefold()
    words = (r"(?:feat\w*|ft|remix|mix|edit|live|en vivo|acoustic|ac[uú]stic\w*|version|versi[oó]n"
             r"|remaster\w*|sped up|slowed)(?!\w)")
    bare = re.sub(rf"[(\[][^)\]]*(?<!\w){words}[^)\]]*[)\]]", "", title)
    bare = re.sub(rf"\s-\s.*(?<!\w){words}.*$", "", bare)
    bare = re.sub(r"\s(feat\.?|ft\.|featuring)\s.*$", "", bare)
    return f"{normalize(artist)} :: {normalize(bare) or normalize(title)}"


def likely_duplicates(songs):
    """Groups that look like one song in different versions (different titles, same base title)."""
    one_each = songs.drop_duplicates(["track_id"]).copy()
    one_each["base"] = [base_key(a, t) for a, t in zip(one_each["artist"], one_each["track_name"])]
    one_each["title_lower"] = one_each["track_name"].str.casefold().str.strip()
    groups = one_each.groupby("base")["title_lower"].nunique()
    dupes = one_each[one_each["base"].isin(groups[groups > 1].index)].sort_values(["base", "track_name"])
    counted = dupes.groupby("base")["song_key"].nunique()  # feat./live versions share a key, remixes don't
    dupes["counted_as"] = dupes["base"].map(counted).map(lambda n: "1 song" if n == 1 else f"{n} songs")
    return dupes[["base", "track_name", "artists", "counted_as", "track_id"]]


# ---------------------------------------------------------------- report

def is_mine(songs, top):
    """Which entries are already among my top tracks (by either key or by Spotify ID)."""
    return songs["song_key"].isin(top["keys"]) | songs["track_key"].isin(top["keys"]) | songs["track_id"].isin(top["ids"])


def new_targets(songs, catalog, top):
    """Catalog rows I could newly hide and test on: lastfm_top, in this library, not a top track."""
    unique = songs.drop_duplicates("song_key")
    mine = set(songs.loc[is_mine(songs, top), "song_key"])
    rows = catalog.loc[unique.loc[(unique["catalog_row"] >= 0) & ~unique["song_key"].isin(mine), "catalog_row"]]
    return rows[rows["source"] == "lastfm_top"]


def describe_set(name, songs, catalog, top, catalog_artists):
    """The counts for one group of entries (liked, playlists, or both)."""
    unique = songs.drop_duplicates("song_key")
    mine_keys = set(songs.loc[is_mine(songs, top), "song_key"])

    matched = unique[unique["catalog_row"] >= 0]
    rows = catalog.loc[matched["catalog_row"]]
    new = new_targets(songs, catalog, top)
    by_artist = new["artist"].value_counts()

    missing = unique[unique["catalog_row"] < 0]
    known_artist = missing["artist"].map(normalize).isin(catalog_artists)
    featured = [any(f"{normalize(a)} :: {normalize(t)}" in top["catalog_keys"] for a in names.split(";")[1:])
                for names, t in zip(missing["artists"], missing["track_name"])]

    lines = [f"\n== {name} ==",
             f"unique songs: {len(unique)} (from {len(songs)} entries)",
             f"already in my {len(top['keys'])} top tracks: {len(mine_keys)}",
             f"NEW USABLE TARGETS (in catalog as lastfm_top, not a top track): {len(new)} "
             f"by {len(by_artist)} artists",
             "  top 5 artists: " + (", ".join(f"{a} ({n})" for a, n in by_artist.head(5).items()) or "none"),
             f"in the catalog only as my_history: {(rows['source'] == 'my_history').sum()}",
             f"not in the catalog: {len(missing)}, of which {known_artist.sum()} are by an artist already in it",
             f"  ({sum(featured)} of those not found would match under a featured artist; not counted as matches)"]

    # When was each song first added?
    added = pd.to_datetime(songs["added_at"], errors="coerce", utc=True)
    first = added.where(added.dt.year > 1971).groupby(songs["song_key"]).min().dropna()
    if len(first):
        lines.append(f"added_at: {first.min():%Y-%m-%d} to {first.max():%Y-%m-%d}; by year: "
                     + ", ".join(f"{y}: {n}" for y, n in first.dt.year.value_counts().sort_index().items()))
    undated = len(unique) - len(first)
    if undated:
        lines.append(f"  no usable added_at date: {undated}")
    return lines


def report(exclude):
    songs, playlists, info = build_tables()
    catalog = pd.read_csv(TRACKS_CSV).reset_index(drop=True)
    history = get_listening_history()
    top = {"keys": set(track_keys(history)), "ids": set(history["track_id"].dropna()),
           "catalog_keys": set(catalog["track_key"])}
    catalog_artists = {normalize(a) for a in pd.read_csv(ARTISTS_CSV)["artist"]}

    unknown = set(exclude) - set(playlists["name"])
    if unknown:
        raise SystemExit(f"No playlist named: {', '.join(sorted(unknown))}")
    kept = songs[~((songs["playlist_id"] != "") & songs["source"].isin(exclude))]
    kept = match(kept.reset_index(drop=True), catalog)

    lines = ["Library report"]
    if exclude:
        lines.append(f"Excluded playlists: {', '.join(exclude)}")
    incomplete = playlists[~playlists["complete"]]["name"].tolist()
    if incomplete or not info["listing_done"]:
        lines.append("WARNING: the fetch is not complete, so these counts are too low. Not finished: "
                     + (", ".join(incomplete) or "the playlist list"))
    for name, subset in (("Liked Songs", kept[kept["playlist_id"] == ""]),
                         ("Playlists I own", kept[kept["playlist_id"] != ""]),
                         ("Combined", kept)):
        lines += describe_set(name, subset, catalog, top, catalog_artists)

    dupes = likely_duplicates(kept)
    dupes.to_csv(DUPLICATES_OUT, index=False)
    lines += [f"\n== Likely remix / live / feat. duplicates: {dupes['base'].nunique()} groups "
              f"(all in {DUPLICATES_OUT}) =="]
    for base, group in dupes.groupby("base"):
        lines.append(f"  {' | '.join(group['track_name'])} — {group['artists'].iloc[0].split(';')[0]} "
                     f"[counted as {group['counted_as'].iloc[0]}]")

    lines += ["\n== My playlists ==", f"{'songs':>6} {'new targets':>11}  name"]
    matched = match(songs.reset_index(drop=True), catalog)
    for p in playlists.itertuples():
        if p.playlist_id == "":
            continue
        new = len(new_targets(matched[matched["playlist_id"] == p.playlist_id], catalog, top))
        note = f"  (skipped: {p.skipped})" if p.skipped else ""
        note += "  [excluded]" if p.name in exclude else ""
        lines.append(f"{p.songs:>6} {new:>11}  {p.name}{note}")
    liked = playlists[playlists["playlist_id"] == ""].iloc[0]
    if liked["skipped"]:
        lines.append(f"Liked Songs skipped: {liked['skipped']}")
    lines.append(f"Playlists I don't own, skipped: {info['not_owned']}")

    text = "\n".join(lines)
    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n" + text)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true", help="only report from saved files; no Spotify calls")
    parser.add_argument("--refresh", action="store_true", help="delete saved pages and fetch again")
    parser.add_argument("--exclude", action="append", default=[], help="playlist name to leave out (repeatable)")
    args = parser.parse_args()

    stopped = None
    if not args.report:
        if args.refresh:
            for file in glob.glob(f"{PAGES_DIR}/*.json"):
                os.remove(file)
        try:
            fetch(get_auth())
        except Stop as error:
            stopped = str(error)

    if stopped:
        if os.path.exists(f"{PAGES_DIR}/me.json"):
            build_tables()  # save what arrived to the CSV files
        raise SystemExit(f"\nStopped: {stopped}\nWhat arrived is saved. Run the same command to continue.")
    report(args.exclude)


if __name__ == "__main__":
    main()
