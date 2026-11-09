"""Build the core catalog from Last.fm: my artists + artists similar to them, their top tracks, and tags."""
import os
import re
import sys
import unicodedata
from collections import defaultdict

import pandas as pd

import lastfm

sys.stdout.reconfigure(encoding="utf-8")  # so accented names print correctly in the Windows terminal

TOP_TRACKS_CSV = "data/user/top_tracks.csv"
OUT_DIR = "data/catalog"

SIMILAR_PER_SEED = 30   # how many similar artists to ask Last.fm for, per seed artist
MAX_SIMILAR = 150       # how many non-seed artists to keep in the catalog
TRACKS_PER_ARTIST = 25  # top tracks to pull per artist
TAGS_PER_ARTIST = 8
MIN_TAG_WEIGHT = 5      # Last.fm tag weights are 0-100; tiny ones are mostly noise


def normalize(text):
    """Make a matching key: strip accents, lowercase, drop '(feat. ...)' and punctuation.

    'PIÉNSALO (feat. X)' and 'piensalo' both become 'piensalo'.
    """
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold()
    # \b = whole words only, so '(Alive)' and '(Without You)' stay. Remixes also stay: they're different songs.
    text = re.sub(r"[(\[][^)\]]*\b(feat\w*|ft|with|remaster\w*|version|live|en vivo)\b[^)\]]*[)\]]", "", text)
    text = re.sub(r"\s-\s(\d{4}\s)?(remaster\w*|live|en vivo|.*\bversion)\b.*$", "", text)
    text = re.sub(r"[^\w]+", " ", text)
    return " ".join(text.split())


def get_listening_history(user="me"):
    """Where taste comes from. Today: the Spotify top-tracks CSV. Later: Last.fm or a data-export upload."""
    return pd.read_csv(TOP_TRACKS_CSV)


def seed_artists(history):
    """Weight each artist by how often (and how high) they appear in my top-50 lists.

    Rank 1 counts 1.0, rank 50 counts 0.02, summed across the three time ranges.
    """
    weights = defaultdict(float)
    for _, row in history.iterrows():
        weights[row["artist"]] += (51 - row["rank"]) / 50
    return dict(sorted(weights.items(), key=lambda kv: -kv[1]))


def expand_artists(seeds):
    """Score similar artists: sum over seeds of (seed weight x Last.fm match).

    An artist similar to several of my favorites beats one similar to just one.
    """
    scores = defaultdict(float)
    linked_seeds = defaultdict(set)
    seed_keys = {normalize(a) for a in seeds}

    for i, (seed, weight) in enumerate(seeds.items(), start=1):
        print(f"  [{i}/{len(seeds)}] similar to {seed}")
        for name, match in lastfm.similar_artists(seed, limit=SIMILAR_PER_SEED):
            if normalize(name) in seed_keys:
                continue
            scores[name] += weight * match
            linked_seeds[name].add(seed)

    ranked = sorted(scores, key=lambda a: -scores[a])[:MAX_SIMILAR]
    return [(a, scores[a], len(linked_seeds[a])) for a in ranked]


def build_artist_table(seeds, similar):
    rows = [{"artist": a, "is_seed": True, "score": w, "n_seeds_linked": 0} for a, w in seeds.items()]
    rows += [{"artist": a, "is_seed": False, "score": s, "n_seeds_linked": n} for a, s, n in similar]
    artists = pd.DataFrame(rows)

    print(f"\nFetching tags for {len(artists)} artists...")
    artists["tags"] = [
        ";".join(tag for tag, w in lastfm.artist_top_tags(a, limit=TAGS_PER_ARTIST) if w >= MIN_TAG_WEIGHT)
        for a in artists["artist"]
    ]
    return artists


def build_track_table(artists):
    print(f"Fetching top tracks for {len(artists)} artists...")
    rows = []
    for _, artist in artists.iterrows():
        for t in lastfm.artist_top_tracks(artist["artist"], limit=TRACKS_PER_ARTIST):
            rows.append({
                **t,
                "artist_is_seed": artist["is_seed"],
                "artist_score": artist["score"],
                "tags": artist["tags"],
            })
    tracks = pd.DataFrame(rows)

    # Same song can show up twice (e.g. 'Ella' and 'Ella - Live'); keep the most listened version
    tracks["track_key"] = tracks["artist"].map(normalize) + " :: " + tracks["track_name"].map(normalize)
    tracks = (tracks.sort_values("listeners", ascending=False)
                    .drop_duplicates("track_key")
                    .reset_index(drop=True))
    return tracks


def report_coverage(history, tracks, artists):
    """How many of my own top tracks / artists are in the new catalog? (Kaggle got ~2%.)"""
    catalog_keys = set(tracks["track_key"])
    catalog_artists = {normalize(a) for a in artists["artist"]}
    history = history.copy()
    history["track_key"] = history["artist"].map(normalize) + " :: " + history["track_name"].map(normalize)

    print("\nCoverage of my top tracks in the new catalog:")
    for time_range, subset in history.groupby("time_range", sort=False):
        found = subset["track_key"].isin(catalog_keys).sum()
        print(f"  {time_range:12} {found}/{len(subset)} tracks")
    print(f"  artists      {len(catalog_artists & set(history['artist'].map(normalize)))}"
          f"/{history['artist'].nunique()} with tags + similar artists")

    missing = history[~history["track_key"].isin(catalog_keys)].drop_duplicates("track_key").head(8)
    print("\nA few top tracks still missing (not in their artist's Last.fm top tracks):")
    for _, row in missing.iterrows():
        print(f"  - {row['track_name']} — {row['artist']}")


def main():
    history = get_listening_history()
    seeds = seed_artists(history)
    print(f"{len(seeds)} seed artists. Top 5: {', '.join(list(seeds)[:5])}\n")

    print("Finding similar artists...")
    similar = expand_artists(seeds)
    print(f"Kept {len(similar)} similar artists. Top 5: {', '.join(a for a, _, _ in similar[:5])}")

    artists = build_artist_table(seeds, similar)
    tracks = build_track_table(artists)

    os.makedirs(OUT_DIR, exist_ok=True)
    artists.to_csv(f"{OUT_DIR}/core_artists.csv", index=False)
    tracks.to_csv(f"{OUT_DIR}/core_tracks.csv", index=False)
    print(f"\nCatalog: {len(artists)} artists, {len(tracks)} unique tracks "
          f"-> {OUT_DIR}/core_artists.csv, core_tracks.csv")

    report_coverage(history, tracks, artists)


if __name__ == "__main__":
    main()
