"""Similar Songs: the catalog tracks closest to a given song, each with a short 'why'.

Usage: python src/similar_songs.py "El AK" [--artist "Junior H"] [-k 10]
"""
import argparse
import sys
from difflib import get_close_matches

import numpy as np
import pandas as pd

import lastfm
from artist_similarity import artist_similarity
from build_catalog import normalize
from tags import artist_tags

TRACKS_CSV = "data/catalog/core_tracks.csv"
ARTISTS_CSV = "data/catalog/core_artists.csv"

# Track-level co-listening is the most specific signal; artist similarity covers songs Last.fm has no
# track data for; a little popularity breaks ties between songs by the same artist.
W_TRACK, W_ARTIST, W_POPULAR = 0.5, 0.4, 0.1
MAX_PER_ARTIST = 2
MIN_MATCH_TO_MENTION = 0.10  # a 1% co-listening match is real but too weak to be worth saying


def load_catalog():
    """Everything Similar Songs needs, loaded once (a UI can keep this in memory between requests)."""
    tracks = pd.read_csv(TRACKS_CSV)
    artists = pd.read_csv(ARTISTS_CSV)

    # Track rows can spell an artist a bit differently from the artist table; link them by normalized name
    canonical = {normalize(a): a for a in artists["artist"]}
    tracks["catalog_artist"] = tracks["artist"].map(lambda a: canonical.get(normalize(a), ""))
    # Log scale: 1M vs 100k listeners matters, but shouldn't drown out similarity
    tracks["popularity"] = np.log1p(tracks["listeners"]) / np.log1p(tracks["listeners"].max())

    return {"tracks": tracks, "sims": artist_similarity(artists, verbose=False), "tags": artist_tags(artists)}


def find_track(tracks, title, artist=None):
    """The catalog row for the query song. If several artists have a song with that title, the most listened wins."""
    matches = tracks[tracks["track_name"].map(normalize) == normalize(title)]
    if artist:
        matches = matches[matches["artist"].map(normalize) == normalize(artist)]
    if matches.empty:
        close = get_close_matches(title, tracks["track_name"].tolist(), n=5)
        raise LookupError(f"'{title}' isn't in the catalog. Close titles: {', '.join(close) or 'none'}")
    return matches.sort_values("listeners", ascending=False).iloc[0]


def explain(query, cand, track_match, sims, tags):
    """Turn the scores behind one pick into a short, human sentence."""
    reasons = []
    if track_match >= MIN_MATCH_TO_MENTION:
        reasons.append(f"listeners of this song also play it ({track_match:.0%} match)")

    qa, ca = query["catalog_artist"], cand["catalog_artist"]
    if qa and qa == ca:
        reasons.append(f"also by {cand['artist']}")
    elif qa and ca:
        if sims["lastfm"].at[qa, ca] > 0:
            reasons.append(f"{cand['artist']} fans overlap with {query['artist']} fans")
        shared = [t for t in tags[ca] if t in set(tags[qa])][:3]
        if shared:
            reasons.append("shared tags: " + ", ".join(shared))
    return "; ".join(reasons) or "popular in your catalog"


def score_tracks(catalog, query):
    """Score every catalog track against the query row. Returns (scores, track-level match), both per track.

    Shared with evaluate.py, so the evaluation measures the same scorer the app uses.
    """
    tracks, sims = catalog["tracks"], catalog["sims"]

    # Last.fm's "similar tracks" for the query, lined up against catalog rows (0 where Last.fm has nothing)
    similar = {normalize(a) + " :: " + normalize(t): m
               for a, t, m in lastfm.similar_tracks(query["artist"], query["track_name"])}
    track_match = tracks["track_key"].map(similar).fillna(0.0)

    qa = query["catalog_artist"]
    artist_sim = tracks["catalog_artist"].map(sims["combined"][qa]).fillna(0.0) if qa else 0.0

    scores = W_TRACK * track_match + W_ARTIST * artist_sim + W_POPULAR * tracks["popularity"]
    return scores, track_match


def pick_top(ranked, artists, k, max_per_artist=MAX_PER_ARTIST):
    """Walk down a ranking of track ids, skipping artists that already have max_per_artist picks (None = no cap)."""
    picks, per_artist = [], {}
    for i in ranked:
        who = artists[i]
        if max_per_artist is not None and per_artist.get(who, 0) >= max_per_artist:
            continue
        per_artist[who] = per_artist.get(who, 0) + 1
        picks.append(i)
        if len(picks) == k:
            break
    return picks


def artist_labels(tracks):
    """Who each track counts as for the per-artist cap."""
    return tracks["catalog_artist"].where(tracks["catalog_artist"] != "", tracks["artist"])


def similar_songs(catalog, title, artist=None, k=10):
    """Return (query row, table of the k best picks with score and 'why')."""
    tracks, sims, tags = catalog["tracks"], catalog["sims"], catalog["tags"]
    query = find_track(tracks, title, artist)

    scores, track_match = score_tracks(catalog, query)
    scores[tracks["track_key"] == query["track_key"]] = -1  # never recommend the song itself
    ranked = scores.sort_values(ascending=False, kind="stable").index  # ties keep catalog order

    picks = []
    for i in pick_top(ranked, artist_labels(tracks), k):
        cand = tracks.loc[i]
        picks.append({
            "track_name": cand["track_name"],
            "artist": cand["artist"],
            "score": round(float(scores[i]), 3),
            "on_spotify": pd.notna(cand["spotify_id"]),
            "why": explain(query, cand, track_match[i], sims, tags),
        })
    return query, pd.DataFrame(picks)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("title")
    parser.add_argument("--artist")
    parser.add_argument("-k", type=int, default=10)
    args = parser.parse_args()

    catalog = load_catalog()
    try:
        query, picks = similar_songs(catalog, args.title, args.artist, args.k)
    except LookupError as e:
        raise SystemExit(e)

    print(f"Because you like {query['track_name']} — {query['artist']}:\n")
    for rank, p in enumerate(picks.itertuples(), start=1):
        spotify = "" if p.on_spotify else "  [no Spotify ID yet]"
        print(f"{rank:2}. {p.track_name} — {p.artist}  ({p.score:.2f}){spotify}")
        print(f"    why: {p.why}")


if __name__ == "__main__":
    main()
