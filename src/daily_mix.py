"""Build the Daily Mixes for the blind test: 20 songs from one taste group, picked by two methods. Plan: notes/DAILY_MIX_PLAN.md

Usage: python src/daily_mix.py build              build the next mix of stage 1, or continue an unfinished one
       python src/daily_mix.py build --stage 2    build the next mix of the optional second stage
       python src/daily_mix.py build --stage 3    one more mix per group, only if mix_results.py asks for it

It refuses until my group check is recorded as passed. It never says which method picked which song: that's only saved
scrambled (see mix_db.py), for the results script to open when every mix is rated.
"""
import argparse
import os
import sys
from collections import Counter
from contextlib import closing
from datetime import date

import numpy as np
import pandas as pd

import blocklist as bl
import evaluate as ev
import evaluate_v2 as v2
import mix_db
import mix_results
import taste_groups as tg
import update_likes
from build_catalog import normalize
from similar_songs import MAX_PER_ARTIST, artist_labels, pick_top
from spotify_ids import LookUp, Miss, SearchStopped

RULES = "2027-01-01"  # version of the mix rules in this file, saved with every mix
LENGTH = 20
OWN, BOTH, NEW = 8, 2, 2  # 8 songs only A picked, 8 only B picked, 2 both picked, 2 by new artists
LISTED = v2.K             # songs kept per liked song before the lists are merged, as in the evaluation
METHODS = {"A": (v2.SCORER, "fusion"), "B": (ev.CAPPED, "position")}
GROUPS = 4                # the stages are planned for 4 groups


# ---------------------------------------------------------------- what's known about every song

def load_songs(groups):
    """The catalog and my library, from the saved files. groups: artist -> group."""
    catalog, history = ev.load_data()
    kept, dropped = v2.load_library(catalog["tracks"])
    return describe_songs(catalog, groups, kept, dropped, history, bl.load_played(), bl.load_removed())


def describe_songs(catalog, groups, kept, dropped, history, played, removed):
    """What a mix needs to know: one row per catalog song, in catalog order, plus the codes of songs I know."""
    tracks = catalog["tracks"]
    label = artist_labels(tracks)
    mine = set(kept["song_key"]) | set(history["track_key"])
    my_artists = {normalize(a) for names in [*kept["artists"], *history["artist"]] for a in names.split(";")}
    blocked = bl.find_blocked(tracks, kept, dropped, history, played, removed)
    songs = pd.DataFrame({
        "track_key": tracks["track_key"], "title": tracks["track_name"], "artist": tracks["artist"],
        "label": label,  # who the song counts as for the limit per artist
        "title_key": bl.title_keys(tracks),  # the same for two versions of one song
        "group": tracks["catalog_artist"].map(groups),
        "liked": tracks["track_key"].isin(mine),
        "blocked": tracks["track_key"].isin(set(blocked["track_key"])),
        "new_artist": ~label.map(normalize).isin(my_artists),  # no song in my library, and not credited on one
        "spotify_id": tracks["spotify_id"], "isrc": tracks["isrc"], "spotify_match": tracks["spotify_match"]})
    return {"catalog": catalog, "songs": songs, "my_codes": bl.known_codes(kept, dropped, history, played, removed)}


# ---------------------------------------------------------------- picking 20 songs

def rankings(catalog, songs, group, shown=()):
    """Each method's ranking of every song this group's mix can use. Returns (A and B: song ids, how many liked songs they used).

    shown: title keys of songs in earlier mixes, so no other version of them can appear either.
    """
    here = songs["group"] == group
    pool = songs[here & ~songs["blocked"] & ~songs["title_key"].isin(shown)].drop_duplicates("title_key")
    fold = {"queries": np.flatnonzero(here & songs["liked"]), "candidates": pool.index.to_numpy()}
    labels = songs["label"].to_numpy()
    methods = ev.make_methods(catalog, with_scorer=True)
    full, without = methods[v2.SCORER], methods[ev.NO_SIGNAL]
    tracks = catalog["tracks"]
    # A song Last.fm was never asked about goes without that signal: building a mix makes no Last.fm calls
    methods[v2.SCORER] = {**full, "order": lambda q, c: (full if ev.has_similar_tracks(tracks.loc[q]) else without)["order"](q, c)}

    ranked = {}
    for m, (name, rule) in METHODS.items():
        lists = v2.query_lists(methods[name], fold, labels, LISTED)
        ranked[m] = v2.merge(methods[name], fold, labels, k=len(pool), limit=None, rule=rule, lists=lists).tolist()
    return ranked, len(fold["queries"])


def choose(ranked, labels, new_artist, a_first):
    """Fill the slots of one mix. Returns ([(song, slot), ...], how many songs are only on A's list, only on B's, and on both).

    Each method's own list is its top 20 with at most 2 per artist. Songs on both lists say nothing about which method is
    better, so the test only counts songs that are on one of them.
    """
    lists = {m: pick_top(ranked[m], labels, LENGTH, MAX_PER_ARTIST) for m in ranked}
    both = [i for i in lists["A"] if i in lists["B"]]
    only = {m: [i for i in lists[m] if i not in both] for m in lists}
    both.sort(key=lambda i: lists["A"].index(i) + lists["B"].index(i))
    mix = []

    def add(options, slot, most):
        """Add up to `most` songs, best first, skipping songs in the mix and artists that already have 2 in it."""
        for i in options:
            if most <= 0:
                return
            if i not in [song for song, _ in mix] and [labels[song] for song, _ in mix].count(labels[i]) < MAX_PER_ARTIST:
                mix.append((i, slot))
                most -= 1

    for turn in range(OWN):
        for m in ("A", "B") if a_first else ("B", "A"):
            add(only[m], m, 1)
        if len(mix) < 2 * (turn + 1):  # one of them has no more songs, so both stop at the same number
            del mix[2 * turn:]
            break
    add(both, "both", LENGTH - NEW - len(mix))
    add([i for i in ranked["A"] if new_artist[i]], "new", NEW)
    add(both, "both", LENGTH - len(mix))  # only if there weren't enough songs by new artists
    return mix, {"A": len(only["A"]), "B": len(only["B"]), "both": len(both)}


def choose_playable(ranked, labels, new_artist, a_first, find, rng):
    """Choose songs and find each one on Spotify. A song that can't be used is replaced by the next one from the same source.

    find(song) returns its Spotify ID and ISRC, or raises Miss. Returns choose()'s two results, the found songs and the missed ones.
    """
    found, missed = {}, {}
    while True:
        left = {m: [i for i in order if i not in missed] for m, order in ranked.items()}
        mix, listed = choose(left, labels, new_artist, a_first)
        slots = {song: slot for song, slot in mix if song not in found}
        if not slots:
            return mix, listed, found, missed
        for song in rng.permutation(sorted(slots)).tolist():  # shuffled, so the order of the searches says nothing
            try:
                found[song] = find(song)
            except Miss as miss:
                missed[song] = {"reason": str(miss), "slot": slots[song]}


# ---------------------------------------------------------------- one mix, from start to saved

def build_mix(db, taste, mix, look_up):
    """Build a started mix and save it. If look_up has to stop, nothing is saved and the mix stays unfinished."""
    catalog, songs = taste["catalog"], taste["songs"]
    earlier = mix_db.get_songs(db)
    shown = {bl.title_key(s["title"], s["artist"]) for s in earlier}
    used = taste["my_codes"] | bl.codes((s["spotify_id"], s["isrc"]) for s in earlier)
    songs = songs.assign(blocked=songs["blocked"] | songs["track_key"].isin(mix_db.missed_songs(db)))
    labels, new_artist = songs["label"].to_numpy(), songs["new_artist"].to_numpy()

    def find(song):
        """Compare what Spotify has with my library and the earlier mixes again: the song may be there under another name."""
        codes = look_up(songs.loc[song])
        if used & bl.codes([codes]):
            raise Miss("I already know it, or it was already shown, under another name")
        used.update(bl.codes([codes]))
        return codes

    # The same seed gives the same mix, so an unfinished one continues exactly where it stopped
    coin, search_order, shuffle = np.random.default_rng([int(n) for n in mix["seed"].split("-")]).spawn(3)
    ranked, liked = rankings(catalog, songs, mix["taste_group"], shown)
    picks, listed, found, missed = choose_playable(ranked, labels, new_artist, bool(coin.integers(2)), find, search_order)
    if not picks:
        raise SystemExit(f"Group {mix['taste_group']} has no songs left for a mix. Nothing was saved.")

    picks = [picks[n] for n in shuffle.permutation(len(picks))]
    place = {m: {song: n for n, song in enumerate(order, start=1)} for m, order in ranked.items()}
    key = songs["track_key"]
    mix_db.finish_mix(
        db, mix["mix_id"], liked,
        songs=[{"track_key": key[i], "title": songs.at[i, "title"], "artist": songs.at[i, "artist"],
                "spotify_id": found[i][0], "isrc": found[i][1]} for i, _ in picks],
        sources={"songs": {key[i]: [slot, place["A"][i], place["B"][i], int(new_artist[i])] for i, slot in picks},
                 "listed": listed, "missed": {key[i]: m["slot"] for i, m in missed.items()}},
        misses={key[i]: m["reason"] for i, m in missed.items()}, day=date.today().isoformat())
    return mix_db.get_mix(db, mix["mix_id"])


def start_mix(db, stage, group):
    if mix_db.is_real(db):
        tg.checked_groups()  # nothing gets into the real database before my group check is passed, whoever calls this
    return mix_db.start_mix(db, stage, group, date.today().isoformat(), RULES)


def next_mix(db, groups, stage):
    """What to build now: (the unfinished mix, its stage, its group), or (None, stage, the group with the fewest mixes)."""
    if os.path.exists(mix_db.result_path(db)):
        raise SystemExit("The blind test is finished and counted, so it gets no more mixes. See: python src/mix_results.py --final")
    mixes = mix_db.get_mixes(db)
    for mix in mixes:
        if mix["status"] == "unfinished":
            return mix, mix["stage"], mix["taste_group"]
    first = [m for m in mixes if m["stage"] == mix_db.STAGE_1]
    if stage == mix_db.STAGE_2 and sum(mix_db.is_rated(db, m) for m in first) < mix_db.MIXES[mix_db.STAGE_1]:
        raise SystemExit("Stage 2 comes after stage 1: build and rate its 4 mixes first.")
    if stage == mix_db.EXTRA and not mix_results.extra_round_needed(db):  # refuses by itself before all 16 mixes are rated
        raise SystemExit("There are enough ratings, so no extra round. See the result: python src/mix_results.py --final")
    done = Counter(m["taste_group"] for m in mixes if m["stage"] == stage)
    planned = mix_db.MIXES.get(stage, len(groups))
    if done.total() >= planned:
        raise SystemExit(f"All {planned} mixes of stage {stage} are built. Rate them with: streamlit run src/rate_app.py"
                         + ("\nAfter that, stage 2 is optional: python src/daily_mix.py build --stage 2" if stage == mix_db.STAGE_1 else ""))
    return None, stage, min(groups, key=lambda g: (done[g], g))


def build(stage=mix_db.STAGE_1):
    state = tg.checked_groups()  # refuses until my group check is recorded as passed
    if len(state["groups"]) != GROUPS:
        raise SystemExit(f"The test is planned for {GROUPS} groups, and there are {len(state['groups'])}. Decide how many mixes each "
                         "stage gets first (notes/DAILY_MIX_PLAN.md, section 5).")
    with closing(mix_db.connect()) as db:
        mix, stage, group = next_mix(db, state["groups"], stage)
        print(update_likes.update())  # raises NotUpdated if it can't: no mix without my latest likes
        ev.block_network()            # no Last.fm calls from here on
        taste = load_songs({r["artist"]: r["group"] for r in state["artists"]})
        mix = mix or start_mix(db, stage, group)
        name = f"Mix {mix['mix_id']} (stage {stage}, group {group}: {state['names'].get(str(group))})"
        print(f"Building {name}...")
        look_up = LookUp()
        try:
            build_mix(db, taste, mix, look_up)
        except SearchStopped as stop:
            raise SystemExit(f"{name} isn't finished: {stop}.\nRun the same command again later. It continues where it stopped.")
        print(f"{name} is ready: {len(mix_db.get_songs(db, mix['mix_id']))} songs, {look_up.made} Spotify searches.\n"
              "Rate it with: streamlit run src/rate_app.py")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build").add_argument("--stage", type=int, choices=[*mix_db.MIXES, mix_db.EXTRA], default=mix_db.STAGE_1)
    build(parser.parse_args().stage)


if __name__ == "__main__":
    main()
