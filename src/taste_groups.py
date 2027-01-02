"""Taste groups: every catalog artist in one of 4 groups, one group per Daily Mix. Plan: notes/DAILY_MIX_PLAN.md

Usage: python src/taste_groups.py build                  group the artists and write notes/GROUP_CHECK.md
       python src/taste_groups.py check                  read my answers from that file and record the result
       python src/taste_groups.py move "Some Artist" 2   put an artist in a group by hand; a new build keeps it
       python src/taste_groups.py undo "Some Artist"     forget that move

Offline. Groups are provisional until my check is recorded as passed, and no real mix can be built before that.
The saved file holds the script's answers to the check, so none of these commands print them before I've answered.
"""
import argparse
import itertools
import os
import re
import sys
from datetime import date

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import SpectralClustering

import evaluate as ev
from build_catalog import normalize
from evaluate_v2 import load_library
from fetch_library import load_json, save_json

GROUPS_JSON = "data/user/taste_groups.json"  # personal data: gitignored
MOVES_CSV = "data/user/group_moves.csv"
CHECK_MD = "notes/GROUP_CHECK.md"            # my notes: local only
PLAN_MD = "notes/DAILY_MIX_PLAN.md"

N_GROUPS = 4
TOP_SHOWN = 10        # artists per group I see when I name it
ASKED = 10            # borderline artists I place myself
NEEDED = 8            # how many of those must match the script
MIN_SONGS_ASKED = 3   # only ask about artists I have a few songs by, so I know them
CANT_NAME, DONT_KNOW = "none", "?"


class GroupCheckNeeded(SystemExit):
    """Real mixes wait for my group check."""


# ---------------------------------------------------------------- clustering

def closeness(similarity, labels, n_groups):
    """Each row artist's average similarity to the members of each group, leaving the artist itself out.

    similarity: rows = any artists, columns = the grouped artists. If it's square, rows and columns are the same artists.
    """
    member = (labels[:, None] == np.arange(n_groups)).astype(float)
    total, count = similarity @ member, np.tile(member.sum(axis=0), (len(similarity), 1))
    if len(similarity) == len(labels):
        total, count = total - np.diag(similarity)[:, None] * member, count - member
    return total / np.maximum(count, 1)


def cluster(similarity, n_groups):
    """Spectral clustering on the artist x artist table, then move artists that are closer on average to another group."""
    labels = SpectralClustering(n_clusters=n_groups, affinity="precomputed", assign_labels="cluster_qr",
                                random_state=0).fit_predict(similarity)
    close = closeness(similarity, labels, n_groups)
    own = close[np.arange(len(labels)), labels]
    return np.where(close.max(axis=1) > own, close.argmax(axis=1), labels)


def number_groups(labels, artists, songs, previous=None):
    """cluster label -> group number. 1 is the group with the most songs in my library.

    A new build keeps the old numbers, because my moves and the saved mixes refer to them: each group gets the
    number of the old group it shares the most artists with.
    """
    members = {c: [a for a, label in zip(artists, labels) if label == c] for c in set(labels.tolist())}
    clusters = sorted(members, key=lambda c: (-sum(songs.get(a, 0) for a in members[c]), members[c]))
    number = {}
    if previous:
        old = sorted(set(previous.values()))
        shared = np.array([[sum(previous.get(a) == g for a in members[c]) for g in old] for c in clusters])
        number = {clusters[i]: old[j] for i, j in zip(*linear_sum_assignment(-shared))}
    free = (n for n in itertools.count(1) if n not in number.values())
    return {c: number[c] if c in number else next(free) for c in clusters}


def make_groups(similarity, songs, liked, moves=None, previous=None, n_groups=N_GROUPS):
    """One row per catalog artist: the script's group, and the final group after my moves.

    similarity: artist x artist table. songs: artist -> songs in my library. liked: the artists to cluster.
    Everyone else joins the group they're closest to.
    """
    liked = sorted(liked)
    others = sorted(set(similarity.index) - set(liked))
    table = similarity.loc[liked, liked].to_numpy()
    labels = cluster(table, n_groups)
    number = number_groups(labels, liked, songs, previous)

    # How clearly each liked artist belongs: own group's closeness minus the next best group's
    close = closeness(table, labels, n_groups)
    own = close[np.arange(len(liked)), labels]
    close[np.arange(len(liked)), labels] = -np.inf
    margin = own - close.max(axis=1)

    script = dict(zip(liked, (number[c] for c in labels.tolist())))
    if others:
        nearest = closeness(similarity.loc[others, liked].to_numpy(), labels, n_groups).argmax(axis=1)
        script.update(zip(others, (number[c] for c in nearest.tolist())))
    margins = dict(zip(liked, margin))
    numbers, moves = set(number.values()), moves or {}
    return [{"artist": a, "group": moves[a] if moves.get(a) in numbers else script[a], "script_group": script[a],
             "liked": a in margins, "library_songs": int(songs.get(a, 0)),
             "margin": round(float(margins[a]), 4) if a in margins else None} for a in similarity.index]


# ---------------------------------------------------------------- my library and my moves

def my_artists(catalog, history, kept):
    """(songs in my library per catalog artist, the catalog artists I've liked)."""
    names = {normalize(a): a for a in catalog["sims"]["combined"].index}
    unique = kept.drop_duplicates("song_key")
    songs = unique["artist"].map(lambda a: names.get(normalize(a))).value_counts().to_dict()
    tracks = catalog["tracks"]
    mine = tracks["track_key"].isin(set(kept["song_key"]) | set(history["track_key"]))
    return songs, set(songs) | set(tracks.loc[mine, "catalog_artist"]) - {""}


def load_moves():
    if not os.path.exists(MOVES_CSV):
        return {}
    moves = pd.read_csv(MOVES_CSV)
    return dict(zip(moves["artist"], moves["group"].astype(int)))


def save_moves(moves):
    os.makedirs(os.path.dirname(MOVES_CSV), exist_ok=True)
    pd.DataFrame(sorted(moves.items()), columns=["artist", "group"]).to_csv(MOVES_CSV, index=False)


def load_state():
    return load_json(GROUPS_JSON) if os.path.exists(GROUPS_JSON) else None


def checked_groups():
    """The saved groups, for building real mixes. Refuses until my check is recorded as passed."""
    state = load_state()
    if state is None:
        raise GroupCheckNeeded("There are no groups yet. Run: python src/taste_groups.py build")
    if state["status"] != "passed":
        raise GroupCheckNeeded(f"The groups are {state['status']}, so no real mix can be built. Fill in {CHECK_MD}, "
                               "then run: python src/taste_groups.py check")
    return state


# ---------------------------------------------------------------- the check file

def top_artists(rows, group):
    """A group's artists with the most songs in my library."""
    members = [r for r in rows if r["group"] == group and r["liked"]]
    return [r["artist"] for r in sorted(members, key=lambda r: (-r["library_songs"], r["artist"]))[:TOP_SHOWN]]


def borderline(rows, moves, plan_text=""):
    """The artists I place myself: closest to the edge between two groups, and not given away anywhere."""
    shown = {a for group in {r["group"] for r in rows} for a in top_artists(rows, group)}
    plan = re.sub(r"[()\[\]]", " ", plan_text)
    plan = f" {normalize(plan)} "
    able = [r for r in rows if r["liked"] and r["library_songs"] >= MIN_SONGS_ASKED and r["artist"] not in shown
            and r["artist"] not in moves and f" {normalize(r['artist'])} " not in plan]
    picked = sorted(able, key=lambda r: (r["margin"], r["artist"]))[:ASKED]
    return sorted((r["artist"] for r in picked), key=normalize)  # alphabetical, so the order says nothing


def check_text(rows, asked):
    """notes/GROUP_CHECK.md. It must not contain the script's answers."""
    groups = sorted({r["group"] for r in rows})
    choices = ", ".join(map(str, groups[:-1])) + f" or {groups[-1]}"
    lines = ["# Group check", "",
             "**Status: waiting for your answers.** The groups are provisional, and no real mix can be built until this check is recorded as passed.", "",
             "1. Fill in both parts below and save the file.",
             "2. Run `python src/taste_groups.py check`. It shows what it read before it records anything.", "",
             f"Don't open `{GROUPS_JSON}` before that: it holds the script's answers.", "",
             "## Part 1: name each group",
             f"Each group's {TOP_SHOWN} artists with the most songs in your library. Write a name after the colon. "
             f"If you can't name a group, write `{CANT_NAME}`: that fails the check, and we try 3 and 6 groups.", ""]
    for g in groups:
        lines += [f"**Group {g}:** {', '.join(top_artists(rows, g))}", "", f"Name of group {g}:", ""]
    lines += ["## Part 2: place these artists",
              f"They're close to the edge between two groups, listed alphabetically. Write {choices} next to each, going by your own ear. "
              f"At least {NEEDED} of {len(asked)} must match the script. If you don't know an artist, write `{DONT_KNOW}`; it counts as no match.", "",
              f"| Artist | Group ({groups[0]}-{groups[-1]}) |", "|---|---|"]
    lines += [f"| {a} | |" for a in asked]
    return "\n".join(lines) + "\n"


def typed(text):
    """Whatever is written in the blanks: (group -> name, artist -> answer)."""
    return ({int(g): name.strip() for g, name in re.findall(r"^Name of group (\d+):[ \t]*(.*)$", text, re.M)},
            {a.strip(): answer.strip() for a, answer in re.findall(r"^\|([^|\n]+)\|([^|\n]*)\|[ \t]*$", text, re.M)})


def has_answers(text, asked):
    written, cells = typed(text)
    return any(written.values()) or any(cells.get(a) for a in asked)


def read_answers(text, groups, asked):
    """My answers. Returns (group -> name or None, artist -> group or None, what's missing or unclear)."""
    written, cells = typed(text)
    names, placed, problems = {}, {}, []
    for g in groups:
        if not written.get(g):
            problems.append(f"group {g} has no name yet")
        names[g] = None if written.get(g, "").casefold() == CANT_NAME else written.get(g)
    by_name = {normalize(n): g for g, n in names.items() if n}  # "rap" works as well as "2"
    if len(by_name) < sum(1 for n in names.values() if n):
        problems.append("two groups have the same name")
    for artist in asked:
        answer = cells.get(artist, "")
        group = int(answer) if answer.isdecimal() else by_name.get(normalize(answer))
        if answer == DONT_KNOW:
            placed[artist] = None
        elif group in groups:
            placed[artist] = group
        else:
            problems.append(f"'{artist}' needs a group number" + (f" (it says '{answer}')" if answer else ""))
    return names, placed, problems


def grade(rows, names, placed):
    """Compare my placements with the script's own groups (before my moves)."""
    script = {r["artist"]: r["script_group"] for r in rows}
    agreed = sum(placed[a] == script[a] for a in placed)
    return {"date": date.today().isoformat(), "names": names, "placed": placed, "agreed": agreed, "of": len(placed),
            "passed": all(names.values()) and agreed >= NEEDED}


# ---------------------------------------------------------------- commands

def save_groups(rows, moves, plan_text=""):
    """Save new groups and write the check file. My passed check stays valid if no liked artist changed group."""
    old = load_state()
    groups = sorted({r["group"] for r in rows} | {r["script_group"] for r in rows})
    if old and old["status"] == "provisional" and os.path.exists(CHECK_MD):
        with open(CHECK_MD, encoding="utf-8") as f:
            if has_answers(f.read(), old["asked"]):
                raise SystemExit(f"{CHECK_MD} already has answers in it, and a new build would erase them. Nothing was changed. "
                                 "Run 'check' to record them, or delete that file to start over.")

    now = {r["artist"]: r["script_group"] for r in rows}
    same = old is not None and all(now.get(r["artist"]) == r["script_group"] for r in old["artists"] if r["liked"])
    state = {"status": old["status"] if same else "provisional", "built": date.today().isoformat(), "groups": groups,
             "names": old["names"] if same else {}, "checks": old["checks"] if old else [],
             "asked": old["asked"] if same else borderline(rows, moves, plan_text), "artists": rows}
    save_json(GROUPS_JSON, state)
    if state["status"] == "provisional":
        os.makedirs(os.path.dirname(CHECK_MD), exist_ok=True)
        with open(CHECK_MD, "w", encoding="utf-8", newline="\n") as f:
            f.write(check_text(rows, state["asked"]))
    return state


def build(n_groups):
    ev.block_network()
    catalog, history = ev.load_data()
    kept, _ = load_library(catalog["tracks"])
    songs, liked = my_artists(catalog, history, kept)
    old, moves = load_state(), load_moves()
    previous = {r["artist"]: r["script_group"] for r in old["artists"]} if old else None
    rows = make_groups(catalog["sims"]["combined"], songs, liked, moves, previous, n_groups)
    plan_text = open(PLAN_MD, encoding="utf-8").read() if os.path.exists(PLAN_MD) else ""
    state = save_groups(rows, moves, plan_text)

    print(f"Saved {len(state['groups'])} groups ({state['status']}) to {GROUPS_JSON}:")
    for g in state["groups"]:
        members = [r for r in rows if r["group"] == g]
        print(f"  group {g}: {sum(r['liked'] for r in members)} artists I've liked, {sum(r['library_songs'] for r in members)} "
              f"library songs, {sum(not r['liked'] for r in members)} other artists")
    lost = [a for a, g in moves.items() if g not in state["groups"]]
    if lost:
        print(f"These moves point to a group that no longer exists, so they weren't used: {', '.join(lost)}")
    if state["status"] == "provisional":
        print(f"Next: fill in {CHECK_MD}, then run: python src/taste_groups.py check")
    else:
        print("No liked artist changed group, so your earlier check still counts.")


def check(ask=input):
    """Record my answers, once. They're shown back first, because the script's answers appear right after."""
    state = load_state()
    if state is None:
        raise SystemExit("There are no groups yet. Run: python src/taste_groups.py build")
    if state["status"] != "provisional":
        raise SystemExit(f"Your check of these groups is already recorded: {state['status']}. Nothing was changed.")
    with open(CHECK_MD, encoding="utf-8") as f:
        text = f.read()
    names, placed, problems = read_answers(text, state["groups"], state["asked"])
    if problems:
        raise SystemExit(f"Nothing was recorded. {CHECK_MD} isn't finished:\n  " + "\n  ".join(problems))

    print("Your answers:")
    for g, name in names.items():
        print(f"  group {g} = {name or 'could not be named'}")
    for artist, g in placed.items():
        print(f"  {artist}: {'I do not know them' if g is None else f'group {g} ({names[g]})'}")
    if ask("Record these? They can't be changed afterwards. (yes/no) ").strip().casefold() not in ("y", "yes", "si", "sí"):
        raise SystemExit(f"Nothing was recorded. Change {CHECK_MD} and run this again.")

    result = grade(state["artists"], names, placed)
    state["status"] = "passed" if result["passed"] else "failed"
    state["names"] = {str(g): name for g, name in names.items()}
    state["checks"].append({**result, "names": state["names"]})
    save_json(GROUPS_JSON, state)
    with open(CHECK_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write(re.sub(r"^\*\*Status:.*$", f"**Status: {state['status']} on {result['date']}** "
                       f"({result['agreed']} of {result['of']} artists placed like the script).", text, count=1, flags=re.M))

    print(f"\n{result['agreed']} of {result['of']} match the script ({NEEDED} needed). "
          f"{'All groups have a name.' if all(names.values()) else 'Not every group could be named.'}")
    script = {r["artist"]: r["script_group"] for r in state["artists"]}
    for artist, g in placed.items():
        if g is not None and g != script[artist]:
            print(f"  {artist}: you said {g}, the script said {script[artist]}. "
                  f"To use yours: python src/taste_groups.py move \"{artist}\" {g}")
    if result["passed"]:
        print("PASSED. Real mixes can be built now: python src/daily_mix.py build")
    else:
        print("NOT PASSED, so no real mix can be built. Next, try 3 and 6 groups: python src/taste_groups.py build --groups 3")


def move(artist, group):
    """Put one artist in a group by hand (group None = undo). Saved on its own, so a new build keeps it."""
    state = load_state()
    if state is None:
        raise SystemExit("There are no groups yet. Run: python src/taste_groups.py build")
    row = next((r for r in state["artists"] if normalize(r["artist"]) == normalize(artist)), None)
    if row is None:
        raise SystemExit(f"'{artist}' isn't in the catalog.")
    if group is not None and group not in state["groups"]:
        raise SystemExit(f"There is no group {group}. Groups: {', '.join(map(str, state['groups']))}")
    moves = load_moves()
    moves.pop(row["artist"], None)
    if group is not None:
        moves[row["artist"]] = group
    save_moves(moves)
    row["group"] = row["script_group"] if group is None else group
    save_json(GROUPS_JSON, state)
    print(f"{row['artist']}: " + ("your move is undone" if group is None else f"moved to group {group}") + ". A new build keeps this.")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build").add_argument("--groups", type=int, choices=(3, 4, 6), default=N_GROUPS)
    commands.add_parser("check")
    for name in ("move", "undo"):
        commands.add_parser(name).add_argument("artist")
    commands.choices["move"].add_argument("group", type=int)
    args = parser.parse_args()

    if args.command == "build":
        build(args.groups)
    elif args.command == "check":
        check()
    else:
        move(args.artist, args.group if args.command == "move" else None)


if __name__ == "__main__":
    main()
