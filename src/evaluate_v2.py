"""Offline evaluation V2 of Similar Songs, on my library. Plan and rules: notes/EVAL_PLAN_V2.md

Usage: python src/evaluate_v2.py check            run every check, show no results (--only dev/folds/merging: one part)
       python src/evaluate_v2.py dev              development run: likes before 2025 predict 2025 likes
       python src/evaluate_v2.py folds            4 random folds over likes before 2026 (supporting evidence)
       python src/evaluate_v2.py merging          V2.1: compare ways to merge the queries' lists, on folds and dev
       python src/evaluate_v2.py test --final     the date test: likes before 2026 predict 2026 likes. Runs ONCE.

Offline. The methods, ranking and artist draws come from evaluate.py, so V2 measures the same scorer.
What's new: more hidden songs, a split by date, K = 200, and limits on songs per artist.
"""
import argparse
import hashlib
import os
import sys

import numpy as np
import pandas as pd

import evaluate as ev
import fetch_library as lib
from artist_similarity import W_LASTFM, W_TAGS
from build_catalog import normalize, track_keys
from similar_songs import W_ARTIST, W_POPULAR, W_TRACK, artist_labels, pick_top

SPLIT_CSV = "data/user/eval_split_v2.csv"      # personal data: both files live in a gitignored folder
RESULT_TXT = "data/user/test_result_v2.txt"
EXCLUDED_PLAYLISTS = ("Hello World Friday Section Spotify Playlist", "Devious Claremont Site")

# Fixed on 2027-01-01, before anything was scored. Don't change these after seeing results.
SEED = 2027
DEV_START, TEST_START = (pd.Timestamp(day, tz="UTC") for day in ("2025-01-01", "2026-01-01"))
N_FOLDS = 4
K = 200
TOP = 50                 # for precision@50
HIDDEN_PER_ARTIST = 3
LISTED_PER_ARTIST = 4    # in the merged top 200, for every method
FINAL_WEIGHTS = (0.5, 0.4, 0.1, 0.6, 0.4)

# V2.1, fixed on 2027-01-01 after seeing the dev and fold results, with the date test unseen.
# Ways to merge all queries' lists into one. The first one a method can use is its current rule.
RULES = {"score": "best score", "position": "best position", "fusion": "rank fusion", "top3": "mean of top 3"}
NEEDS_SCORE = {"score", "top3"}
FUSION_CONSTANT = 60

SCORER = f"Similar Songs {W_TRACK}/{W_ARTIST}/{W_POPULAR}"
DECIDING = (ev.NO_SIGNAL, ev.CAPPED)
REFERENCE = ("Most popular", "Random")  # Similar Songs must also find more songs than these

FOLD_ROLES = [f"fold{n}" for n in range(1, N_FOLDS + 1)]
PLANNED = {"dev": {"query": 535, "hidden": 168}, "test": {"query": 817, "hidden": 163, "candidate": 3906}}
V1_FOLD_FOUND = (10, 2, 3)  # songs V1 found on its 4 folds: Similar Songs, no track signal, same artist capped
V2_FOUND = {"folds": (207, 188, 255, 255, 70), "dev": (55, 53, 59, 60, 18)}  # with the current rules, in table order


# ---------------------------------------------------------------- my library -> one role per catalog song

def load_library(tracks):
    """Liked Songs + the playlists I kept, matched to catalog rows. Returns (kept songs, left-out songs)."""
    songs = pd.read_csv(lib.TRACKS_OUT, keep_default_na=False)
    gone = set(EXCLUDED_PLAYLISTS) - set(songs["source"])
    if gone:
        raise SystemExit(f"These playlists should be left out but aren't in {lib.TRACKS_OUT}: {gone}")
    left_out = (songs["playlist_id"] != "") & songs["source"].isin(EXCLUDED_PLAYLISTS)
    kept, dropped = (lib.match(part.reset_index(drop=True), tracks) for part in (songs[~left_out], songs[left_out]))
    kept["added"] = pd.to_datetime(kept["added_at"], errors="coerce", utc=True)
    return kept, dropped


def ambiguous_keys(tracks, kept, dropped, mine):
    """Catalog songs that are neither clearly liked nor clearly not, so they're left out of everything."""
    others = tracks[~tracks["track_key"].isin(mine)]
    liked_rows = tracks[tracks["track_key"].isin(mine)]
    bases = ({lib.base_key(a, t) for a, t in zip(kept["artist"], kept["track_name"])}
             | {lib.base_key(a, t) for a, t in zip(liked_rows["artist"], liked_rows["track_name"])})
    other_version = {k for k, a, t in zip(others["track_key"], others["artist"], others["track_name"])
                     if lib.base_key(a, t) in bases}
    other_credit = {f"{normalize(a)} :: {normalize(t)}"
                    for names, t in zip(kept["artists"], kept["track_name"]) for a in names.split(";")}
    return (other_version | other_credit | set(dropped["song_key"])) & set(others["track_key"])


def draw_hidden(rows, rng):
    """Shuffle the songs, then keep the first 3 per artist. Returns their track keys."""
    order = rows.set_index("track_key").loc[rng.permutation(sorted(rows["track_key"]))]
    return set(order.groupby("artist").head(HIDDEN_PER_ARTIST).index)


def make_split(tracks, history):
    """One row per catalog song: when I liked it, and its role in each run."""
    kept, dropped = load_library(tracks)
    top = {"keys": set(history["track_key"]), "ids": set(history["track_id"].dropna())}
    target_keys = set(lib.new_targets(kept, tracks, {**top, "catalog_keys": set(tracks["track_key"])})["track_key"])
    liked_on = kept.groupby("song_key")["added"].min()  # the earliest date, if it's in several lists
    liked_songs = set(kept.loc[kept["playlist_id"] == "", "song_key"])
    mine = (set(kept["song_key"]) | top["keys"]) & set(tracks["track_key"])

    split = pd.DataFrame({"track_key": tracks["track_key"], "artist": artist_labels(tracks),
                          "liked_on": tracks["track_key"].map(liked_on)})
    split["mine"] = split["track_key"].isin(mine)
    split["target"] = split["track_key"].isin(target_keys)
    split["playlist_only"] = split["track_key"].isin(set(kept["song_key"]) - liked_songs)
    ambiguous = split["track_key"].isin(ambiguous_keys(tracks, kept, dropped, mine))
    blank = np.where(split["mine"] | ambiguous | (tracks["source"] == "my_history"), "excluded", "candidate")

    # Split by date: everything liked before `start` is a query, targets liked in the period can be hidden
    for run, start, end in (("dev", DEV_START, TEST_START), ("test", TEST_START, None)):
        period = split["target"] & (split["liked_on"] >= start)
        if end is not None:
            period &= split["liked_on"] < end
        hidden = draw_hidden(split[period], np.random.default_rng(SEED))
        split[run] = np.select([split["mine"] & (split["liked_on"] < start), split["track_key"].isin(hidden)],
                               ["query", "hidden"], blank)

    # Random folds: songs by one artist liked on one day are one group, and a group stays together
    rng = np.random.default_rng(SEED)
    old = split["mine"] & (split["liked_on"] < TEST_START)
    group = split["artist"] + " | " + split["liked_on"].dt.strftime("%Y-%m-%d")
    groups = rng.permutation(sorted(set(group[old & split["target"]])))
    fold_of = group.where(old).map({g: n % N_FOLDS for n, g in enumerate(groups)})
    for n, run in enumerate(FOLD_ROLES):
        hidden = draw_hidden(split[split["target"] & (fold_of == n)], rng)
        # A group's other songs (over the limit, or not targets) sit this fold out
        split[run] = np.select([split["track_key"].isin(hidden), old & (fold_of != n)], ["hidden", "query"], blank)
    return split


def load_split(tracks, history):
    """Read the saved split, or create it on the first run. The saved file always wins."""
    if not os.path.exists(SPLIT_CSV):
        make_split(tracks, history).to_csv(SPLIT_CSV, index=False)
        print(f"Created {SPLIT_CSV}")
    split = pd.read_csv(SPLIT_CSV, keep_default_na=False)
    split["liked_on"] = pd.to_datetime(split["liked_on"], errors="coerce", utc=True, format="ISO8601")
    if set(split["track_key"]) != set(tracks["track_key"]) or len(split) != len(tracks):
        raise SystemExit(f"The catalog no longer matches {SPLIT_CSV}. Don't re-draw the test set; find out what changed.")
    # Row positions in `tracks` are the song ids everywhere below
    return split.set_index("track_key").loc[tracks["track_key"]].reset_index()


def split_fingerprint():
    with open(SPLIT_CSV, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def make_fold(split, run):
    """Song ids per role, in the shape evaluate.py uses."""
    role = split[run].to_numpy()
    return {"held": np.flatnonzero(role == "hidden"), "queries": np.flatnonzero(role == "query"),
            "candidates": np.flatnonzero((role == "candidate") | (role == "hidden"))}


# ---------------------------------------------------------------- merged lists

def rules_for(method):
    """The merge rules a method can use, current one first. Methods without a score can't use score rules."""
    return [rule for rule in RULES if method["score"] or rule not in NEEDS_SCORE]


def query_lists(method, fold, labels, k=K):
    """Each query's own top k, with the method's own limit per artist."""
    return [pick_top(method["order"](q, fold["candidates"]), labels, k, method["cap"]) for q in fold["queries"]]


def merge(method, fold, labels, k=K, limit=LISTED_PER_ARTIST, rule=None, lists=None):
    """One list for the whole fold: score each song over all queries, then keep at most `limit` per artist.

    rule: a key of RULES (default: the method's current rule). lists: query_lists(), if already worked out.
    Rounding makes songs with equal sums tie exactly, so that listeners really break the tie.
    """
    rule = rule or rules_for(method)[0]
    if rule in NEEDS_SCORE:
        scores = np.array([method["score"](q) for q in fold["queries"]])
        if rule == "score":
            merged = scores.max(axis=0)
        else:  # with fewer than 3 queries, the missing scores count as 0
            merged = np.round(np.partition(scores, -min(3, len(scores)), axis=0)[-3:].sum(axis=0) / 3, 12)
    else:
        lists = query_lists(method, fold, labels, k) if lists is None else lists
        merged = np.full(len(labels), -np.inf if rule == "position" else 0.0)
        for picks in lists:
            if rule == "position":
                merged[picks] = np.maximum(merged[picks], -np.arange(len(picks)))
            else:
                merged[picks] += 1 / (FUSION_CONSTANT + 1 + np.arange(len(picks)))  # the first song has rank 1
        merged = np.round(merged, 12)
    return np.array(pick_top(ev.rank(merged, fold["candidates"]), labels, k, limit))


def run_random(folds, labels, with_tops=True):
    """20 random lists per fold; results are averaged over them."""
    rngs = [np.random.default_rng([SEED, seed]) for seed in range(ev.RANDOM_SEEDS)]
    return {
        "merged": [[np.array(pick_top(rng.permutation(f["candidates"]), labels, K, LISTED_PER_ARTIST)) for rng in rngs]
                   for f in folds],
        "tops": [[rngs[0].choice(f["candidates"], ev.K, replace=False) for _ in f["queries"]] if with_tops else []
                 for f in folds]}


def run_methods(catalog, folds, rules=None, with_tops=True):
    """name -> {"merged": [[list, ...] per fold], "tops": [[top 10 per query] per fold]}.

    rules: method name -> merge rule (default: every method's current rule).
    Every method has one merged list per fold, except Random, which has 20.
    """
    labels = artist_labels(catalog["tracks"]).to_numpy()
    runs = {}
    for name, method in ev.make_methods(catalog, with_scorer=True).items():
        runs[name] = {
            "merged": [[merge(method, f, labels, rule=(rules or {}).get(name))] for f in folds],
            "tops": [query_lists(method, f, labels, ev.K) if with_tops else [] for f in folds]}
    runs["Random"] = run_random(folds, labels, with_tops)
    return runs


def run_rules(catalog, folds):
    """(method, rule) -> run, for every merge rule each method can use. Random has nothing to merge."""
    labels = artist_labels(catalog["tracks"]).to_numpy()
    runs = {}
    for name, method in ev.make_methods(catalog, with_scorer=True).items():
        lists = [query_lists(method, f, labels) for f in folds]
        for rule in rules_for(method):
            runs[name, rule] = {"merged": [[merge(method, f, labels, rule=rule, lists=ls)] for f, ls in zip(folds, lists)],
                                "tops": [[] for _ in folds]}
    runs["Random", None] = run_random(folds, labels, with_tops=False)
    return runs


# ---------------------------------------------------------------- metrics

def count_found(lists, songs, k=K):
    """How many of `songs` are in the top k. Averaged when there are several lists (Random)."""
    return float(np.mean([np.isin(songs, one[:k]).sum() for one in lists]))


def total_found(run, folds):
    return sum(count_found(ls, f["held"]) for ls, f in zip(run["merged"], folds))


def summarize(run, folds, labels, log_listeners):
    """The table row for one method. Folds are added up: songs found / songs hidden."""
    lists = run["merged"]
    found = total_found(run, folds)
    hidden = sum(len(f["held"]) for f in folds)
    row = {"found": found, "hidden": hidden, "recall": found / hidden if hidden else 0.0,
           "precision": sum(count_found(ls, f["held"], TOP) for ls, f in zip(lists, folds)) / (TOP * len(folds)),
           "artists": np.mean([len(set(labels[one])) for ls in lists for one in ls]),
           "popularity": np.mean([log_listeners[one].mean() for ls in lists for one in ls])}
    tops = [(top, f["held"]) for per_query, f in zip(run["tops"], folds) for top in per_query]
    row["per_query"] = np.mean([np.isin(top, held).mean() for top, held in tops]) if tops else np.nan
    return row


def bootstrap(tracks, folds, mine, theirs):
    """Paired bootstrap of recall@200, mine minus theirs, resampling hidden songs' artists.

    One draw of artists covers all folds, and both methods are scored on it. Returns
    (difference, 2.5th percentile, 97.5th percentile, songs only mine found, songs only theirs found).
    """
    weights, _ = ev.artist_draws(tracks, folds)
    gains = [np.isin(f["held"], a[0]).astype(int) - np.isin(f["held"], b[0])
             for f, a, b in zip(folds, mine["merged"], theirs["merged"])]
    resampled = sum(w @ g for w, g in zip(weights, gains)) / sum(w.sum(axis=1) for w in weights)
    gain = np.concatenate(gains)
    return (gain.mean(), *np.percentile(resampled, [2.5, 97.5]), int((gain > 0).sum()), int((gain < 0).sum()))


def slices(tracks, split, folds):
    """Groups of hidden songs to report separately: label -> [song ids per fold]."""
    artist, listeners = split["artist"].to_numpy(), tracks["listeners"].to_numpy()
    groups = {}

    def add(label, n, ids):
        groups.setdefault(label, [np.array([], dtype=int)] * len(folds))[n] = ids

    for n, f in enumerate(folds):
        held = f["held"]
        known = np.isin(artist[held], artist[f["queries"]])
        popular = listeners[held] > np.median(listeners[held])
        left = pd.Series(artist[f["candidates"]]).value_counts()
        mostly_hidden = (pd.Series(artist[held]).value_counts() / left).reindex(artist[held]).to_numpy() >= 0.5
        add("artist already in my queries", n, held[known])
        add("artist new to my queries", n, held[~known])
        add("more popular half", n, held[popular])
        add("less popular half", n, held[~popular])
        add("artist mostly hidden (50%+)", n, held[mostly_hidden])
        add("only in a playlist, not liked", n, held[split["playlist_only"].to_numpy()[held]])
    return groups


# ---------------------------------------------------------------- report

def table(runs, folds, labels, log_listeners):
    lines = [f"{'method':38} {'found':>12} {'recall@200':>10} {'prec@50':>8} {'artists':>8} {'prec@10':>8} {'log list.':>9}"]
    for name, run in runs.items():
        r = summarize(run, folds, labels, log_listeners)
        found = f"{r['found']:.1f}" if len(run["merged"][0]) > 1 else f"{r['found']:.0f}"
        per_query = "-" if np.isnan(r["per_query"]) else f"{r['per_query']:.1%}"
        lines.append(f"{name:38} {found + ' of ' + str(r['hidden']):>12} {r['recall']:>10.1%} {r['precision']:>8.1%} "
                     f"{r['artists']:>8.0f} {per_query:>8} {r['popularity']:>9.2f}")
    return lines


def intervals(tracks, runs, folds):
    n_artists = len({tracks.at[i, "catalog_artist"] for f in folds for i in f["held"]})
    lines = [f"recall@200, {SCORER} minus (paired bootstrap, {ev.RESAMPLES} resamples of {n_artists} artists):"]
    for other in DECIDING:
        diff, low, high, ours, theirs = bootstrap(tracks, folds, runs[SCORER], runs[other])
        lines.append(f"  {other:38} {diff * 100:+5.1f} points  [95%: {low * 100:+.1f} to {high * 100:+.1f}]"
                     f"  found only by us {ours}, only by it {theirs}")
    return lines


def slice_table(tracks, split, runs, folds):
    names = (SCORER, *DECIDING, *REFERENCE)
    lines = [f"{'songs found by group':32} {'hidden':>6} " + " ".join(
        f"{short:>12}" for short in ("similar", "no signal", "same artist", "popular", "random"))]
    for label, ids in slices(tracks, split, folds).items():
        total = sum(len(i) for i in ids)
        if total:
            cells = [sum(count_found(ls, i) for ls, i in zip(runs[name]["merged"], ids)) for name in names]
            lines.append(f"{label:32} {total:>6} " + " ".join(f"{c:>12.4g}" for c in cells))
    artist = split["artist"].to_numpy()
    per_method = [len({artist[i] for ls, f in zip(runs[name]["merged"], folds) for i in np.intersect1d(ls[0], f["held"])})
                  for name in names[:-1]]  # Random has 20 lists, so "artists found" means nothing for it
    hidden_artists = len({artist[i] for f in folds for i in f["held"]})
    lines.append(f"{'artists with a song found':32} {hidden_artists:>6} " + " ".join(f"{n:>12}" for n in per_method))
    return lines


def report(catalog, split, folds, runs, names=None):
    """The full text for one run. With several folds: each fold, then all of them combined."""
    tracks = catalog["tracks"]
    labels = artist_labels(tracks).to_numpy()
    log_listeners = np.log1p(tracks["listeners"].to_numpy(dtype=float))
    parts = []
    if len(folds) > 1:
        for n, fold in enumerate(folds):
            one = {name: {key: [value[n]] for key, value in run.items()} for name, run in runs.items()}
            parts.append("\n".join([f"--- {names[n]}: {len(fold['held'])} hidden, {len(fold['queries'])} queries",
                                    *table(one, [fold], labels, log_listeners), *intervals(tracks, one, [fold])]))
    title = f"--- all {len(folds)} combined" if len(folds) > 1 else f"--- {len(folds[0]['held'])} hidden, " \
                                                                   f"{len(folds[0]['queries'])} queries"
    parts.append("\n".join([title, *table(runs, folds, labels, log_listeners), *intervals(tracks, runs, folds),
                            "", *slice_table(tracks, split, runs, folds)]))
    return "\n\n".join(parts)


def verdict(found, bounds):
    """The success rule. found: method -> songs found. bounds: deciding baseline -> (low, high) of the interval."""
    if any(high < 0 for _, high in bounds.values()):
        return "WORSE"
    if all(low > 0 for low, _ in bounds.values()) and all(found[SCORER] > found[name] for name in REFERENCE):
        return "SUCCESS"
    return "INCONCLUSIVE"


# ---------------------------------------------------------------- V2.1: choosing how to merge

def best_rule(found):
    """The rule that found the most songs. Ties go to the earliest, and the current rule always comes first."""
    return max(found, key=found.get)


def settle_rules(tracks, groups, runs):
    """Apply the V2.1 rules. groups and runs: "folds" and "dev". Nothing here knows about the date test.

    Returns the merge rule per method, and how Similar Songs' rule was decided.
    """
    found = {key: {} for key in groups}
    for key, folds in groups.items():
        for (name, rule), run in runs[key].items():
            found[key].setdefault(name, {})[rule] = total_found(run, folds)

    rules = {name: best_rule(per_rule) for name, per_rule in found["folds"].items()}  # each baseline's strongest
    current, candidate = next(iter(found["folds"][SCORER])), rules[SCORER]
    gain = bootstrap(tracks, groups["folds"], runs["folds"][SCORER, candidate], runs["folds"][SCORER, current])
    on_dev = found["dev"][SCORER]
    adopted = candidate != current and gain[1] > 0 and on_dev[candidate] >= on_dev[current]
    rules[SCORER] = candidate if adopted else current

    ahead = {key: {other: found[key][SCORER][rules[SCORER]] - found[key][other][rules[other]] for other in DECIDING}
             for key in groups}
    return {"rules": rules, "current": current, "candidate": candidate, "adopted": adopted, "gain": gain,
            "on_dev": (on_dev[candidate], on_dev[current]), "ahead": ahead,
            "recommend": all(lead > 0 for leads in ahead.values() for lead in leads.values())}


def rule_table(runs, folds, labels, rules):
    lines = [f"  {'method':38} {'merged by':14} {'found':>12} {'recall@200':>10} {'prec@50':>8} {'artists':>8}"
             + (f"   {'found per fold'}" if len(folds) > 1 else "")]
    for (name, rule), run in runs.items():
        row = summarize(run, folds, labels, np.zeros(len(labels)))
        number = (lambda n: f"{n:.1f}") if rule is None else (lambda n: f"{n:.0f}")
        per_fold = " / ".join(number(count_found(ls, f["held"])) for ls, f in zip(run["merged"], folds))
        lines.append(f"{'*' if rules[name] == rule else ' '} {name:38} {RULES.get(rule, '-'):14} "
                     f"{number(row['found']) + ' of ' + str(row['hidden']):>12} {row['recall']:>10.1%} "
                     f"{row['precision']:>8.1%} {row['artists']:>8.0f}" + (f"   {per_fold}" if len(folds) > 1 else ""))
    return lines


def rule_intervals(tracks, runs, folds, rules, mine):
    """Similar Songs merged by `mine`, against each baseline's strongest version."""
    lines = []
    for name, rule in rules.items():
        if name in (SCORER, "Random"):  # Random has 20 lists, so "found only by" makes no sense for it
            continue
        diff, low, high, ours, theirs = bootstrap(tracks, folds, runs[SCORER, mine], runs[name, rule])
        lines.append(f"  {name + ' (' + RULES[rule] + ')':54} {diff * 100:+5.1f} points  [95%: {low * 100:+.1f} to "
                     f"{high * 100:+.1f}]  only us {ours}, only it {theirs}{'' if name in DECIDING else '  (reference)'}")
    return lines


def diagnosis(tracks, split, runs, folds, rules):
    """Where the found songs come from. Doesn't decide anything."""
    groups = slices(tracks, split, folds)
    known, new = groups["artist already in my queries"], groups["artist new to my queries"]
    same = runs[ev.CAPPED, rules[ev.CAPPED]]["merged"]
    lines = [f"  {'':54} {'known artist':>12} {'new artist':>11}",
             f"  {'hidden songs':54} {sum(map(len, known)):>12} {sum(map(len, new)):>11}"]
    for (name, rule), run in runs.items():
        if name == SCORER or rule == rules[name]:
            counts = [sum(count_found(ls, ids) for ls, ids in zip(run["merged"], group)) for group in (known, new)]
            lines.append(f"  {name + ' (' + RULES.get(rule, '-') + ')':54} {counts[0]:>12.4g} {counts[1]:>11.4g}")
    lines.append(f"  {'overlap with Same artist, capped (' + RULES[rules[ev.CAPPED]] + ')':54} "
                 f"{'both':>12} {'only us':>11} {'only it':>8}")
    for (name, rule), run in runs.items():
        if name == SCORER:
            ours = np.concatenate([np.isin(f["held"], ls[0]) for f, ls in zip(folds, run["merged"])])
            theirs = np.concatenate([np.isin(f["held"], ls[0]) for f, ls in zip(folds, same)])
            lines.append(f"  {name + ' (' + RULES[rule] + ')':54} {(ours & theirs).sum():>12} "
                         f"{(ours & ~theirs).sum():>11} {(~ours & theirs).sum():>8}")
    return lines


def merging_report(tracks, split, groups, runs):
    """Every method under every merge rule, the choice, the intervals, and the diagnosis."""
    labels = artist_labels(tracks).to_numpy()
    choice = settle_rules(tracks, groups, runs)
    rules = choice["rules"]
    title = {"folds": "RANDOM FOLDS (4 combined)", "dev": "DEVELOPMENT RUN"}
    lines = ["V2.1 MERGING. Chosen on runs already seen; the date test is not used. * = version used below."]
    for key, folds in groups.items():
        lines += ["", f"--- {title[key]}", *rule_table(runs[key], folds, labels, rules)]

    diff, low, high, more, fewer = choice["gain"]
    lines += ["", "--- Similar Songs' merge rule",
              f"  most songs on the folds: {RULES[choice['candidate']]} (current: {RULES[choice['current']]})"]
    if choice["candidate"] != choice["current"]:
        lines += [f"  gain on the folds: {diff * 100:+.1f} points [95%: {low * 100:+.1f} to {high * 100:+.1f}], "
                  f"{more} songs gained, {fewer} lost -> {'above 0' if low > 0 else 'NOT above 0'}",
                  "  on the development run: {:.0f} songs vs {:.0f} -> {}".format(
                      *choice["on_dev"], "no fewer" if choice["on_dev"][0] >= choice["on_dev"][1] else "FEWER")]
    lines.append(f"  {'ADOPTED' if choice['adopted'] else 'NOT ADOPTED'}: Similar Songs uses {RULES[rules[SCORER]]}")

    shown = [rules[SCORER]] + ([choice["candidate"]] if choice["candidate"] != rules[SCORER] else [])
    for mine in shown:
        for key, folds in groups.items():
            note = "" if mine == rules[SCORER] else " (not adopted, for information)"
            lines += ["", f"--- {title[key]}: recall@200, Similar Songs by {RULES[mine]}{note} minus each baseline's strongest version",
                      *rule_intervals(tracks, runs[key], folds, rules, mine)]

    lines += ["", "--- Open the date test?"]
    for key, leads in choice["ahead"].items():
        lines += [f"  {title[key]}: {lead:+.0f} songs against {other}" for other, lead in leads.items()]
    lines.append(f"  {'RECOMMENDED' if choice['recommend'] else 'NOT RECOMMENDED'}: Similar Songs must find more songs than "
                 "both on both runs")
    for key, folds in groups.items():
        lines += ["", f"--- {title[key]}: diagnosis, doesn't decide", *diagnosis(tracks, split, runs[key], folds, rules)]
    return "\n".join(lines)


# ---------------------------------------------------------------- checks

def check_split(tracks, split):
    """Checks on the roles alone. Nothing is scored, so this is safe for the date test too."""
    runs = ["dev", "test", *FOLD_ROLES]
    artist, liked_on = split["artist"], split["liked_on"]
    role = {run: split[run] for run in runs}
    used = {run: role[run].isin(["query", "hidden"]) for run in runs}

    ev.check("weights are the final ones", (W_TRACK, W_ARTIST, W_POPULAR, W_LASTFM, W_TAGS) == FINAL_WEIGHTS)
    ev.check("every catalog song has one role in every run",
             all(r.isin(["query", "hidden", "excluded", "candidate"]).all() and len(r) == len(tracks)
                 for r in role.values()) and split["track_key"].is_unique, f"{len(tracks)} songs")
    ev.check("role counts match the plan",
             all((role[run] == name).sum() == n for run, want in PLANNED.items() for name, n in want.items()),
             "; ".join(f"{run}: " + ", ".join(f"{(role[run] == x).sum()} {x}" for x in
                                              ("query", "hidden", "excluded", "candidate")) for run in PLANNED))

    old = set(pd.read_csv(ev.SPLIT_CSV)["track_key"])
    old_bases = {lib.base_key(a, t) for k, a, t in zip(tracks["track_key"], tracks["artist"], tracks["track_name"])
                 if k in old}
    bases = np.array([lib.base_key(a, t) for a, t in zip(tracks["artist"], tracks["track_name"])])
    ev.check("no old V1 song, or version of one, is hidden",
             all(not old & set(split.loc[r == "hidden", "track_key"]) and not old_bases & set(bases[r == "hidden"])
                 for r in role.values()), f"{len(old)} V1 songs")
    ev.check("hidden songs are all new targets", all(split.loc[r == "hidden", "target"].all() for r in role.values())
             and (tracks.loc[split["target"], "source"] == "lastfm_top").all())
    ev.check("date runs: every query is older than every hidden song",
             all(liked_on[role[run] == "query"].max() < start <= liked_on[role[run] == "hidden"].min()
                 and liked_on[role[run] == "query"].notna().all()
                 for run, start in (("dev", DEV_START), ("test", TEST_START))))
    most = max(artist[r == "hidden"].value_counts().max() for r in role.values())
    ev.check("no artist is over the hidden-song limit", most <= HIDDEN_PER_ARTIST, f"most: {most}")

    # These read the library file directly, not the roles' own columns, so a bug in make_split can't hide here
    songs = pd.read_csv(lib.TRACKS_OUT, keep_default_na=False)
    songs["key"], songs["added"] = track_keys(songs), pd.to_datetime(songs["added_at"], errors="coerce", utc=True)
    songs = songs[songs["added"] <= liked_on.max()]  # a later library refresh must not change the locked split
    kept = songs[~songs["source"].isin(EXCLUDED_PLAYLISTS) | (songs["playlist_id"] == "")]
    by_id = dict(zip(tracks["spotify_id"], tracks["track_key"]))
    in_library = set(kept["key"]) | {by_id[i] for i in kept["track_id"] if i in by_id}
    ev.check("no library song is a candidate unless it's hidden",
             all(not in_library & set(split.loc[r == "candidate", "track_key"]) for r in role.values())
             and all(not (split["mine"] & (r == "candidate")).any() for r in role.values()))
    only_left_out = set(songs["key"]) - set(kept["key"])
    ev.check("no song found only in the two excluded playlists is used",
             all(not only_left_out & set(split.loc[used[run], "track_key"]) for run in runs))

    first_liked = kept.groupby("key")["added"].min()
    recent = set(first_liked[first_liked >= TEST_START].index) | set(split.loc[liked_on >= TEST_START, "track_key"])
    recent -= set(split.loc[liked_on < TEST_START, "track_key"])  # an earlier like under another spelling
    ev.check("no 2026 like is in the development run or the random folds",
             all(not recent & set(split.loc[role[run] != "excluded", "track_key"]) for run in ["dev", *FOLD_ROLES]),
             f"{len(recent & set(split['track_key']))} catalog songs liked from 2026 on")

    times_hidden = sum((role[run] == "hidden").astype(int) for run in FOLD_ROLES)
    ev.check("no song is hidden in two folds", times_hidden.max() == 1,
             f"{times_hidden.sum()} hidden: " + ", ".join(str((role[run] == "hidden").sum()) for run in FOLD_ROLES))
    sitting = artist + liked_on.dt.strftime("%Y-%m-%d").fillna("")
    ev.check("random folds: no query by a hidden song's artist from the same day",
             all(not set(sitting[role[run] == "hidden"]) & set(sitting[role[run] == "query"]) for run in FOLD_ROLES))
    ev.check("no run hides more than 200 songs", all((r == "hidden").sum() <= K for r in role.values()))
    queries = np.flatnonzero(np.any([role[run] == "query" for run in runs], axis=0))
    ev.check("every query has its Last.fm list cached and a catalog artist",
             all(ev.has_similar_tracks(tracks.loc[i]) for i in queries) and (tracks.loc[queries, "catalog_artist"] != "").all(),
             f"{len(queries)} queries")


def check_lists(runs, folds, labels):
    """Checks on the merged lists that say nothing about what was found."""
    ok = all(len(one) == K and len(set(one)) == K and set(one) <= set(f["candidates"])
             for run in runs.values() for ls, f in zip(run["merged"], folds) for one in ls)
    ev.check("every merged list is 200 different candidates", ok)
    most = max(pd.Series(labels[one]).value_counts().max()
               for run in runs.values() for ls in run["merged"] for one in ls)
    ev.check("no artist is over the limit in any merged list", most <= LISTED_PER_ARTIST, f"most: {most}")


def check_metrics(catalog, history, groups):
    """Known-answer checks on the metric code. groups: name -> folds (development run and random folds only)."""
    tracks = catalog["tracks"]
    labels = artist_labels(tracks).to_numpy()
    log_listeners = np.log1p(tracks["listeners"].to_numpy(dtype=float))

    for name, folds in groups.items():
        # Random without the artist limit should find K x hidden / candidates songs, and no other number
        rng, found, expected, variance = np.random.default_rng([SEED, 5000]), 0.0, 0.0, 0.0
        draws = 1000
        for f in folds:
            h, c = len(f["held"]), len(f["candidates"])
            found += count_found([rng.permutation(f["candidates"]) for _ in range(draws)], f["held"])
            expected += K * h / c
            variance += K * (h / c) * (1 - h / c) * (c - K) / (c - 1) / draws
        ev.check(f"{name}: random matches chance", abs(found - expected) <= 4 * np.sqrt(variance),
                 f"measured {found:.2f}, chance {expected:.2f} +/- {4 * np.sqrt(variance):.2f} songs")

        hits = [np.isin(np.arange(len(tracks)), f["held"]).astype(float) for f in folds]
        oracle = [merge({"score": lambda q, h=h: h, "cap": None}, f, labels) for f, h in zip(folds, hits)]
        ev.check(f"{name}: an oracle scores 100%",
                 all(count_found([one], f["held"]) == len(f["held"]) for one, f in zip(oracle, folds)))
        nothing = [{**f, "held": np.array([], dtype=int)} for f in folds]
        row = summarize({"merged": [[one] for one in oracle], "tops": [[one[:10]] for one in oracle]},
                        nothing, labels, log_listeners)
        ev.check(f"{name}: with nothing hidden, every score is 0",
                 row["found"] == row["recall"] == row["precision"] == row["per_query"] == 0)

        runs, again = run_methods(catalog, folds), run_methods(catalog, folds)  # the second starts from scratch
        ev.check(f"{name}: same seed gives identical lists",
                 all(np.array_equal(a, b) for m in runs for key in ("merged", "tops")
                     for x, y in zip(runs[m][key], again[m][key]) for a, b in zip(x, y)))
        check_lists(runs, folds, labels)
        ev.check(f"{name}: a method compared with itself differs by exactly 0",
                 bootstrap(tracks, folds, runs[SCORER], runs[SCORER]) == (0, 0, 0, 0, 0))

        # On a single fold, V1's own bootstrap code must give the same difference and interval
        f = folds[:1]
        as_v1 = [[(np.zeros((1, len(f[0]["held"])), dtype=bool), np.isin(f[0]["held"], runs[m]["merged"][0][0]))]
                 for m in (SCORER, ev.CAPPED)]
        ev.check(f"{name}: V1's bootstrap code gives the same interval",
                 np.allclose(ev.compare(*as_v1, ev.artist_draws(tracks, f)[0])["recall@50"],
                             bootstrap(tracks, f, runs[SCORER], runs[ev.CAPPED])[:3]))

    # V1's folds through the new merge code, with V1's settings, must give V1's known counts
    folds = ev.make_folds(tracks, history, ev.load_split(tracks, history))
    methods = ev.make_methods(catalog, with_scorer=True)
    found = tuple(sum(int(np.isin(f["held"], merge(methods[m], f, labels, k=ev.POOL_K, limit=None)).sum())
                      for f in folds) for m in (SCORER, *DECIDING))
    ev.check("the new code gives V1's known fold counts", found == V1_FOLD_FOUND, f"{found} of 49")


def check_merging(catalog, groups):
    """Checks on the merge rules. Prints no count that hasn't been seen before."""
    tracks = catalog["tracks"]
    labels = artist_labels(tracks).to_numpy()

    # Small enough to work out by hand: 4 songs by 4 artists, 3 queries. Scores are per query, per song
    scores = np.array([[9, 8, 1, 0], [0, 8, 7, 1], [0, 8, 7, 2]], dtype=float)
    toy = {"score": lambda q: scores[q], "order": lambda q, c: ev.rank(scores[q], c), "cap": None}
    fold = {"queries": [0, 1, 2], "candidates": np.arange(4)}
    want = {"score": [0, 1, 2, 3],     # best scores 9, 8, 7, 2
            "position": [0, 1, 2, 3],  # best positions 1, 1, 2, 3; songs 0 and 1 tie, listener order decides
            "fusion": [1, 2, 0, 3],    # ranks 1/4/4, 2/1/1, 3/2/2, 4/3/3
            "top3": [1, 2, 0, 3]}      # means 3, 8, 5, 1
    ev.check("each merge rule gets a hand-worked example right",
             all(merge(toy, fold, np.array(list("abcd")), k=4, rule=rule).tolist() == w for rule, w in want.items()))
    two = {**fold, "queries": [0, 1]}  # means of top 3 with one score missing: 3, 5.33, 2.67, 0.33
    ev.check("a missing score counts as 0", merge(toy, two, np.array(list("abcd")), k=4, rule="top3").tolist() == [1, 0, 2, 3])
    ev.check("ties keep the current rule, then follow the plan's order",
             best_rule({"score": 5, "position": 5, "top3": 4}) == "score"
             and best_rule({"score": 4, "position": 3, "fusion": 5, "top3": 5}) == "fusion")

    for name, folds in groups.items():
        runs, again = run_rules(catalog, folds), run_rules(catalog, folds)
        ev.check(f"{name}: every method has the planned merge rules",
                 {n: [r for m, r in runs if m == n] for n, _ in runs}
                 == {n: [None] if n == "Random" else ["position", "fusion"] if n.startswith("Same artist") else list(RULES)
                     for n in (SCORER, *DECIDING, "Same artist, uncapped", "Most popular", "Random")})
        current = {n: runs[n, r] for n, r in reversed(runs)}  # reversed, so each method's first rule wins
        found = tuple(int(total_found(current[n], folds)) for n in dict.fromkeys(n for n, _ in runs) if n != "Random")
        ev.check(f"{name}: the current rules still give the V2 counts", found == V2_FOUND[name], f"{found}")
        ev.check(f"{name}: same seed gives identical lists under every rule",
                 all(np.array_equal(a, b) for key in runs
                     for x, y in zip(runs[key]["merged"], again[key]["merged"]) for a, b in zip(x, y)))
        check_lists(runs, folds, labels)
        popular = [runs["Most popular", rule]["merged"] for rule in RULES]
        ev.check(f"{name}: 'Most popular' is the same under every rule (all its queries agree)",
                 all(np.array_equal(a[0], b[0]) for other in popular[1:] for a, b in zip(popular[0], other)))
        perfect = True
        for f in folds:
            hit = np.isin(np.arange(len(tracks)), f["held"]).astype(float)
            oracle = {"score": lambda q: hit, "order": lambda q, c: ev.rank(hit, c), "cap": None}
            perfect &= all(np.isin(f["held"], merge(oracle, f, labels, rule=rule)).all() for rule in RULES)
        ev.check(f"{name}: an oracle scores 100% under every rule", perfect)


# ---------------------------------------------------------------- main

def run_text(catalog, split, run, folds, rules=None):
    """Score one run with the given merge rules and return the full report."""
    tracks = catalog["tracks"]
    labels = artist_labels(tracks).to_numpy()
    runs = run_methods(catalog, folds, rules)
    check_lists(runs, folds, labels)
    title = {"dev": "DEVELOPMENT RUN: likes before 2025 predict 2025 likes. Checks the code; doesn't decide.",
             "folds": "RANDOM FOLDS: likes before 2026. Supporting evidence; doesn't decide.",
             "test": "DATE TEST: likes before 2026 predict 2026 likes. Scored once; final."}[run]
    text = f"{title}\n\n{report(catalog, split, folds, runs, FOLD_ROLES)}"
    if rules:
        text += "\n\nMerge rules (V2.1): " + "; ".join(f"{name}: {RULES[rule]}" for name, rule in rules.items() if rule)

    if run != "folds":
        by_position = run_methods(catalog, folds, {name: "position" for name in runs}, with_tops=False)
        check_lists(by_position, folds, labels)
        log_listeners = np.log1p(tracks["listeners"].to_numpy(dtype=float))
        text += "\n\n" + "\n".join(["--- the same, with every method merged by best position (like for like; doesn't decide)",
                                    *table(by_position, folds, labels, log_listeners),
                                    *intervals(tracks, by_position, folds)])
    if run == "test":
        found = {name: total_found(runs[name], folds) for name in runs}
        bounds = {other: bootstrap(tracks, folds, runs[SCORER], runs[other])[1:3] for other in DECIDING}
        text += f"\n\nSuccess rule: {verdict(found, bounds)}"
    return text


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=["check", "dev", "folds", "merging", "test"])
    parser.add_argument("--final", action="store_true", help="needed for 'test', which can only run once")
    parser.add_argument("--only", choices=["dev", "folds", "merging"], help="with 'check': run one part")
    args = parser.parse_args()

    if args.only and args.run != "check":
        raise SystemExit("--only only goes with 'check'.")
    if args.final and args.run != "test":
        raise SystemExit("--final only goes with 'test'.")
    if args.run == "test":
        if os.path.exists(RESULT_TXT):
            raise SystemExit(f"The date test was already run; the result is in {RESULT_TXT}. It isn't re-run.")
        if not args.final:
            raise SystemExit("The date test can only run once. Nothing was scored. To really run it, add --final.")

    ev.block_network()  # replaces requests.get, so neither Last.fm nor Spotify can be reached
    catalog, history = ev.load_data()
    tracks = catalog["tracks"]
    labels = artist_labels(tracks).to_numpy()
    split = load_split(tracks, history)
    groups = {"folds": [make_fold(split, run) for run in FOLD_ROLES], "dev": [make_fold(split, "dev")]}

    print(f"Split file fingerprint: {split_fingerprint()}\nChecks:")
    check_split(tracks, split)
    if args.run == "check":
        if args.only != "merging":
            check_metrics(catalog, history, {name: groups[name] for name in ([args.only] if args.only else groups)})
        if args.only in (None, "merging"):
            check_merging(catalog, groups)
        print("All checks passed" + (f" (part: {args.only})" if args.only else "")
              + ". No results shown, and the date test was not scored.")
        return

    if args.run == "merging":
        runs = {key: run_rules(catalog, groups[key]) for key in groups}
        for key in groups:
            check_lists(runs[key], groups[key], labels)
        print("\n" + merging_report(tracks, split, groups, runs))
        return
    if args.run != "test":
        print("\n" + run_text(catalog, split, args.run, groups[args.run]))
        return

    # The date test. Its merge rules come from the folds and the development run, never from its own result
    rules = settle_rules(tracks, groups, {key: run_rules(catalog, groups[key]) for key in groups})["rules"]
    text = run_text(catalog, split, "test", [make_fold(split, "test")], rules)
    with open(RESULT_TXT, "x", encoding="utf-8") as f:  # "x" refuses to overwrite an earlier result
        f.write(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
