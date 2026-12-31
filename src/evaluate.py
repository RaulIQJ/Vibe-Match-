"""Offline evaluation of Similar Songs: the current weights against baselines on 4 tuning folds.

Usage: python src/evaluate.py          (plan: notes/EVAL_PLAN.md)

Runs offline: it only reads cached Last.fm data. Run fetch_similar.py first to fill the cache.

The 20 test tracks are picked once, saved, and then left alone: here they are never queries,
targets or candidates.
"""
import os
import re
import sys
from math import comb

import numpy as np
import pandas as pd

import lastfm
from build_catalog import get_listening_history, normalize, track_keys
from similar_songs import (MAX_PER_ARTIST, W_ARTIST, W_POPULAR, W_TRACK, artist_labels, load_catalog,
                           pick_top, score_tracks)

SPLIT_CSV = "data/user/eval_split.csv"  # personal data, so it lives in a gitignored folder
SEED = 42
TEST_PER_STRATUM = 10   # 10 from artists with 2+ usable tracks, 10 from single-track artists
N_FOLDS = 4
K = 10
POOL_K = 50
RANDOM_SEEDS = 20
RESAMPLES = 2000
NO_SIGNAL = "No track signal (not the real scorer)"
CAPPED = "Same artist, capped"


# ---------------------------------------------------------------- data and split

def load_data():
    """Catalog (sorted so that position order = 'ties broken by listeners') and my deduped top tracks."""
    catalog = load_catalog()
    catalog["tracks"] = (catalog["tracks"].sort_values(["listeners", "track_key"], ascending=[False, True])
                         .reset_index(drop=True))
    history = get_listening_history()
    history = history.assign(track_key=track_keys(history)).drop_duplicates("track_key")

    missing = set(history["track_key"]) - set(catalog["tracks"]["track_key"])
    if missing:
        raise SystemExit(f"{len(missing)} top tracks aren't in the catalog. Run build_catalog.py first.")
    return catalog, history


def make_split(usable):
    """Pick the test set (stratified), then deal the rest into folds. usable: catalog rows I can hide."""
    rng = np.random.default_rng(SEED)
    artist = usable["artist"].map(normalize)
    multi = artist.map(artist.value_counts()) >= 2

    parts = []
    dealt = 0  # carried across strata so fold sizes differ by at most one
    for stratum, rows in (("multi", usable[multi]), ("single", usable[~multi])):
        keys = rng.permutation(sorted(rows["track_key"]))
        names = ["test"] * TEST_PER_STRATUM
        names += [f"fold{(dealt + i) % N_FOLDS + 1}" for i in range(len(keys) - TEST_PER_STRATUM)]
        dealt += len(keys) - TEST_PER_STRATUM
        parts.append(pd.DataFrame({"track_key": keys, "stratum": stratum, "split": names}))
    return pd.concat(parts, ignore_index=True)


def load_split(tracks, history):
    """Read the saved split, or create it on the first run. The saved file always wins."""
    mine = tracks[tracks["track_key"].isin(history["track_key"])]
    usable = mine[mine["source"] != "my_history"]

    if os.path.exists(SPLIT_CSV):
        split = pd.read_csv(SPLIT_CSV)
        gone = set(split["track_key"]) - set(usable["track_key"])
        if gone:
            raise SystemExit(f"{len(gone)} tracks in {SPLIT_CSV} are no longer usable top tracks. "
                             "The catalog or listening history changed; don't silently re-draw the test set.")
        return split

    split = make_split(usable)
    split.to_csv(SPLIT_CSV, index=False)
    print(f"Created {SPLIT_CSV}")
    return split


def make_folds(tracks, history, split):
    """For each fold: held-out ids (H), query ids, candidate ids. Ids are row positions in `tracks`."""
    key = tracks["track_key"]
    test = set(split.loc[split["split"] == "test", "track_key"])
    mine = set(history["track_key"])
    folds = []
    for n in range(1, N_FOLDS + 1):
        held = set(split.loc[split["split"] == f"fold{n}", "track_key"])
        queries = mine - held - test
        # Candidates: everything except top tracks I'm not hiding, my_history rows and the test tracks
        allowed = ~key.isin(mine - held) & (tracks["source"] != "my_history") & ~key.isin(test)
        folds.append({
            "held": np.flatnonzero(key.isin(held)),
            "queries": np.flatnonzero(key.isin(queries)),
            "candidates": np.flatnonzero(allowed),
        })
    return folds


# ---------------------------------------------------------------- Last.fm data for the queries

def has_similar_tracks(row):
    """Is this query's track.getSimilar response already on disk?"""
    params = {"artist": row["artist"], "track": row["track_name"], "limit": 100}
    return os.path.exists(lastfm._cache_path("track.getSimilar", params))


def block_network():
    """Make any attempt to reach Last.fm fail loudly instead of sending a request."""
    def refuse(*args, **kwargs):
        raise RuntimeError("evaluate.py is offline, but something isn't cached. Run the pipeline first.")
    lastfm.requests.get = refuse


# ---------------------------------------------------------------- methods: each ranks the candidates for a query

def rank(score, candidates):
    """Candidate ids, best first. Candidates are in listener order, so a stable sort breaks ties by listeners."""
    return candidates[np.argsort(-score[candidates], kind="stable")]


def make_methods(catalog, with_scorer):
    """name -> {order(query_id, candidates), cap, score(query_id) or None}."""
    tracks, sims = catalog["tracks"], catalog["sims"]
    listeners = tracks["listeners"].to_numpy(dtype=float)
    artist = tracks["catalog_artist"].to_numpy()
    cache = {}

    def scorer(query_id, use_track_signal):
        """The Similar Songs score for every track. Cached: it doesn't depend on the fold."""
        if (query_id, use_track_signal) not in cache:
            query = tracks.loc[query_id]
            if use_track_signal:
                score, _ = score_tracks(catalog, query)
            else:  # same formula with the co-listening term at 0, without touching Last.fm
                qa = query["catalog_artist"]
                score = (W_ARTIST * tracks["catalog_artist"].map(sims["combined"][qa]).fillna(0.0)
                         + W_POPULAR * tracks["popularity"])
            cache[query_id, use_track_signal] = score.to_numpy()
        return cache[query_id, use_track_signal]

    def same_artist_then_similar(query_id, candidates):
        qa = artist[query_id]
        sim = tracks["catalog_artist"].map(sims["combined"][qa]).fillna(0.0).to_numpy()
        # lexsort: last key is the main one. Same artist first, then artist similarity, then listeners
        order = np.lexsort((-listeners[candidates], -sim[candidates], artist[candidates] != qa))
        return candidates[order]

    def same_artist_then_popular(query_id, candidates):
        return rank((artist == artist[query_id]) * (listeners.max() + 1) + listeners, candidates)

    def method(score=None, order=None, cap=None):
        return {"score": score, "cap": cap,
                "order": order or (lambda q, c: rank(score(q), c))}

    methods = {}
    if with_scorer:
        methods[f"Similar Songs {W_TRACK}/{W_ARTIST}/{W_POPULAR}"] = method(
            score=lambda q: scorer(q, True), cap=MAX_PER_ARTIST)
    methods[NO_SIGNAL] = method(
        score=lambda q: scorer(q, False), cap=MAX_PER_ARTIST)
    methods[CAPPED] = method(order=same_artist_then_similar, cap=MAX_PER_ARTIST)
    methods["Same artist, uncapped"] = method(order=same_artist_then_popular)
    methods["Most popular"] = method(score=lambda q: listeners)
    return methods


# ---------------------------------------------------------------- metrics

def hit_rate(top_lists, held):
    """Share of queries whose top 10 contains at least one held-out track."""
    held = set(held)
    return float(np.mean([bool(held.intersection(top)) for top in top_lists]))


def recall(pooled, held):
    """Share of held-out tracks that appear in the pooled top 50."""
    held = set(held)
    return len(held.intersection(pooled)) / len(held) if held else 0.0


def pooled_top(method, fold, labels):
    """One top-50 list for a fold, merged over all queries.

    Methods with a numeric score use each candidate's best score (as in the plan). The same-artist
    rules have no score, so there it's the candidate's best position in any query's list.
    """
    candidates = fold["candidates"]
    if method["score"]:
        best = np.max([method["score"](q) for q in fold["queries"]], axis=0)
        return rank(best, candidates)[:POOL_K]

    best = np.full(len(labels), np.inf)
    for q in fold["queries"]:
        for position, i in enumerate(pick_top(method["order"](q, candidates), labels, POOL_K, method["cap"])):
            best[i] = min(best[i], position)
    return rank(-best, candidates)[:POOL_K]


def list_stats(top_lists, labels, log_listeners):
    """Diversity (distinct artists per top 10) and novelty (mean log listeners of the picks)."""
    return (float(np.mean([len({labels[i] for i in top}) for top in top_lists])),
            float(np.mean([log_listeners[i] for top in top_lists for i in top])))


def evaluate_method(method, folds, labels, log_listeners):
    """Return (one row of metrics per fold, the lists behind them for the bootstrap)."""
    rows, lists = [], []
    for fold in folds:
        tops = [pick_top(method["order"](q, fold["candidates"]), labels, K, method["cap"])
                for q in fold["queries"]]
        pooled = pooled_top(method, fold, labels)
        artists, novelty = list_stats(tops, labels, log_listeners)
        rows.append([hit_rate(tops, fold["held"]), recall(pooled, fold["held"]), artists, novelty])
        lists.append({"tops": tops, "pooled": pooled})
    return np.array(rows), lists  # columns: hit@10, recall@50, artists, log listeners


def evaluate_random(folds, labels, log_listeners):
    """10 random candidates per query, averaged over 20 seeds."""
    totals = np.zeros((N_FOLDS, 4))
    for seed in range(RANDOM_SEEDS):
        rng = np.random.default_rng([SEED, seed])
        for n, fold in enumerate(folds):
            tops = [rng.choice(fold["candidates"], K, replace=False) for _ in fold["queries"]]
            pooled = rng.permutation(fold["candidates"])[:POOL_K]
            totals[n] += [hit_rate(tops, fold["held"]), recall(pooled, fold["held"]),
                          *list_stats(tops, labels, log_listeners)]
    return totals / RANDOM_SEEDS


def evaluate_all(catalog, folds, with_scorer):
    labels = artist_labels(catalog["tracks"]).to_numpy()
    log_listeners = np.log1p(catalog["tracks"]["listeners"].to_numpy(dtype=float))
    results, lists = {}, {}
    for name, m in make_methods(catalog, with_scorer).items():
        results[name], lists[name] = evaluate_method(m, folds, labels, log_listeners)
    results["Random"] = evaluate_random(folds, labels, log_listeners)
    return results, lists


# ---------------------------------------------------------------- paired bootstrap over held-out artists

def artist_draws(tracks, folds):
    """For each fold, how often each held-out track appears in each resample: array (resamples, |H|).

    Artists are drawn with replacement; a track is counted as many times as its artist was drawn.
    One draw covers all folds, and both methods are scored on the same draw (that's the pairing).
    """
    artist = tracks["catalog_artist"].to_numpy()
    held_artists = sorted({artist[i] for f in folds for i in f["held"]})
    position = {a: n for n, a in enumerate(held_artists)}
    rng = np.random.default_rng([SEED, 1000])
    counts = rng.multinomial(len(held_artists), [1 / len(held_artists)] * len(held_artists), size=RESAMPLES)
    return [counts[:, [position[artist[i]] for i in f["held"]]] for f in folds], len(held_artists)


def found_matrices(lists, folds):
    """Per fold: in_top (queries x H): is held track t in query q's top 10? in_pool (H): is it in the top 50?"""
    return [(np.array([[t in set(top) for t in fold["held"]] for top in fold_lists["tops"]]),
             np.isin(fold["held"], fold_lists["pooled"]))
            for fold, fold_lists in zip(folds, lists)]


def resampled_metrics(found, weights):
    """hit@10 and recall@50 (mean over folds) for every resample. A fold with an empty H is left out."""
    hits, recalls = [], []
    for (in_top, in_pool), w in zip(found, weights):
        total = w.sum(axis=1)
        empty = total == 0
        present = (w > 0).astype(int)
        # A hit is yes/no per query, so drawing an artist twice can't count twice here
        hit = ((present @ in_top.T.astype(int)) > 0).mean(axis=1)
        hits.append(np.where(empty, np.nan, hit))
        recalls.append(np.where(empty, np.nan, (w @ in_pool) / np.maximum(total, 1)))
    return {"hit@10": np.nanmean(hits, axis=0), "recall@50": np.nanmean(recalls, axis=0)}


def compare(found_a, found_b, weights):
    """metric -> (difference a - b on the real H, 2.5th percentile, 97.5th percentile)."""
    real = [np.ones((1, w.shape[1]), dtype=int) for w in weights]
    observed = {m: v[0] for m, v in resampled_metrics(found_a, real).items()}
    observed_b = {m: v[0] for m, v in resampled_metrics(found_b, real).items()}
    a, b = resampled_metrics(found_a, weights), resampled_metrics(found_b, weights)
    return {m: (observed[m] - observed_b[m], *np.percentile(a[m] - b[m], [2.5, 97.5])) for m in a}


def songs_found(found):
    """Which held-out songs a method surfaced (folds don't share held-out songs, so just concatenate)."""
    return {"hit@10": np.concatenate([in_top.any(axis=0) for in_top, _ in found]),
            "recall@50": np.concatenate([in_pool for _, in_pool in found])}


def print_bootstrap(tracks, folds, lists, scorer_name):
    weights, n_artists = artist_draws(tracks, folds)
    mine = found_matrices(lists[scorer_name], folds)
    n_songs = sum(len(f["held"]) for f in folds)
    print(f"\nPaired bootstrap: {RESAMPLES} resamples of {n_artists} held-out artists, {n_songs} held-out songs")
    for other in (NO_SIGNAL, CAPPED):
        theirs = found_matrices(lists[other], folds)
        diffs, a, b = compare(mine, theirs, weights), songs_found(mine), songs_found(theirs)
        print(f"\n{scorer_name} minus {other}")
        for metric in ("recall@50", "hit@10"):
            diff, low, high = diffs[metric]
            verdict = "Similar Songs ahead" if low > 0 else "Similar Songs behind" if high < 0 else "no clear difference"
            print(f"  {metric:10} {diff * 100:+5.1f} points  [95%: {low * 100:+.1f} to {high * 100:+.1f}]  {verdict}")
            print(f"  {'':10} songs found: {a[metric].sum()} vs {b[metric].sum()}; "
                  f"only Similar Songs {(a[metric] & ~b[metric]).sum()}, only the other {(b[metric] & ~a[metric]).sum()}")


def print_fold_recall(results):
    print(f"\n{'recall@50 by fold':38}" + "".join(f"{f'fold{n}':>8}" for n in range(1, N_FOLDS + 1)))
    for name, rows in results.items():
        print(f"{name:38}" + "".join(f"{v:8.1%}" for v in rows[:, 1]))


# ---------------------------------------------------------------- sanity checks

def base_title(key):
    """'artist :: title' without remix/version wording, to catch two versions of one song."""
    artist, title = key.split(" :: ", 1)
    return artist, re.sub(r"\b(remix|mix|edit|live|en vivo|acoustic|version|sped up|slowed)\b.*$", "", title).strip()


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{f' ({detail})' if detail else ''}")
    if not ok:
        raise SystemExit("Sanity check failed; the numbers can't be trusted.")


def sanity_checks(catalog, folds, split, results, lists, with_scorer):
    tracks = catalog["tracks"]
    key, source = tracks["track_key"].to_numpy(), tracks["source"].to_numpy()
    test = set(split.loc[split["split"] == "test", "track_key"])
    labels = artist_labels(tracks).to_numpy()
    print("Sanity checks:")

    check("test tracks are never queries, targets or candidates",
          all(not test.intersection(key[np.concatenate(list(f.values()))]) for f in folds))
    check("held-out tracks are candidates, queries are not",
          all(set(f["held"]) <= set(f["candidates"]) and not set(f["queries"]) & set(f["candidates"])
              for f in folds))
    check("no my_history rows among candidates",
          all("my_history" not in source[f["candidates"]] for f in folds))
    check("no two versions of one song on both sides",
          all(not {base_title(k) for k in key[f["held"]]} & {base_title(k) for k in key[f["queries"]]}
              for f in folds))

    # Random should land on the chance of drawing at least one of H in 10 picks without replacement
    expected = np.mean([1 - comb(len(f["candidates"]) - len(f["held"]), K) / comb(len(f["candidates"]), K)
                        for f in folds])
    measured = results["Random"][:, 0].mean()
    draws = RANDOM_SEEDS * sum(len(f["queries"]) for f in folds)
    tolerance = 4 * np.sqrt(expected * (1 - expected) / draws)
    check("random hit rate matches chance", abs(measured - expected) <= tolerance,
          f"measured {measured:.2%}, chance {expected:.2%} +/- {tolerance:.2%}")

    oracle, empty = [], []
    for f in folds:
        rest = f["candidates"][~np.isin(f["candidates"], f["held"])]
        cheat = np.concatenate([f["held"], rest])
        tops = [pick_top(cheat, labels, K, None) for _ in f["queries"]]
        oracle.append(hit_rate(tops, f["held"]))
        empty.append(hit_rate(tops, []))
    check("an oracle that puts H on top scores 100%", min(oracle) == 1.0)
    check("with nothing held out the hit rate is 0", max(empty) == 0.0)

    again, _ = evaluate_all(catalog, folds, with_scorer)  # fresh caches, same seeds
    check("same seed gives identical numbers",
          all(np.array_equal(results[name], again[name]) for name in results))

    weights, _ = artist_draws(tracks, folds)
    real = [np.ones((1, w.shape[1]), dtype=int) for w in weights]
    check("bootstrap on the real H reproduces the table",
          all(np.isclose(resampled_metrics(found_matrices(lists[name], folds), real)[metric][0],
                         results[name][:, column].mean())
              for name in lists for column, metric in enumerate(("hit@10", "recall@50"))))
    found = found_matrices(lists[CAPPED], folds)
    check("a method compared with itself differs by exactly 0",
          all(value == (0, 0, 0) for value in compare(found, found, weights).values()))


# ---------------------------------------------------------------- report

def print_table(results, folds, current_name, with_scorer):
    print(f"\nMean over {N_FOLDS} tuning folds "
          f"({len(folds[0]['queries'])}-{max(len(f['queries']) for f in folds)} queries, "
          f"{min(len(f['held']) for f in folds)}-{max(len(f['held']) for f in folds)} held out each)")
    print(f"{'method':38} {'hit@10':>7} {'fold range':>12} {'recall@50':>10} {'artists':>8} {'log list.':>9}")
    if not with_scorer:
        print(f"{current_name:38} {'not run: Last.fm data missing':>7}")
    for name, rows in results.items():
        hit, rec, artists, novelty = rows.mean(axis=0)
        spread = f"{rows[:, 0].min():.0%}-{rows[:, 0].max():.0%}"
        print(f"{name:38} {hit:7.1%} {spread:>12} {rec:10.1%} {artists:8.1f} {novelty:9.2f}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    block_network()
    catalog, history = load_data()
    tracks = catalog["tracks"]
    split = load_split(tracks, history)
    folds = make_folds(tracks, history, split)

    # Every non-test top track is a query in at least one fold
    query_ids = np.unique(np.concatenate([f["queries"] for f in folds]))
    have = sum(has_similar_tracks(tracks.loc[i]) for i in query_ids)
    with_scorer = have == len(query_ids)
    print(f"Last.fm similar tracks cached: {have}/{len(query_ids)} queries")

    results, lists = evaluate_all(catalog, folds, with_scorer)
    sanity_checks(catalog, folds, split, results, lists, with_scorer)
    scorer_name = f"Similar Songs {W_TRACK}/{W_ARTIST}/{W_POPULAR}"
    print_table(results, folds, scorer_name, with_scorer)
    print_fold_recall(results)
    if with_scorer:
        print_bootstrap(tracks, folds, lists, scorer_name)


if __name__ == "__main__":
    main()
