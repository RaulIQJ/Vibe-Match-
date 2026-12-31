"""Score the 20 held-back test songs, once. Rules: notes/EVAL_PLAN.md, "Test success rule".

Usage: python src/score_test.py --check    checks the test path and shows no test results
       python src/score_test.py --score    checks again, then scores; refuses to run a second time

Offline. It uses the split, the methods and the metric code from evaluate.py, so the test songs are
measured exactly like the folds were.
"""
import argparse
import os
import sys

import numpy as np

import evaluate as ev
from artist_similarity import W_LASTFM, W_TAGS
from similar_songs import W_ARTIST, W_POPULAR, W_TRACK, artist_labels

RESULT_TXT = "data/user/test_result.txt"  # holds song names, so it stays in the gitignored folder
FINAL_WEIGHTS = (0.5, 0.4, 0.1, 0.6, 0.4)
N_TEST = 20
FOLD_FOUND = (10, 2, 3)  # songs found on the 4 folds: Similar Songs, no track signal, same artist capped
MIN_MARGIN = 2           # Similar Songs must find this many more songs than each baseline
SCORER = f"Similar Songs {W_TRACK}/{W_ARTIST}/{W_POPULAR}"
METHODS = (SCORER, ev.NO_SIGNAL, ev.CAPPED)


def make_test_fold(tracks, history, split):
    """Same shape as a tuning fold: the test songs are hidden and every other top track is a query."""
    key = tracks["track_key"]
    test = set(split.loc[split["split"] == "test", "track_key"])
    mine = set(history["track_key"])
    allowed = ~key.isin(mine - test) & (tracks["source"] != "my_history")
    return {"held": np.flatnonzero(key.isin(test)),
            "queries": np.flatnonzero(key.isin(mine - test)),
            "candidates": np.flatnonzero(allowed)}


def measure(catalog, folds):
    """method name -> (metrics per fold, lists per fold). The one code path for both folds and test."""
    tracks = catalog["tracks"]
    labels = artist_labels(tracks).to_numpy()
    log_listeners = np.log1p(tracks["listeners"].to_numpy(dtype=float))
    methods = ev.make_methods(catalog, with_scorer=True)
    return {name: ev.evaluate_method(methods[name], folds, labels, log_listeners) for name in METHODS}


def count_found(results, folds):
    """method name -> how many held-out songs are in the merged top 50, over all the folds given."""
    return {name: int(ev.songs_found(ev.found_matrices(lists, folds))["recall@50"].sum())
            for name, (_, lists) in results.items()}


def run_checks(catalog, history, split, test_fold):
    """Stop at the first failure. Returns the test lists; nothing about which songs they contain is printed."""
    tracks = catalog["tracks"]
    key, source = tracks["track_key"].to_numpy(), tracks["source"].to_numpy()
    test = set(split.loc[split["split"] == "test", "track_key"])
    mine = set(history["track_key"])
    queries, candidates = set(key[test_fold["queries"]]), set(key[test_fold["candidates"]])

    ev.check("weights are the final ones", (W_TRACK, W_ARTIST, W_POPULAR, W_LASTFM, W_TAGS) == FINAL_WEIGHTS)

    ev.check("the test songs are never queries", len(test) == N_TEST and not test & queries,
             f"{len(test)} test songs")
    ev.check("no other version of a test song is a query (extra check)",
             not {ev.base_title(k) for k in test} & {ev.base_title(k) for k in queries})

    ev.check("all test songs are in the catalog", set(key[test_fold["held"]]) == test,
             f"{len(test_fold['held'])} rows")
    ev.check("all test songs can be recommended",
             test <= candidates and "my_history" not in source[test_fold["held"]])

    ev.check("every non-test top track is a query", queries == mine - test, f"{len(queries)} queries")
    ev.check("every query has its Last.fm list cached",
             all(ev.has_similar_tracks(tracks.loc[i]) for i in test_fold["queries"]))
    ev.check("no query or my_history row is a candidate",
             not candidates & queries and "my_history" not in source[test_fold["candidates"]])

    results = measure(catalog, [test_fold])
    allowed = set(test_fold["candidates"])
    ev.check("the test top 10 and top 50 lists contain only candidates",
             all(set(one) <= allowed
                 for _, lists in results.values() for one in lists[0]["tops"] + [lists[0]["pooled"]]))

    folds = ev.make_folds(tracks, history, split)
    found = count_found(measure(catalog, folds), folds)
    ev.check("the same code on the 4 folds gives the known counts",
             tuple(found[name] for name in METHODS) == FOLD_FOUND,
             ", ".join(f"{found[name]}" for name in METHODS) + " of 49")
    return results


def report(catalog, split, test_fold, results):
    """The result as text."""
    tracks = catalog["tracks"]
    stratum = dict(zip(split["track_key"], split["stratum"]))
    found = count_found(results, [test_fold])
    matrices = {name: ev.found_matrices(lists, [test_fold]) for name, (_, lists) in results.items()}
    weights, n_artists = ev.artist_draws(tracks, [test_fold])

    lines = [f"Test result: {len(test_fold['held'])} songs by {n_artists} artists, {len(test_fold['queries'])} queries",
             "", f"{'method':40} {'found in top 50':>15} {'hit@10':>8}"]
    for name, (rows, _) in results.items():
        lines.append(f"{name:40} {f'{found[name]} of {N_TEST}':>15} {rows[0, 0]:8.1%}")

    for name in METHODS:
        lines += ["", f"Songs found by {name}:"]
        hits = test_fold["held"][ev.songs_found(matrices[name])["recall@50"]]
        for i in hits:
            row = tracks.loc[i]
            single = " [artist's only usable song]" if stratum[row["track_key"]] == "single" else ""
            lines.append(f"  {row['track_name']} — {row['artist']}{single}")
        if not len(hits):
            lines.append("  none")

    lines += ["", f"recall@50 difference, paired bootstrap ({ev.RESAMPLES} resamples of artists):"]
    for other in METHODS[1:]:
        diff, low, high = ev.compare(matrices[SCORER], matrices[other], weights)["recall@50"]
        lines.append(f"  minus {other:40} {diff * 100:+5.1f} points  [95%: {low * 100:+.1f} to {high * 100:+.1f}]")

    margins = [found[SCORER] - found[other] for other in METHODS[1:]]
    verdict = ("SUCCESS: consistent with the fold results (not proof)" if min(margins) >= MIN_MARGIN
               else "NOT MET")
    lines += ["", f"Rule: at least {MIN_MARGIN} more songs than both baselines. "
                  f"Margins: {margins[0]:+d} and {margins[1]:+d}. {verdict}"]
    return "\n".join(lines)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--score", action="store_true")
    args = parser.parse_args()

    if args.score and os.path.exists(RESULT_TXT):
        raise SystemExit(f"The test songs were already scored; the result is in {RESULT_TXT}. It isn't re-run.")

    ev.block_network()
    catalog, history = ev.load_data()
    split = ev.load_split(catalog["tracks"], history)
    test_fold = make_test_fold(catalog["tracks"], history, split)

    print("Checks:")
    results = run_checks(catalog, history, split, test_fold)
    if args.check:
        print("All checks passed. No test results shown.")
        return

    text = report(catalog, split, test_fold, results)
    with open(RESULT_TXT, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
