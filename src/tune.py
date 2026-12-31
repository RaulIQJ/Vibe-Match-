"""Tune the Similar Songs weights with nested folds. Prints a recommendation; changes no weights.

Usage: python src/tune.py          (rules: notes/EVAL_PLAN.md, "Tuning rules")

Offline, and like evaluate.py it never uses the 20 test tracks.

Nested folds: pick the config on 3 folds, score it on the 4th, rotate. The score then comes from songs the
choice didn't aim at, so it isn't just "the best of 64 tries".
"""
import sys

import numpy as np

import evaluate as ev
from artist_similarity import W_LASTFM, W_TAGS
from similar_songs import (MAX_PER_ARTIST, W_ARTIST, W_POPULAR, W_TRACK, artist_labels, score_tracks)

# A config is (track, artist, popularity, lastfm, tags)
CURRENT = (W_TRACK, W_ARTIST, W_POPULAR, W_LASTFM, W_TAGS)
STEPS = 5                                                  # song weights in steps of 1/5 = 0.2
LASTFM_TAGS = [(0.3, 0.7), (0.6, 0.4), (0.9, 0.1)]
MIN_GAIN = 3                                               # extra songs needed to recommend a change


def make_grid():
    """21 song-weight combos x 3 Last.fm/tags splits, plus the current weights (not on the 0.2 grid)."""
    grid = [(t / STEPS, a / STEPS, (STEPS - t - a) / STEPS, lf, tg)
            for t in range(STEPS + 1) for a in range(STEPS + 1 - t) for lf, tg in LASTFM_TAGS]
    return grid if CURRENT in grid else grid + [CURRENT]


def choose(totals):
    """Best config by songs found, and how many tied. Ties go to the current weights, else the closest to them."""
    best = max(totals.values())
    tied = [c for c, n in totals.items() if n == best]

    def closeness(c):
        distance = round(sum(abs(x - y) for x, y in zip(c, CURRENT)), 9)
        return distance, c[2], c[0], c[3]  # then lower popularity, track, Last.fm weight

    return min(tied, key=closeness), len(tied), best


def describe(c):
    return f"{c[0]:.1f}/{c[1]:.1f}/{c[2]:.1f}, {c[3]:.1f}/{c[4]:.1f}"


def run_grid(catalog, folds):
    """config -> (metrics per fold, lists per fold), measured by evaluate.py's own code."""
    tracks, sims = catalog["tracks"], catalog["sims"]
    labels = artist_labels(tracks).to_numpy()
    log_listeners = np.log1p(tracks["listeners"].to_numpy(dtype=float))
    popularity = tracks["popularity"].to_numpy()

    # The parts of the score that don't depend on the weights, worked out once per query
    queries = np.unique(np.concatenate([f["queries"] for f in folds]))
    parts = {}
    for q in queries:
        query = tracks.loc[q]
        qa = query["catalog_artist"]
        _, match = score_tracks(catalog, query)
        lastfm_sim, tag_sim = (
            tracks["catalog_artist"].map(sims[key][qa]).fillna(0.0).to_numpy() if qa else 0.0
            for key in ("lastfm", "tags"))
        same = (tracks["catalog_artist"] == qa).to_numpy() & bool(qa)  # artist similarity is 1 to itself
        parts[q] = match.to_numpy(), lastfm_sim, tag_sim, same

    def method(c):
        wt, wa, wp, wlf, wtg = c

        def score(q):
            match, lastfm_sim, tag_sim, same = parts[q]
            artist_sim = np.where(same, 1.0, wlf * lastfm_sim + wtg * tag_sim)
            return wt * match + wa * artist_sim + wp * popularity

        return {"score": score, "cap": MAX_PER_ARTIST,
                "order": lambda q, candidates: ev.rank(score(q), candidates)}

    return {c: ev.evaluate_method(method(c), folds, labels, log_listeners) for c in make_grid()}


def check_current(catalog, folds, mine):
    """The current weights must give exactly what evaluate.py gives, or the grid isn't measuring the app."""
    labels = artist_labels(catalog["tracks"]).to_numpy()
    log_listeners = np.log1p(catalog["tracks"]["listeners"].to_numpy(dtype=float))
    name = f"Similar Songs {W_TRACK}/{W_ARTIST}/{W_POPULAR}"
    rows, lists = ev.evaluate_method(ev.make_methods(catalog, True)[name], folds, labels, log_listeners)
    same = (np.array_equal(rows, mine[0])
            and all(a["tops"] == b["tops"] and np.array_equal(a["pooled"], b["pooled"])
                    for a, b in zip(lists, mine[1])))
    if not same:
        raise SystemExit("The current weights don't reproduce evaluate.py. Don't trust the grid.")
    print("Check passed: the current weights give the same top 10 and top 50 lists as evaluate.py.")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ev.block_network()
    catalog, history = ev.load_data()
    tracks = catalog["tracks"]
    folds = ev.make_folds(tracks, history, ev.load_split(tracks, history))

    results = run_grid(catalog, folds)
    check_current(catalog, folds, results[CURRENT])

    # found[config] = songs found in the pooled top 50, per fold
    found = {c: [int(np.isin(f["held"], fold_lists["pooled"]).sum()) for f, fold_lists in zip(folds, lists)]
             for c, (_, lists) in results.items()}
    n_songs = sum(len(f["held"]) for f in folds)

    print(f"\n{len(results)} configs (track/artist/popularity, Last.fm/tags). Current: {describe(CURRENT)}")
    print(f"\nNested folds: chosen on the other 3, scored on this one")
    print(f"{'fold':>5} {'held':>5}  {'chosen weights':20} {'tied':>4}  {'on 3 folds':>12}  "
          f"{'found: tuned':>12} {'current':>7}  {'hit@10: tuned':>13} {'current':>7}")
    chosen = []
    for n, fold in enumerate(folds):
        totals = {c: sum(v) - v[n] for c, v in found.items()}
        best, ties, score = choose(totals)
        chosen.append(best)
        print(f"{n + 1:>5} {len(fold['held']):>5}  {describe(best):20} {ties:>4}  {score:>3} vs {totals[CURRENT]:<5}"
              f"  {found[best][n]:>12} {found[CURRENT][n]:>7}  "
              f"{results[best][0][n, 0]:>13.1%} {results[CURRENT][0][n, 0]:>7.1%}")

    tuned_found = sum(found[c][n] for n, c in enumerate(chosen))
    current_found = sum(found[CURRENT])
    tuned_hit = np.mean([results[c][0][n, 0] for n, c in enumerate(chosen)])
    current_hit = results[CURRENT][0][:, 0].mean()
    print(f"{'all':>5} {n_songs:>5}  {'':20} {'':4}  {'':12}  {tuned_found:>12} {current_found:>7}  "
          f"{tuned_hit:>13.1%} {current_hit:>7.1%}")

    # Paired bootstrap, tuned vs current: each fold uses the lists of the config chosen for it
    weights, _ = ev.artist_draws(tracks, folds)
    tuned_lists = [results[c][1][n] for n, c in enumerate(chosen)]
    diff, low, high = ev.compare(ev.found_matrices(tuned_lists, folds),
                                 ev.found_matrices(results[CURRENT][1], folds), weights)["hit@10"]
    print(f"\nhit@10, tuned minus current: {diff * 100:+.1f} points [95%: {low * 100:+.1f} to {high * 100:+.1f}]")

    all_folds = {c: sum(v) for c, v in found.items()}
    candidate, ties, score = choose(all_folds)
    print(f"\nBest on all 4 folds together: {describe(candidate)} finds {score}/{n_songs} "
          f"(optimistic: chosen on these folds), hit@10 {results[candidate][0][:, 0].mean():.1%}; "
          f"{ties} tied for best")

    enough, dropped = tuned_found >= current_found + MIN_GAIN, high < 0
    print(f"\nNested gain: {tuned_found - current_found:+d} songs (need +{MIN_GAIN}); "
          f"hit@10 {'clearly drops' if dropped else 'does not clearly drop'}.")
    print(f"Recommendation: {'change to ' + describe(candidate) if enough and not dropped else 'keep ' + describe(CURRENT)}")


if __name__ == "__main__":
    main()
