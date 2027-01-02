"""What my ratings say about the Daily Mixes. Plan: notes/DAILY_MIX_PLAN.md, section 5

Usage: python src/mix_results.py            stage 1: overall scores, once its 4 mixes are rated
       python src/mix_results.py --final    which method did better: once, when all 16 mixes are rated

Stage 1 shows nothing by source, by group or for new artists. --final refuses until all 16 mixes are rated. Then it counts once,
saves the result next to the database and locks my answers. Neither ever shows where a single song came from.
"""
import argparse
import os
import sys
from contextlib import closing
from datetime import date

import numpy as np
import pandas as pd

import mix_db
from build_catalog import normalize

# Decision 9. Score = likes / all rated songs, and "knew it" counts as rated
LIKE, DISLIKE = 7, 4  # new to me and 7 or higher; new to me and 4 or lower
PASS_SCORE = 0.40     # and more likes than dislikes
MIN_PER_SOURCE = 110  # fewer ratings than this for either source: one more mix per group, then count
RESAMPLES, SEED = 2000, 2027
METHODS = {"A": "rank fusion", "B": '"Same artist, capped"'}
KINDS = ["like", "neutral", "dislike", "knew it", "skipped"]


class NotYet(SystemExit):
    """Too early to show anything."""


# ---------------------------------------------------------------- counting

def kind(song):
    """What one answer counts as."""
    if song["skipped"]:
        return "skipped"
    if song["knew_it"]:
        return "knew it"
    return "like" if song["rating"] >= LIKE else "dislike" if song["rating"] <= DISLIKE else "neutral"


def answers(db, stages):
    """One row per song in these stages' mixes. Nothing about sources."""
    return pd.DataFrame([{"mix_id": m["mix_id"], "stage": m["stage"], "group": m["taste_group"], "track_key": s["track_key"],
                          "artist": normalize(s["artist"]), "kind": kind(s), "rating": s["rating"]}
                         for m in mix_db.get_mixes(db) if m["stage"] in stages for s in mix_db.get_songs(db, m["mix_id"])])


def count(songs):
    """How many songs of each kind, how many are rated, the score and the average rating."""
    found = songs["kind"].value_counts()
    n = {k: int(found.get(k, 0)) for k in KINDS}
    rated = len(songs) - n["skipped"]
    return {**n, "rated": rated, "score": n["like"] / rated if rated else 0.0,
            "average": songs.loc[songs["kind"] != "skipped", "rating"].mean()}


def good_enough(score, likes, dislikes):
    return score >= PASS_SCORE - 1e-9 and likes > dislikes  # the small margin is for rounding in 32/80 and the like


def average_mix(db, stages):
    return np.mean([m["mix_rating"] for m in mix_db.get_mixes(db) if m["stage"] in stages])


# ---------------------------------------------------------------- stage 1

def stage_1(db):
    """Overall scores of the first 4 mixes, and whether they pass."""
    mixes, planned = mix_db.get_mixes(db, mix_db.STAGE_1), mix_db.MIXES[mix_db.STAGE_1]
    rated = sum(mix_db.is_rated(db, m) for m in mixes)
    if rated < planned:
        raise NotYet(f"{rated} of stage 1's {planned} mixes are rated. Nothing is shown before all {planned} are.")
    songs = answers(db, [mix_db.STAGE_1])
    n = count(songs)
    if not n["rated"]:
        raise NotYet("Every song was skipped, so there's nothing to count.")
    margin = 1.96 * np.sqrt(n["score"] * (1 - n["score"]) / n["rated"])
    passed = good_enough(n["score"], n["like"], n["dislike"])
    return "\n".join([
        f"STAGE 1: {planned} mixes, {len(songs)} songs, {n['rated']} rated", "",
        f"  Score: {n['like']} likes of {n['rated']} rated songs = {n['score']:.1%} (give or take {margin * 100:.0f} points)",
        f"  Likes {n['like']}, neutral {n['neutral']}, dislikes {n['dislike']}, knew it {n['knew it']}, skipped {n['skipped']}",
        f"  {'PASSED' if passed else 'NOT PASSED'}: it needs at least {PASS_SCORE:.0%}, and more likes than dislikes", "",
        f"  Averages, which don't decide: {n['average']:.1f} per song, {average_mix(db, [mix_db.STAGE_1]):.1f} per whole mix", "",
        "The mixes are good enough to go on." if passed else "So don't automate the mixes yet.",
        "This says nothing about which method is better. That's stage 2, which is optional: 12 more mixes.",
        "  python src/daily_mix.py build --stage 2"])


# ---------------------------------------------------------------- the final result, by source

def with_sources(songs, sources):
    """Add where each song came from. `sources` can only come from mix_db.open_sources(), which checks that the test is over."""
    where = [sources[m]["songs"][key] for m, key in zip(songs["mix_id"], songs["track_key"])]
    return songs.assign(slot=[slot for slot, *_ in where], new_artist=[bool(new) for *_, new in where])


def too_few_ratings(songs):
    """Does either source have too few rated songs in the 16 planned mixes?"""
    rated = songs[(songs["kind"] != "skipped") & songs["stage"].isin(list(mix_db.MIXES))]
    return any((rated["slot"] == m).sum() < MIN_PER_SOURCE for m in METHODS)


def extra_round_needed(db):
    """Did skips leave too few ratings? Refuses to say before all 16 mixes are rated, and never says for which source."""
    return too_few_ratings(with_sources(answers(db, list(mix_db.MIXES)), mix_db.open_sources(db)))


def compare(songs):
    """Score of the songs only A picked minus those only B picked: (difference, low, high, artists).

    The 95% interval comes from a paired bootstrap: draw the artists again 2,000 times, and score both methods on the same draw.
    By artist, because songs by one artist are alike.
    """
    rated = songs[(songs["kind"] != "skipped") & songs["slot"].isin(list(METHODS))]
    artists, position = np.unique(rated["artist"], return_inverse=True)
    draws = np.random.default_rng(SEED).multinomial(len(artists), np.full(len(artists), 1 / len(artists)), size=RESAMPLES)
    score, resampled = {}, {}
    for m in METHODS:
        mine = (rated["slot"] == m).to_numpy()
        likes = np.bincount(position, mine & (rated["kind"] == "like").to_numpy(), len(artists))
        total = np.bincount(position, mine, len(artists))
        if not total.sum():
            raise NotYet("One source has no rated songs at all, so there's nothing to compare.")
        score[m] = likes.sum() / total.sum()
        with np.errstate(invalid="ignore"):  # a draw without any song of one method has no score
            resampled[m] = (draws @ likes) / (draws @ total)
    low, high = np.nanpercentile(resampled["A"] - resampled["B"], [2.5, 97.5])
    return score["A"] - score["B"], low, high, len(artists)


def choose_method(low, high):
    """Decision 8: without a clear difference, the simpler method wins."""
    if low > 0:
        return "A", "clearly better"
    return "B", "clearly better" if high < 0 else "no clear difference, and it's simpler"


def whole_list(songs, sources, method):
    """Score, likes and dislikes of a method's own list of 20, averaged over the mixes.

    A mix shows only some of that list, so each song counts for as many as it stands for: if 9 songs on the list were only this
    method's and 8 were shown, each counts 9/8. The same goes for the songs on both lists.
    """
    mine = songs[songs["slot"].isin([method, "both"]) & (songs["kind"] != "skipped")]
    shown = mine.groupby(["mix_id", "slot"])["kind"].transform("size")
    weight = pd.Series([sources[m]["listed"][slot] for m, slot in zip(mine["mix_id"], mine["slot"])], mine.index) / shown
    by_kind = weight.groupby(mine["kind"]).sum()
    likes, dislikes = by_kind.get("like", 0.0), by_kind.get("dislike", 0.0)
    return likes / weight.sum(), likes, dislikes


def result_table(rows):
    lines = [f"  {'':34} {'likes':>6} {'neutral':>8} {'dislikes':>9} {'knew it':>8} {'skipped':>8} {'score':>7} {'likes vs dislikes':>18} {'average':>8}"]
    for name, songs in rows:
        n = count(songs)
        sure = n["like"] + n["dislike"]
        score, average = (f"{n['score']:.1%}", f"{n['average']:.1f}") if n["rated"] else ("-", "-")
        lines.append(f"  {name:34} {n['like']:>6} {n['neutral']:>8} {n['dislike']:>9} {n['knew it']:>8} {n['skipped']:>8} {score:>7} "
                     f"{format(n['like'] / sure, '.1%') if sure else '-':>18} {average:>8}")
    return lines


def group_names():
    import taste_groups as tg  # slow to load, and only needed here
    return (tg.load_state() or {"names": {}})["names"]


def final(db):
    """The whole test, counted once. Later calls show the saved result again."""
    path = mix_db.result_path(db)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f"Already counted, so this is the saved result:\n\n{f.read().rstrip()}"

    sources = mix_db.open_sources(db)  # refuses until all 16 mixes are rated
    groups = sorted({m["taste_group"] for m in mix_db.get_mixes(db)})
    extra = mix_db.get_mixes(db, mix_db.EXTRA)
    if extra and sum(mix_db.is_rated(db, m) for m in extra) < len(groups):
        raise NotYet("The extra round has started, so its mixes must be built and rated too, one per group. Then count.")
    stages = [*mix_db.MIXES, mix_db.EXTRA]
    songs = with_sources(answers(db, stages), sources)
    if not extra and too_few_ratings(songs):
        raise NotYet(f"Too few ratings: after the skips, at least one source has fewer than {MIN_PER_SOURCE}. The plan adds one more mix per group "
                     "before counting:\n  python src/daily_mix.py build --stage 3")

    diff, low, high, artists = compare(songs)
    method, why = choose_method(low, high)
    score, likes, dislikes = whole_list(songs, sources, method)
    good = good_enough(score, likes, dislikes)
    missed = pd.Series([slot for s in sources.values() for slot in s["missed"].values()], dtype=object).value_counts()
    lost = {m: int(missed.get(m, 0)) for m in METHODS}
    names = group_names()

    lines = [f"BLIND TEST, counted once on {date.today().isoformat()}: {songs['mix_id'].nunique()} mixes, {len(songs)} songs", "",
             "Which method?",
             *result_table([(f"only {METHODS[m]}", songs[songs["slot"] == m]) for m in METHODS]),
             f"  Score difference: {diff * 100:+.1f} points [95%: {low * 100:+.1f} to {high * 100:+.1f}], {RESAMPLES:,} resamples of {artists} artists",
             f"  -> USE {METHODS[method]}: {why}.",
             f"  Picks that Spotify didn't have: {lost['A']} of {METHODS['A']}, {lost['B']} of {METHODS['B']}."]
    if max(lost.values()) >= 2 * min(lost.values()) + 10:
        lines.append(f"  Careful: {METHODS[max(lost, key=lost.get)]} lost many more picks, so more of its songs come from further down its list.")
    lines += ["", "Is that method good enough?",
              f"  Its own list of 20, songs on both lists included: score {score:.1%}, and {likes:.0f} likes against {dislikes:.0f} dislikes "
              "(each song shown stands for its part of the list)",
              f"  -> {'YES. The mixes can be automated with it' if good else 'NO. So do not automate the mixes yet'}: it needs at least {PASS_SCORE:.0%}, "
              "and more likes than dislikes.", "",
              "Reported, doesn't decide",
              *result_table([("on both lists", songs[songs["slot"] == "both"]), ("slots for new artists", songs[songs["slot"] == "new"]),
                             ("all songs by new artists", songs[songs["new_artist"]]), ("all songs", songs)])]
    for g in groups:
        here = songs[songs["group"] == g]
        lines += ["", f"Group {g}: {names.get(str(g)) or 'no name'}",
                  *result_table([("all songs", here), *((f"only {METHODS[m]}", here[here["slot"] == m]) for m in METHODS)])]
    lines += ["", f"Average rating of a whole mix: {average_mix(db, stages):.1f}"]
    text = "\n".join(lines)
    with open(path, "x", encoding="utf-8", newline="\n") as f:  # "x" refuses to overwrite an earlier result
        f.write(text + "\n")
    return f"{text}\n\nSaved to {path}. Answers are locked from now on."


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="show results by source: once, when all 16 mixes are rated")
    args = parser.parse_args()
    if not os.path.exists(mix_db.db_path()):
        raise SystemExit("There are no mixes yet. Build one with: python src/daily_mix.py build")
    with closing(mix_db.connect()) as db:
        print(final(db) if args.final else stage_1(db))


if __name__ == "__main__":
    main()
