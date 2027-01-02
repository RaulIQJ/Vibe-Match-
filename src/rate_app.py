"""Rate the Daily Mixes, blind. Plan: notes/DAILY_MIX_PLAN.md, section 5

Usage: streamlit run src/rate_app.py

Every answer is saved the moment it's clicked, so the page can be closed at any time. It opens at the first song that still
needs an answer. It shows nothing about why a song is in the mix, and never reads the table that knows.
VIBEMATCH_PLAYER=0 leaves out Spotify's player and only shows the link.
"""
import html
import os
from contextlib import closing
from urllib.parse import quote

import streamlit as st

import mix_db

YES, NO = "Yes", "No"
SCALE = range(1, 11)
PLAYER = os.environ.get("VIBEMATCH_PLAYER", "1") != "0"


# ---------------------------------------------------------------- saving

def save(widget, mix_id, track_key=None, column=None):
    """Runs when an answer changes, before the page is drawn again. Without a track_key it's the whole-mix rating."""
    value = st.session_state[widget]
    if column == "knew_it":
        value = {YES: 1, NO: 0}.get(value)
    elif column == "skipped":
        value = int(value)
    elif column == "comment":
        value = value.strip() or None
    try:
        with closing(mix_db.connect()) as db:
            if track_key is None:
                mix_db.save_mix_rating(db, mix_id, value)
            else:
                mix_db.save_answer(db, mix_id, track_key, **{column: value})
    except mix_db.Locked as locked:  # the result was counted while this page was open
        st.session_state.problem = str(locked)


def remembered(widget, saved):
    """Let a widget start at my saved answer. Returns its key."""
    st.session_state.setdefault(widget, saved)
    return widget


# ---------------------------------------------------------------- moving around

def go_to(mix_id, position=None):
    st.session_state.mix_id, st.session_state.position = mix_id, position


def picked_mix():
    go_to(st.session_state.mix_picker)


def picked_song():
    st.session_state.position = st.session_state.song_picker


def first_open(songs):
    """The first song without an answer, or the first song if all have one."""
    return next((s["position"] for s in songs if not mix_db.is_answered(s)), 1)


# ---------------------------------------------------------------- the page

def show_song(mix, song, locked):
    where = f"{mix['mix_id']}-{song['position']}"
    args = {"mix_id": mix["mix_id"], "track_key": song["track_key"]}
    # html.escape: titles like '+57' or '$ave *me*' must appear exactly as they are
    st.html(f'<div style="font-size: 1.75rem; font-weight: 600; line-height: 1.25">{html.escape(song["title"])}</div>'
            f'<div style="font-size: 1.15rem; opacity: 0.75">{html.escape(song["artist"])}</div>')
    track = quote(song["spotify_id"], safe="")
    if PLAYER:
        st.iframe(f"https://open.spotify.com/embed/track/{track}", height=152)
    st.link_button("Open in Spotify", f"https://open.spotify.com/track/{track}")

    skipped = bool(song["skipped"])
    left, right = st.columns([2, 5])
    left.segmented_control("Did you know it before?", [YES, NO], key=remembered(f"knew-{where}", {1: YES, 0: NO}.get(song["knew_it"])),
                           on_change=save, args=(f"knew-{where}",), kwargs={**args, "column": "knew_it"}, disabled=skipped or locked,
                           help="Yes means you knew the song, whether or not you like it.")
    right.segmented_control("How much do you like it? (1 = not at all, 10 = love it)", SCALE, key=remembered(f"rating-{where}", song["rating"]),
                            on_change=save, args=(f"rating-{where}",), kwargs={**args, "column": "rating"}, disabled=skipped or locked)
    st.toggle("Skip: it won't play, or I can't tell", key=remembered(f"skip-{where}", skipped),
              on_change=save, args=(f"skip-{where}",), kwargs={**args, "column": "skipped"}, disabled=locked)
    st.text_input("Comment (optional)", key=remembered(f"comment-{where}", song["comment"] or ""),
                  on_change=save, args=(f"comment-{where}",), kwargs={**args, "column": "comment"}, disabled=locked)

    if skipped:
        st.caption("Saved as skipped. It won't count.")
    elif mix_db.is_answered(song):
        st.caption("Saved.")
    else:
        st.caption("It counts once both questions have an answer.")


def show_whole_mix(mix, mixes, songs, rated, locked):
    """The 1-10 for the whole mix, once every song has an answer."""
    left = sum(not mix_db.is_answered(s) for s in songs)
    if left:
        st.caption(f"{left} {'song still needs' if left == 1 else 'songs still need'} an answer. After the last one, you rate the whole mix here.")
        return
    widget = remembered(f"whole-{mix['mix_id']}", mix["mix_rating"])
    st.segmented_control(f"All songs have an answer. How good is mix {mix['mix_id']} as a whole? (1-10)", SCALE, key=widget,
                         on_change=save, args=(widget, mix["mix_id"]), disabled=locked)
    if mix["mix_rating"] is None:
        return
    st.success(f"Mix {mix['mix_id']} is done.")
    waiting = [m["mix_id"] for m in mixes if not rated[m["mix_id"]]]
    if waiting:
        st.button(f"Go to mix {waiting[0]}", type="primary", on_click=go_to, args=(waiting[0],))
    else:
        st.write("Every mix built so far is rated. To see where the test stands, run `python src/mix_results.py`")


def page():
    st.set_page_config(page_title="Rate the mixes", page_icon="🎧")
    st.subheader("Rate the mixes")
    if not os.path.exists(mix_db.db_path()):  # looking at the page shouldn't create an empty database
        st.info("There are no mixes yet. Build one with `python src/daily_mix.py build`")
        return
    with closing(mix_db.connect()) as db:
        mixes = [m for m in mix_db.get_mixes(db) if m["status"] == "ready"]
        rated = {m["mix_id"]: mix_db.is_rated(db, m) for m in mixes}
        if not mixes:
            st.info("There are no finished mixes yet. Build one with `python src/daily_mix.py build`")
            return
        by_id = {m["mix_id"]: m for m in mixes}
        if st.session_state.get("mix_id") not in by_id:
            go_to(next((n for n in by_id if not rated[n]), mixes[0]["mix_id"]))
        mix = by_id[st.session_state.mix_id]
        songs = mix_db.get_songs(db, mix["mix_id"])
        locked = os.path.exists(mix_db.result_path(db))

    if locked:
        st.warning("The final result is counted, so answers can't change anymore.")
    elif "problem" in st.session_state:
        st.error(st.session_state.pop("problem"))

    st.session_state.mix_picker = mix["mix_id"]  # set before it's drawn, so it always shows where we are
    st.segmented_control("Mix", list(by_id), key="mix_picker", on_change=picked_mix, required=True, label_visibility="collapsed",
                         format_func=lambda n: f"Mix {n} ✓" if rated[n] else f"Mix {n}")
    st.caption("Listen for at least 30 seconds, then answer both questions. Every click is saved right away, so you can stop whenever you want.")

    answered = {s["position"]: mix_db.is_answered(s) for s in songs}
    if st.session_state.get("position") not in answered:
        st.session_state.position = first_open(songs)
    position = st.session_state.position
    with st.container(border=True):
        show_song(mix, songs[position - 1], locked)
    back, forward = st.columns(2)
    back.button("← Previous song", on_click=go_to, args=(mix["mix_id"], position - 1), disabled=position == 1, width="stretch")
    forward.button("Next song →", on_click=go_to, args=(mix["mix_id"], position + 1), disabled=position == len(songs), width="stretch",
                   type="primary" if answered[position] else "secondary")
    st.session_state.song_picker = position
    st.pills(f"{sum(answered.values())} of {len(songs)} songs answered", list(answered), key="song_picker", on_change=picked_song, required=True,
             format_func=lambda n: f"{n} ✓" if answered[n] else str(n))
    st.divider()
    show_whole_mix(mix, mixes, songs, rated, locked)


if __name__ == "__main__":
    page()
