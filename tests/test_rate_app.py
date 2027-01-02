"""The rating page, clicked through without a browser, on made-up mixes in a temporary database."""
import logging
import os
import re
import tempfile
import unittest
from contextlib import closing
from unittest import mock

from streamlit.testing.v1 import AppTest

from tests import ROOT
from tests.made_up import add_mix, rate_mix
import mix_db

logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").disabled = True  # it warns that there's no browser
APP = os.path.join(ROOT, "src", "rate_app.py")
SLOTS = ["A", "B", "both", "new"]


class Page(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "test.db")
        patch = mock.patch.dict(os.environ, {"VIBEMATCH_DB": self.path, "VIBEMATCH_PLAYER": "0"})
        patch.start()
        self.addCleanup(patch.stop)

    def mixes(self, n=2):
        with closing(mix_db.connect()) as db:
            return [add_mix(db, group=i + 1, slots=SLOTS)["mix_id"] for i in range(n)]

    def open(self):
        """A new visit to the page, as after closing the browser."""
        page = AppTest.from_file(APP, default_timeout=30).run()
        self.assertFalse(page.exception)
        return page

    def songs(self, mix_id=1):
        with closing(mix_db.connect()) as db:
            return [dict(s) for s in mix_db.get_songs(db, mix_id)]

    def mix(self, mix_id=1):
        with closing(mix_db.connect()) as db:
            return dict(mix_db.get_mix(db, mix_id))

    @staticmethod
    def widget(page, kind, start):
        """The one widget of this kind whose key starts with `start`."""
        found = [w for w in getattr(page, kind) if (w.key or "").startswith(start)]
        assert len(found) == 1, f"{len(found)} widgets for {start}"
        return found[0]

    def click(self, page, kind, start, value):
        self.widget(page, kind, start).set_value(value).run()
        self.assertFalse(page.exception)

    def press(self, page, label):
        next(b for b in page.button if label in b.label).click().run()
        self.assertFalse(page.exception)

    @staticmethod
    def text(page):
        """Everything the page says."""
        parts = [str(getattr(e, name, "") or "") for e in page.main for name in ("value", "label", "body", "help", "url", "text", "options")]
        return "\n".join(parts)

    def answer(self, page, knew, rating):
        self.click(page, "segmented_control", "knew-", knew)
        self.click(page, "segmented_control", "rating-", rating)


class Rating(Page):
    def test_shows_title_artist_and_link(self):
        self.mixes()
        page, song = self.open(), self.songs()[0]
        text = self.text(page)
        self.assertIn(song["title"], text)
        self.assertIn(song["artist"], text)
        self.assertEqual([b.url for b in page.get("link_button")], [f"https://open.spotify.com/track/{song['spotify_id']}"])

    def test_every_click_is_saved_right_away(self):
        self.mixes()
        page = self.open()
        self.click(page, "segmented_control", "knew-", "No")
        self.assertEqual((self.songs()[0]["knew_it"], self.songs()[0]["rating"]), (0, None))
        self.click(page, "segmented_control", "rating-", 8)
        self.click(page, "text_input", "comment-", "  me gusta ")
        self.assertEqual([self.songs()[0][c] for c in ("knew_it", "rating", "skipped", "comment")], [0, 8, 0, "me gusta"])
        self.click(page, "segmented_control", "rating-", 3)  # changing my mind
        self.click(page, "segmented_control", "knew-", "Yes")
        self.assertEqual([self.songs()[0][c] for c in ("knew_it", "rating")], [1, 3])
        self.click(page, "segmented_control", "rating-", None)  # clicking an answer again removes it
        self.assertIsNone(self.songs()[0]["rating"])

    def test_stop_and_continue(self):
        self.mixes()
        page = self.open()
        self.answer(page, "No", 9)
        self.press(page, "Next song")
        self.click(page, "toggle", "skip-", True)
        page = self.open()
        self.assertIn(self.songs()[2]["title"], self.text(page))  # the first song without an answer
        self.assertIn("2 of 4 songs answered", self.text(page))
        self.press(page, "Previous song")
        self.assertTrue(self.widget(page, "toggle", "skip-").value)
        self.press(page, "Previous song")
        self.assertEqual(self.widget(page, "segmented_control", "rating-").value, 9)
        self.assertEqual(self.widget(page, "segmented_control", "knew-").value, "No")

    def test_a_half_answered_song_is_still_open(self):
        self.mixes()
        page = self.open()
        self.click(page, "segmented_control", "rating-", 9)
        self.press(page, "Next song")
        self.assertIn(self.songs()[0]["title"], self.text(self.open()))

    def test_skip_keeps_the_other_answers_but_wins(self):
        self.mixes()
        page = self.open()
        self.answer(page, "No", 9)
        self.click(page, "toggle", "skip-", True)
        self.assertTrue(self.widget(page, "segmented_control", "rating-").disabled)
        self.assertEqual([self.songs()[0][c] for c in ("rating", "skipped")], [9, 1])
        self.click(page, "toggle", "skip-", False)
        self.assertEqual([self.songs()[0][c] for c in ("rating", "skipped")], [9, 0])

    def test_the_whole_mix_is_rated_last_and_then_the_next_mix_follows(self):
        self.mixes()
        page = self.open()
        for n in range(4):
            self.assertFalse([w for w in page.segmented_control if w.key.startswith("whole-")])
            self.answer(page, "No", n + 5)
            if n < 3:
                self.press(page, "Next song")
        self.click(page, "segmented_control", "whole-", 7)
        self.assertEqual(self.mix()["mix_rating"], 7)
        self.press(page, "Go to mix 2")
        self.assertIn(self.songs(2)[0]["title"], self.text(page))
        self.assertIn(self.songs(2)[0]["title"], self.text(self.open()))  # a new visit starts there too

    def test_jumping_to_a_song_or_a_mix(self):
        self.mixes()
        page = self.open()
        self.click(page, "pills", "song_picker", 3)
        self.assertIn(self.songs()[2]["title"], self.text(page))
        self.answer(page, "Yes", 2)
        self.assertEqual(page.session_state.position, 3)  # answering doesn't move me
        self.click(page, "segmented_control", "mix_picker", 2)
        self.assertIn(self.songs(2)[0]["title"], self.text(page))

    def test_titles_appear_exactly_as_they_are(self):
        with closing(mix_db.connect()) as db:
            add_mix(db, songs=1, title="<b>*$ave* :red[me]_ & co</b>")
        body = next(e.body for e in self.open().get("html"))
        self.assertIn("&lt;b&gt;*$ave* :red[me]_ &amp; co&lt;/b&gt;", body)

    def test_no_mixes_yet(self):
        self.assertIn("no mixes yet", self.text(self.open()))
        self.assertFalse(os.path.exists(self.path))  # looking doesn't create a database
        with closing(mix_db.connect()) as db:
            mix_db.start_mix(db, 1, 1, "2027-01-01", "test")
        self.assertIn("no finished mixes", self.text(self.open()))

    def test_locked_after_the_final_result(self):
        self.mixes()
        page = self.open()
        with open(os.path.join(os.path.dirname(self.path), "mix_result.txt"), "w") as f:
            f.write("counted")
        self.click(page, "segmented_control", "rating-", 9)  # the page was still open
        self.assertIsNone(self.songs()[0]["rating"])
        self.assertIn("can't change anymore", self.text(page))
        self.assertTrue(all(w.disabled for w in page.segmented_control if w.key.startswith(("knew", "rating"))))

    def test_the_player_can_be_switched_on(self):
        self.mixes()
        self.assertFalse(self.open().get("iframe"))
        with mock.patch.dict(os.environ, {"VIBEMATCH_PLAYER": "1"}):
            players = self.open().get("iframe")
        self.assertEqual([p.proto.src for p in players], [f"https://open.spotify.com/embed/track/{self.songs()[0]['spotify_id']}"])


class Blind(Page):
    """Nothing on the page, and nothing the page reads, says where a song came from."""

    def test_the_page_never_reads_the_sources(self):
        self.mixes()
        statements, connect = [], mix_db.connect

        def watched(path=None):
            db = connect(path)
            db.set_trace_callback(statements.append)
            return db
        with mock.patch.object(mix_db, "connect", watched), mock.patch.object(mix_db, "unseal", side_effect=AssertionError("sources were read")):
            page = self.open()
            for n in range(4):
                self.answer(page, "No", 7)
                if n < 3:
                    self.press(page, "Next song")
            self.click(page, "segmented_control", "whole-", 7)
        self.assertGreater(len(statements), 20)
        self.assertFalse([s for s in statements if "mix_sources" in s or "sealed" in s])

    def test_the_page_says_nothing_about_sources_or_scores(self):
        self.mixes(4)
        with closing(mix_db.connect()) as db:
            for n in (1, 2, 3, 4):
                rate_mix(db, n)
        page = self.open()
        texts = [self.text(page)]
        for n in (2, 3, 4):
            self.click(page, "pills", "song_picker", n)
            texts.append(self.text(page))
        for text in texts:
            for song in self.songs():
                text = text.replace(song["title"], "").replace(song["artist"], "")
            self.assertIsNone(re.search(r"(?i)\b(source|method|slot|both lists|new artist|similar|capped|fusion|rank|group|why|score|like rate|stage)\b", text))
            self.assertIsNone(re.search(r"\b(A|B)\b", text))


if __name__ == "__main__":
    unittest.main()
