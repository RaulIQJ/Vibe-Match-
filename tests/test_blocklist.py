"""Blocking: which titles count as versions of each other, and which catalog songs each rule blocks."""
import json
import os
import tempfile
import unittest

import pandas as pd

import tests  # noqa: F401  (sets up the path and blocks the internet)
import blocklist as bl
from build_catalog import normalize

SONG = bl.title_key("Cielo Roto")


def key(artist, title):
    return f"{normalize(artist)} :: {normalize(title)}"


def catalog(*songs):
    """Catalog rows from (title, artist) or (title, artist, spotify_id, isrc)."""
    rows = [(*s, None, None)[:4] for s in songs]
    table = pd.DataFrame(rows, columns=["track_name", "artist", "spotify_id", "isrc"])
    return table.assign(track_key=[key(a, t) for t, a in zip(table["track_name"], table["artist"])])


def library(*songs):
    """Library rows from (title, 'Main;Featured') or (title, artists, track_id, isrc)."""
    rows = [(*s, "", "")[:4] for s in songs]
    table = pd.DataFrame(rows, columns=["track_name", "artists", "track_id", "isrc"])
    table["artist"] = table["artists"].str.split(";").str[0]
    table["track_key"] = table["song_key"] = [key(a, t) for t, a in zip(table["track_name"], table["artist"])]
    return table


def top_tracks(*songs):
    return library(*songs)[["track_id", "track_name", "artist", "isrc", "track_key"]]


class Titles(unittest.TestCase):
    def test_every_version_i_listed_is_recognized(self):
        for title in ("Cielo Roto - Live", "Cielo Roto (Live)", "Cielo Roto - Live at the Foro Sol", "Cielo Roto (En Vivo)",
                      "Cielo Roto - En Vivo Desde Culiacán 2019", "Cielo Roto (En Directo)", "Cielo Roto (Acústico)",
                      "Cielo Roto - Versión Acústica", "Cielo Roto - Version Banda", "Cielo Roto (Versión Banda)", "Cielo Roto - Con Banda",
                      "Cielo Roto (Sesión)", "Cielo Roto - Sesiones en Casa", "Cielo Roto - Live Session", "Cielo Roto - Remix",
                      "Cielo Roto (DJ Alguien Remix)", "Cielo Roto Remix", "Cielo Roto - 2011 Remastered", "Cielo Roto - Remasterizado",
                      "Cielo Roto (Sped Up)", "Cielo Roto sped up", "Cielo Roto (feat. Alguien Más)", "Cielo Roto ft. Alguien, Otra",
                      "Cielo Roto (with Alguien)", "Cielo Roto [feat. Alguien] - Remix", "Cielo Roto (Remix) - En Vivo"):
            self.assertEqual(bl.title_key(title), SONG, title)

    def test_accents_case_and_punctuation_do_not_matter(self):
        for a, b in (("PIÉNSALO", "Piensalo"), ("Año Nuevo", "ano nuevo"), ("Don't Go", "Dont go"), ("S.O.S", "SOS"), ("¿Dónde?", "donde")):
            self.assertEqual(bl.title_key(a), bl.title_key(b))

    def test_ordinary_words_are_not_version_wording(self):
        for title in ("Live for You", "Long Live the King", "Time to Live", "Grab a Feat", "Melt Session #1", "Directo al Corazón",
                      "Mi Versión de la Historia", "Que Me Entierren Con la Banda", "Remix Exclusivo", "Undercover"):
            self.assertEqual(bl.title_key(title), bl.words(title), title)
        for title, left in (("Casa (Take Me Home)", "casa take me home"), ("Dos (Live Your Life)", "dos live your life"),
                            ("Tres (Te Quiero Ver)", "tres te quiero ver"), ("Cuatro (Light as a Feather)", "cuatro light as a feather"),
                            ("Cinco (Interlude)", "cinco interlude"), ("Seis - Parte 2", "seis parte 2")):
            self.assertEqual(bl.title_key(title), left)

    def test_different_titles_stay_different(self):
        for a, b in (("+57", "5-7"), ("Passion Fruit", "Passionfruit"), ("Cielo Roto", "Cielo Roto 2")):
            self.assertNotEqual(bl.title_key(a), bl.title_key(b))

    def test_titles_that_are_only_version_wording_or_symbols(self):
        self.assertEqual(bl.title_key("(Remix)"), "remix")
        self.assertEqual(bl.title_key("Live"), "live")
        self.assertNotEqual(bl.title_key("♡⸝⸝"), bl.title_key("⇀‸↼"))

    def test_artist_written_into_the_title(self):
        self.assertEqual(bl.title_key("Los Inventados, Otra - Cielo Roto (Official Video)", "Los Inventados"), SONG)


class Rules(unittest.TestCase):
    def setUp(self):
        self.kept = library(("Cielo Roto", "Los Inventados;Ana Ficticia", "id1", "ISRC1"), ("Calle Nueva (En Vivo)", "Los Inventados"))
        self.dropped = library(("Fiesta Ajena", "Grupo Prestado"))
        self.top = top_tracks(("Número Uno", "Ana Ficticia", "id9", "ISRC9"))
        self.none = pd.DataFrame(columns=["track_id", "track_name", "artist"])

    def rules(self, *songs, played=None):
        table = catalog(*songs)
        blocked = bl.find_blocked(table, self.kept, self.dropped, self.top, self.none if played is None else played)
        rule = dict(zip(blocked["track_key"], blocked["rule"]))
        return [rule.get(k) for k in table["track_key"]]

    def test_library_songs_and_top_tracks(self):
        self.assertEqual(self.rules(("CIELO ROTO", "Los Inventados"), ("Otro Nombre", "Quien Sea", "id1"),
                                    ("Otro Nombre 2", "Quien Sea", None, "ISRC9"), ("numero uno", "Ana Ficticia")), ["library"] * 4)

    def test_other_versions_by_the_same_artist_both_ways(self):
        self.assertEqual(self.rules(("Cielo Roto - Remix", "LOS INVENTADOS"), ("Calle Nueva", "Los Inventados")), ["version", "version"])

    def test_same_title_by_another_artist(self):
        self.assertEqual(self.rules(("Cielo Roto", "Ana Ficticia"), ("Cielo Roto", "Alguien Más"), ("Cielo Roto (En Vivo)", "Alguien Más 2")),
                         ["credited", "title", "title"])

    def test_songs_only_in_the_excluded_playlists(self):
        # Blocked for that artist only: another artist's song with the same title isn't mine
        self.assertEqual(self.rules(("Fiesta Ajena - Remix", "Grupo Prestado"), ("Fiesta Ajena", "Otro Grupo")), ["excluded", None])

    def test_everything_else_is_left_alone(self):
        self.assertEqual(self.rules(("Canción Nueva", "Los Inventados"), ("Cielo", "Ana Ficticia")), [None, None])

    def test_each_blocked_song_says_why(self):
        blocked = bl.find_blocked(catalog(("Cielo Roto - Remix", "Los Inventados")), self.kept, self.dropped, self.top, self.none)
        self.assertEqual(blocked["because"].tolist(), ["Cielo Roto — Los Inventados, Ana Ficticia"])

    def test_codes_of_songs_i_know(self):
        played = pd.DataFrame({"track_id": ["p1", ""], "track_name": ["X", "Y"], "artist": ["A", "B"]})
        self.assertEqual(bl.known_codes(self.kept, self.dropped, self.top, played), {"id1", "ISRC1", "id9", "ISRC9", "p1"})
        self.assertEqual(bl.codes([("aB", "us123"), (None, float("nan"))]), {"aB", "US123"})  # IDs care about case, ISRCs don't

    def test_one_version_of_each_title(self):
        table = catalog(("Sol (Remix)", "A"), ("Sol", "A"), ("Luna", "B"), ("LUNA", "C"), ("Mar", "D"))
        self.assertEqual(bl.one_version_each(table)["artist"].tolist(), ["A", "B", "D"])


class StreamingHistory(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def save(self, name, entries):
        path = os.path.join(self.folder, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(entries, f)

    def play(self, title, artist, ms, track_id):
        return {"ms_played": ms, "master_metadata_track_name": title, "master_metadata_album_artist_name": artist,
                "spotify_track_uri": f"spotify:track:{track_id}"}

    def test_no_files_means_nothing_played(self):
        self.assertTrue(bl.load_played(os.path.join(self.folder, "missing")).empty)

    def test_only_songs_played_for_30_seconds_in_one_go(self):
        self.save("sub/Streaming_History_Audio_2025.json", [
            self.play("Larga", "Ana Ficticia", 30_000, "p1"), self.play("Corta", "Ana Ficticia", 29_999, "p2"),
            self.play("Corta", "Ana Ficticia", 29_999, "p2"), self.play("Larga", "Ana Ficticia", 200_000, "p1"),
            {"ms_played": 900_000, "master_metadata_track_name": None, "master_metadata_album_artist_name": None}])  # a podcast
        played = bl.load_played(self.folder)
        self.assertEqual(played["track_name"].tolist(), ["Larga"])
        nothing = library(("Nada", "Nadie"))
        blocked = bl.find_blocked(catalog(("Larga - En Vivo", "Ana Ficticia"), ("Otro Título", "Quien Sea", "p1"), ("Corta", "Ana Ficticia"),
                                          ("Larga", "Otra Persona")), nothing, nothing, top_tracks(("Nada", "Nadie")), played)
        self.assertEqual(blocked["track_name"].tolist(), ["Larga - En Vivo", "Otro Título"])
        self.assertEqual(set(blocked["rule"]), {"played"})

    def test_the_wrong_kind_of_file_is_reported(self):
        self.save("StreamingHistory_music_0.json", [{"endTime": "2026-01-01 10:00", "artistName": "Ana", "trackName": "X", "msPlayed": 99999}])
        with self.assertRaises(SystemExit):
            bl.load_played(self.folder)


class Report(unittest.TestCase):
    def test_counts_and_at_most_15_examples_per_rule(self):
        mine = library(*[(f"Título {n}", "Los Inventados") for n in range(40)])
        table = catalog(*[(f"Título {n}", "Otra Banda") for n in range(40)], ("Título 3 (Remix)", "Los Inventados"), ("Libre", "X"), ("Libre", "Y"))
        empty = library()
        blocked = bl.find_blocked(table, mine, empty, top_tracks(), pd.DataFrame(columns=["track_id", "track_name", "artist"]))
        text = bl.report(table, blocked, 0)
        self.assertIn(f"| {bl.RULES['title']} | 40 |", text)
        self.assertIn(f"| {bl.RULES['version']} | 1 |", text)
        self.assertIn("**2** of 43 catalog songs", text)
        section = text.split(f"## {bl.RULES['title']}: 40")[1].split("\n## ")[0]
        self.assertEqual(section.count("— Otra Banda |"), 15)
        self.assertIn("| Libre — Y | Libre — X |", text)  # the less popular of two songs with one title


if __name__ == "__main__":
    unittest.main()
