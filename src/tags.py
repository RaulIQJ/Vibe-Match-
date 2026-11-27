"""Clean Last.fm tags: merge spelling variants, drop junk, and keep only tags shared by 2+ artists."""
import re
import sys
import unicodedata
from collections import Counter

import pandas as pd

ARTISTS_CSV = "data/catalog/core_artists.csv"
MIN_ARTISTS_PER_TAG = 2  # a tag on just one artist can't make two artists look similar

# Variant -> one canonical spelling. Keys are written after basic cleanup (no accents, no hyphens).
ALIASES = {
    "hip hop rap": "hip hop", "rhythm and blues": "rnb", "r and b": "rnb",
    "corrido": "corridos", "corrido tumbado": "corridos tumbados", "corrudos tumbados": "corridos tumbados",
    "belico": "corridos belicos", "narco corrido": "narcocorridos", "narco corridos": "narcocorridos",
    "regional mexicano": "regional mexican", "regional": "regional mexican",
    "mexican": "mexico", "reggaeton mexicano": "reggaeton",
    "usa": "usa", "united states": "usa", "us": "usa", "america": "usa", "american": "usa",
    "canadian": "canada", "colombian": "colombia", "venezuelan": "venezuela", "artista venezolano": "venezuela",
    "british": "uk", "espanol": "spanish", "latino": "latin",
    "boleros": "bolero", "baladas": "balada",
    "jazz hop": "jazz rap", "jazz hip hop": "jazz rap",
    "trap latino": "latin trap", "west coast": "west coast rap", "east coast": "east coast rap",
    "fucking swag": "swag",
}

# Tags that describe a listener's opinion or library, not the music
JUNK = {
    "all", "seen live", "noise", "mierda", "stupid", "retarded", "yeah", "goat", "merge", "en preparacion",
    "6 stars", "sexy", "catchy", "good music", "favorites", "producer", "djs", "beats", "loops",
    "2020s", "20s", "gone too soon", "vintage", "porno corridos", "porno gay", "male vocalists",
}
JUNK_PATTERNS = re.compile(r"lidarr|approved|i want to|real trampa")


def clean_tag(tag):
    """One raw tag -> its canonical form, or None if it's junk.

    'México' -> 'mexico', 'hip-hop' -> 'hip hop', 'R&B' -> 'rnb', 'corrido' -> 'corridos', 'stupid' -> None.
    """
    text = unicodedata.normalize("NFKD", str(tag))
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold()
    text = text.replace("r&b", "rnb").replace("&", " and ")
    text = " ".join(re.sub(r"[-_/]", " ", text).split())
    text = ALIASES.get(text, text)
    if not text or text in JUNK or JUNK_PATTERNS.search(text):
        return None
    return text


def clean_tags(tag_string):
    """'Hip-Hop;hip hop;rap;stupid' -> ['hip hop', 'rap']. Keeps Last.fm's order (strongest tag first)."""
    if not isinstance(tag_string, str):
        return []
    cleaned = (clean_tag(t) for t in tag_string.split(";"))
    return list(dict.fromkeys(t for t in cleaned if t))  # dict.fromkeys = de-duplicate, keep order


def shared_vocabulary(tag_lists, min_artists=MIN_ARTISTS_PER_TAG):
    """The tags worth keeping: those that appear on at least `min_artists` artists."""
    counts = Counter(tag for tags in tag_lists for tag in set(tags))
    return {tag for tag, n in counts.items() if n >= min_artists}


def artist_tags(artists):
    """artist name -> list of clean, shared tags. This is what the recommender uses."""
    cleaned = artists["tags"].map(clean_tags)
    vocab = shared_vocabulary(cleaned)
    return {name: [t for t in tags if t in vocab] for name, tags in zip(artists["artist"], cleaned)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    artists = pd.read_csv(ARTISTS_CSV)

    raw = Counter(t for s in artists["tags"].dropna() for t in s.split(";"))
    tags = artist_tags(artists)
    clean = Counter(t for ts in tags.values() for t in ts)

    print(f"Raw tags:   {len(raw)} distinct")
    print(f"Clean tags: {len(clean)} distinct (merged variants, dropped junk and one-artist tags)")
    print(f"Artists left with no tags: {sum(1 for ts in tags.values() if not ts)}/{len(tags)}")
    print("\nMost common:", ", ".join(f"{t} ({n})" for t, n in clean.most_common(20)))

    print("\nBefore -> after, a few artists:")
    for name in artists["artist"].head(3).tolist() + ["Tito Double P", "Grupo Marca Registrada"]:
        before = artists.loc[artists["artist"] == name, "tags"].iloc[0]
        print(f"  {name}\n    {before}\n    -> {';'.join(tags[name])}")


if __name__ == "__main__":
    main()
