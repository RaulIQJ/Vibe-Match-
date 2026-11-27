"""How similar are two catalog artists? Blend Last.fm's co-listening score with shared (clean) tags."""
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import lastfm
from build_catalog import normalize
from tags import artist_tags

ARTISTS_CSV = "data/catalog/core_artists.csv"
SIMILAR_LIMIT = 100        # ask Last.fm for more neighbors than the builder did, so more catalog pairs connect
W_LASTFM, W_TAGS = 0.6, 0.4  # co-listening is the stronger signal; tags fill in when Last.fm has no link


def lastfm_matrix(names, verbose=True):
    """Square matrix of Last.fm 'match' (0-1) between every pair of catalog artists, 0 if not linked.

    Last.fm's lists aren't symmetric (A may list B but not the reverse), so take the larger of the two.
    """
    position = {normalize(n): i for i, n in enumerate(names)}
    matrix = np.zeros((len(names), len(names)))
    for i, name in enumerate(names):
        if verbose and i % 50 == 0:
            print(f"  Last.fm neighbors {i}/{len(names)}")
        for other, match in lastfm.similar_artists(name, limit=SIMILAR_LIMIT):
            j = position.get(normalize(other))
            if j is not None and j != i:
                matrix[i, j] = max(matrix[i, j], match)
    return np.maximum(matrix, matrix.T)


def tag_matrix(names, tags):
    """Cosine similarity of TF-IDF tag vectors.

    TF-IDF makes rare tags count more: sharing 'sierreno' (21 artists) says more than sharing 'rap' (92).
    The analyzer is told the tags are already a list, so it doesn't try to split them into words.
    """
    vectorizer = TfidfVectorizer(analyzer=lambda tag_list: tag_list)
    vectors = vectorizer.fit_transform([tags[n] for n in names])
    return cosine_similarity(vectors)


def artist_similarity(artists, verbose=True):
    """Return {'combined', 'lastfm', 'tags'}: three artist x artist tables (values 0-1).

    'combined' is what the recommender ranks by; the other two are kept so explanations can say why.
    """
    names = artists["artist"].tolist()
    lfm = lastfm_matrix(names, verbose)
    tag = tag_matrix(names, artist_tags(artists))

    combined = W_LASTFM * lfm + W_TAGS * tag
    np.fill_diagonal(combined, 1.0)
    return {key: pd.DataFrame(m, index=names, columns=names)
            for key, m in [("combined", combined), ("lastfm", lfm), ("tags", tag)]}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    artists = pd.read_csv(ARTISTS_CSV)
    sims = artist_similarity(artists)
    combined, lfm, tag = sims["combined"], sims["lastfm"], sims["tags"]

    n = len(artists)
    linked = (lfm.values > 0).sum(axis=1)
    print(f"\n{n} artists. Last.fm links {(lfm.values > 0).sum() // 2} of {n * (n - 1) // 2} pairs; "
          f"median artist links to {int(np.median(linked))} others, {int((linked == 0).sum())} link to none.")

    for name in ["Junior H", "Kai Banks", "Bad Bunny", "Drake"]:
        if name not in combined.index:
            continue
        top = combined[name].drop(name).nlargest(5)
        print(f"\nClosest to {name}:")
        for other, score in top.items():
            print(f"  {score:.2f}  {other:28} (last.fm {lfm.at[name, other]:.2f}, tags {tag.at[name, other]:.2f})")


if __name__ == "__main__":
    main()
