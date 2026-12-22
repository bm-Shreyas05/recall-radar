"""Turn complaint text into defect groups. Never sees recall text when learning."""
import re
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

NAMES = set("""honda accord civic odyssey crv toyota camry corolla rav rav4 highlander nissan altima rogue
sentra ford escape explorer fusion focus chevrolet chevy malibu equinox cruze jeep cherokee grand hyundai
sonata elantra kia optima subaru outback chrysler fca gm general motors motor company america llc inc""".split())
# Form boilerplate that says nothing about the defect.
FORM = set("""contact owns owned stated states vehicle vehicles car failure failures mileage approximate
approximately manufacturer notified dealer dealership dealers unknown repaired diagnosed informed taken unavailable
available vin number make model year purchased mph miles drove problem issue recalling certain manufactured
affected remedy equipped consumer said told called""".split())
STOP = ENGLISH_STOP_WORDS | NAMES | FORM


def clean(text):
    return " ".join(w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in STOP)


class DefectGroups:
    def __init__(self, k, dims=150, seed=0):
        self.vec = TfidfVectorizer(min_df=20, max_df=0.3, sublinear_tf=True, max_features=15000, dtype=np.float32)
        self.svd = TruncatedSVD(dims, random_state=seed)
        self.km = MiniBatchKMeans(k, random_state=seed, n_init=5, batch_size=4096, max_iter=200)

    def embed(self, texts):
        return normalize(self.svd.transform(self.vec.transform(map(clean, texts)))).astype(np.float32)

    def fit(self, texts):
        return self.fit_vectors(self.fit_space(texts))

    def fit_space(self, texts):
        return normalize(self.svd.fit_transform(self.vec.fit_transform(map(clean, texts)))).astype(np.float32)

    def fit_vectors(self, E):
        self.km.fit(E)
        self.centers = normalize(self.km.cluster_centers_)
        return self

    def assign(self, E):
        return np.argmax(E @ self.centers.T, 1)

    def nearest(self, E, n=3):
        return np.argsort(-(E @ self.centers.T), 1)[:, :n]

    def words(self, n=6):
        W = self.svd.components_; names = self.vec.get_feature_names_out()
        return [" ".join(names[j] for j in np.argsort(-(c @ W))[:n]) for c in self.centers]
