"""Defect groups from meaning vectors, plus the recall links used only for scoring."""
import hashlib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import normalize
from radar import embed
from radar.data import ROOT

CACHE = ROOT / "data" / "groups"


class Space:
    """Centres are learned from development data and reused unchanged later."""
    def fit(self, c_text, r_text):
        C, R = embed.embed(c_text), embed.embed(r_text)
        self.mc, self.mr = C.mean(0), R.mean(0)
        self.C, self.R = normalize(C - self.mc), normalize(R - self.mr)
        return self

    def complaints(self, texts): return normalize(embed.embed(texts) - self.mc)
    def recalls(self, texts): return normalize(embed.embed(texts) - self.mr)


class Groups:
    def __init__(self, space, k, seed):
        self.k, self.space = k, space
        f = CACHE / f"{hashlib.md5(space.C.tobytes()).hexdigest()[:12]}_{k}_{seed}.npy"
        if f.exists():
            self.centers = np.load(f)
        else:
            km = MiniBatchKMeans(k, random_state=seed, n_init=5, batch_size=4096, max_iter=200).fit(space.C)
            self.centers = normalize(km.cluster_centers_)
            CACHE.mkdir(parents=True, exist_ok=True); np.save(f, self.centers)
        self.a = self.assign(space.C); self.size = np.bincount(self.a, minlength=k)

    def assign(self, V): return np.argmax(V @ self.centers.T, 1)

    def link(self, R, n=3, near=50):
        S = R @ self.space.C.T; out = np.zeros((len(R), n), int)
        for i, s in enumerate(S):
            j = np.argpartition(-s, near)[:near]
            w = np.bincount(self.a[j], weights=np.maximum(s[j], 0), minlength=self.k)
            out[i] = np.argsort(-w / np.sqrt(self.size + 20))[:n]
        return out

    def example(self, g, texts):
        j = np.flatnonzero(self.a == g)
        return texts[j[np.argmax(self.space.C[j] @ self.centers[g])]] if len(j) else ""
