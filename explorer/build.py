"""Build data/radar.db: complaints grouped by defect, recalls, and how unusual each defect is for each car."""
import hashlib, json, re, sqlite3, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import optimize, stats
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import normalize
from radar import data as D, embed
from radar.backtest import FAMILY
from radar.defects import clean

DB = D.ROOT / "data" / "radar.db"
SQL = Path(__file__).parent / "sql"
K = 150
GROUPS = Path(__file__).parent / "groups.npz"
REVIEW = json.loads((Path(__file__).parent / "review.json").read_text(encoding="utf-8"))
STATES = "al|ak|az|ar|ca|co|ct|de|fl|ga|hi|id|il|in|ia|ks|ky|la|me|md|ma|mi|mn|ms|mo|mt|ne|nv|nh|nj|nm|ny|nc|nd|oh|ok|or|pa|ri|sc|sd|tn|tx|ut|vt|va|wa|wv|wi|wy"
PRIVATE = [(re.compile(p, re.I), r) for p, r in [
    (r"[\w.+-]+@[\w-]+\.[\w.]+", "[email removed]"), (r"(?:https?://|www\.)\S+", "[link removed]"),
    (r"(?:\+?1[-. ]?)?\(?\b\d{3}\)?[-. ]?\d{3}[-. ]\d{4}\b", "[phone removed]"),
    (r"\b(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-HJ-NPR-Z0-9]{11,17}\b", "[number removed]"),
    (rf"(?<![/\d-])\b\d{{2,5}} (?:[NSEW]\.? )?(?:[a-z]+ ){{1,3}}(?:street|st|avenue|ave|road|rd|boulevard|blvd|lane|ln|drive|dr|court|ct|highway|hwy)\b\.?(?: [a-z]{{1,2}}\b)*(?=,? [a-z]+(?: [a-z]+)?, (?:{STATES})\b)", "[address removed]"),
    (r"(?<![/\d-])\b\d{2,5} (?!(?:mph|mpg|mile|miles|minute|minutes|min|hour|hours|south|north|east|west|on|in|at|and|the|of|to|car|foot|feet|ft|year|years|day|days|degree|percent)\b)(?:[a-z]+ ){1,2}(?:street|avenue|boulevard|blvd|road)\b", "[address removed]")]]


def scrub(text):
    """Owners sometimes type contact details. They must never reach the website."""
    for p, r in PRIVATE: text = p.sub(r, text)
    return re.sub(r"\s+", " ", text).strip()


def cluster(V, k=K, seed=0):
    f = D.ROOT / "data" / "groups" / f"explorer_{hashlib.md5(V.tobytes()).hexdigest()[:12]}_{k}_{seed}.npy"
    if f.exists(): return np.load(f)
    km = MiniBatchKMeans(k, random_state=seed, n_init=3, batch_size=4096, max_iter=100).fit(V)
    f.parent.mkdir(parents=True, exist_ok=True); C = normalize(km.cluster_centers_); np.save(f, C); return C


def groups(V):
    """Group definitions live in the repository, so names and reviews stay attached to the same groups on newer data."""
    if GROUPS.exists():
        z = np.load(GROUPS); fine, to = z["fine"].astype(np.float32), z["to"]
    else:
        fine = cluster(V); to = fcluster(linkage(fine, "average", metric="cosine"), 0.25, "distance") - 1
        # 0.25 joins near-duplicates (three separate "shifter fault" groups, say). At 0.30 different problems start to mix.
        np.savez_compressed(GROUPS, fine=fine.astype(np.float16), to=to)
    to = to.copy()
    for first, *rest in REVIEW["join"]: to[np.isin(to, rest)] = first
    a = to[(V @ fine.T).argmax(1)]
    return a, np.stack([normalize(V[a == k].mean(0, keepdims=True))[0] if (a == k).any() else np.zeros(V.shape[1], V.dtype) for k in range(to.max() + 1)])


def shrink(obs, exp):
    """Gamma-Poisson shrinkage: pulls ratios built on few complaints towards the average.
    Returns the shrunk ratio and its lower 5% bound."""
    obs, exp = np.asarray(obs, float), np.maximum(np.asarray(exp, float), 1e-9)
    def nll(t):
        a, b = np.exp(t); return -stats.nbinom.logpmf(obs, a, b / (b + exp)).sum()
    a, b = np.exp(optimize.minimize(nll, [0, 0], method="Nelder-Mead").x)
    return (a + obs) / (b + exp), stats.gamma.ppf(0.05, a + obs, scale=1 / (b + exp))


def main():
    t0 = time.time()
    c = D.complaints(D.FETCHED, drop_aware=False); r = D.recalls(D.FETCHED)
    E = embed.embed(c.text.tolist()); mean = E.mean(0); V = normalize(E - mean)
    RE = embed.embed(r.summary.tolist()); RV = normalize(RE - RE.mean(0)); print(f"vectors {V.shape} {time.time()-t0:.0f}s", flush=True)
    a, C = groups(V); near = (V * C[a]).sum(1); print(f"groups {time.time()-t0:.0f}s", flush=True)
    np.savez(D.ROOT / "data" / "explorer_vectors.npz", V=V.astype(np.float16), mean=mean, C=C)
    words = []
    docs = c.text.map(clean)
    vocab = docs.str.split().explode(); g = pd.crosstab(vocab, pd.Series(a, index=c.index).reindex(vocab.index).to_numpy())
    g = g[g.sum(1) >= 100]; p = g / g.sum(); score = p * np.log(p.div(g.sum(1) / g.to_numpy().sum(), axis=0) + 1e-9)
    for k in range(len(C)): words.append(" ".join(score[k].nlargest(8).index) if k in score else "")
    # A recall is tied to the group holding most of its 50 closest complaints.
    link, sim = [], []
    for v in RV:
        s = V @ v; j = np.argpartition(-s, 50)[:50]; w = np.bincount(a[j], np.maximum(s[j], 0), len(C)) / np.sqrt(np.bincount(a, minlength=len(C)) + 20)
        k = int(w.argmax()); link.append(k); sim.append(float(np.sort(s[j][a[j] == k])[-3:].mean()))
    DB.unlink(missing_ok=True); db = sqlite3.connect(DB); db.executescript((SQL / "schema.sql").read_text())
    cars = c[["line", "make", "year"]].drop_duplicates().sort_values(["line", "year"]); car = {}
    for i, q in enumerate(cars.itertuples(), 1):
        car[q.line, q.year] = i; db.execute("INSERT INTO dim_car VALUES (?,?,?,?,?)", (i, q.line, q.make, FAMILY.get(q.make, q.make), q.year))
    parts = pd.DataFrame(dict(k=a, part=c.parts)).explode("part").dropna().groupby("k").part.agg(lambda x: x.value_counts().index[0])
    db.executemany("INSERT INTO dim_defect (defect_id, words, main_part) VALUES (?,?,?)", [(k, words[k], parts.get(k)) for k in np.unique(a).tolist()])
    db.executemany("INSERT INTO fact_complaint VALUES (?,?,?,?,?,?,?,?,?,?)",
        [(i, int(q.odi), car[q.line, q.year], int(k), q.filed.strftime("%Y-%m-%d"), int(q.crash), int(q.fire), int(q.hurt), round(float(s), 4), scrub(q.text))
         for i, (q, k, s) in enumerate(zip(c.itertuples(), a, near))])
    db.executemany("INSERT INTO fact_recall VALUES (?,?,?,?,?,?,?)", [(q.campaign, car[q.line, y], q.date.strftime("%Y-%m-%d"), q.part, q.summary, k, round(s, 4))
        for q, k, s in zip(r.itertuples(), link, sim) for y in sorted(q.years) if (q.line, y) in car])
    db.executescript((SQL / "marts.sql").read_text())
    m = pd.read_sql("SELECT line, defect_id, observed, expected FROM mart_unusual", db)
    m["ratio"], m["low"] = shrink(m.observed, m.expected)
    db.execute("ALTER TABLE mart_unusual ADD COLUMN ratio REAL"); db.execute("ALTER TABLE mart_unusual ADD COLUMN low REAL")
    db.executemany("UPDATE mart_unusual SET ratio=?, low=? WHERE line=? AND defect_id=?", list(zip(m.ratio, m.low, m.line, m.defect_id.tolist())))
    db.commit()
    assert db.execute("SELECT COUNT(*) FROM fact_complaint").fetchone()[0] == len(c) == m.observed.sum()
    print(f"{len(c):,} complaints, {len(car)} cars, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
