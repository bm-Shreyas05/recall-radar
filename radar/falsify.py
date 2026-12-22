"""Is the learned ranking finding defects in specific cars, or only popular recall categories?
Development data only. 'shuffled' reassigns each recall to another model line within the same year."""
import sys, time
import numpy as np, pandas as pd
from radar import backtest as B, data as D
from radar.defects import DefectGroups
from radar.rank import NAMES, features, rank_alerts

SETS = {"all": list(range(9)), "no history": list(range(7)), "history only": [7, 8], "signal only": [0, 1, 2, 3]}


def main(k, seeds=(0, 1, 2, 3), perms=4, w=12):
    t0 = time.time(); c = D.complaints(D.DEV_END); r = D.recalls(D.DEV_END)
    lines = sorted(c.line.unique()); ms = B.months("2018-12"); E = B.ends(ms)
    lo = list(ms).index(pd.Period("2015-01", "M")); hi = int(sum(E + np.timedelta64(365, "D") <= D.DEV_END))
    dg = DefectGroups(60); V = dg.fit_space(c.text); R = dg.embed(r.summary + " " + r.component); rows = []
    for seed in seeds:
        g = DefectGroups(k, seed=seed); g.svd, g.vec = dg.svd, dg.vec; g.fit_vectors(V)
        a = g.assign(V); X = B.tensor(c, a, lines, k, len(ms)); links = g.nearest(R)
        _, O, P = B.alerts(X, lines, w, 1e-6, False)
        top = np.sort(np.bincount(links.ravel(), minlength=k))[::-1]
        print(f"seed {seed}: busiest 10% of groups take {top[:k//10].sum()/top.sum():.0%} of recall links")
        rng = np.random.default_rng(100 + seed)
        for j in range(-1, perms):
            q = r.copy()
            if j >= 0:
                q["line"] = q.groupby(q.date.dt.year).line.transform(lambda s: rng.permutation(s.to_numpy()))
            hit, el = B.truth(q, links, lines, k, E)
            F = features(c, a, X, O, P, q, links, lines, E, w)
            for name, cols in SETS.items():
                A, _ = rank_alerts(F[..., cols], O, hit, el, E, ms, range(2015, 2018), "logistic", 4)
                s = B.score(A, O, hit, el, lines, lo, hi, sims=1)
                rows.append((name, "shuffled" if j >= 0 else "real", s["lift"], s["lift_same_line"], s["hits"]))
    d = pd.DataFrame(rows, columns=["features", "recalls", "lift", "lift_same_line", "hits"])
    print(d.groupby(["features", "recalls"]).agg(lift=("lift", "mean"), lo=("lift", "min"), hi=("lift", "max"),
          same_line=("lift_same_line", "mean"), hits=("hits", "mean")).round(2).to_string(), f"\n{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main(int(sys.argv[1]))
