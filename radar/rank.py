"""Learned ranking: which unusual defect groups tend to be followed by a recall?
Walk-forward only: a model scoring year Y is trained on months whose one-year outcome was known before Y."""
import sys, time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from radar import backtest as B, data as D
from radar.defects import DefectGroups

NAMES = ["excess", "surprise", "volume", "growth", "crash", "fire", "hurt", "group recall history", "line recall history"]


def features(c, a, X, O, P, r, links, lines, E, w):
    k, T = X.shape[1], X.shape[2]
    _, prev = B.trailing(X, w)
    N = O.sum(1, keepdims=True); share = (O.sum(0) + .5) / (O.sum((0, 1)) + .5 * k)
    f = [np.log((O + .5) / (N * share + .5)), np.minimum(-np.log10(np.maximum(P, 1e-30)), 30),
         np.log(O + 1), np.log((O + .5) / (prev + .5))]
    for col in ("crash", "fire", "hurt"):
        m = c[col].to_numpy(); Y, _ = B.trailing(B.tensor(c[m], a[m], lines, k, T), w)
        f.append((Y + .1) / (O + 1))
    # Known at the time: first recalls received up to the end of month t, on any line / on this line.
    G = np.zeros((k, T)); L = np.zeros((len(lines), T)); li = pd.Index(lines).get_indexer(r.line)
    for q, i, gs in zip(r.itertuples(), li, links):
        if q.first:
            past = (q.date <= E); L[i] += past
            for g in gs: G[g] += past
    f += [np.broadcast_to(np.log1p(G)[None], O.shape), np.broadcast_to(np.log1p(L)[:, None], O.shape)]
    return np.stack(f, -1)


def model(kind):
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=80, min_samples_leaf=200, random_state=0)


def rank_alerts(F, O, hit, eligible, E, ms, years, kind, per_month, min_n=5, quiet=12):
    A = np.zeros(O.shape, bool); ok = (O >= min_n) & eligible; yr = ms.year.to_numpy(); fits = {}
    for y in years:
        known = E + np.timedelta64(365, "D") < pd.Timestamp(f"{y}-01-01")
        tr = ok & known; m = model(kind).fit(F[tr], hit[tr]); fits[y] = m
        for t in np.flatnonzero(yr == y):
            i, g = np.nonzero(ok[..., t] & ~A[..., max(0, t - quiet + 1):t].any(2))
            if len(i):
                top = np.argsort(-m.predict_proba(F[i, g, t])[:, 1], kind="stable")[:per_month]
                A[i[top], g[top], t] = True
    return A, fits


def main():
    t0 = time.time(); c = D.complaints(D.DEV_END); r = D.recalls(D.DEV_END)
    lines = sorted(c.line.unique()); ms = B.months("2018-12"); E = B.ends(ms); w = 12
    lo = list(ms).index(pd.Period("2015-01", "M")); hi = int(sum(E + np.timedelta64(365, "D") <= D.DEV_END))
    dg = DefectGroups(60); V = dg.fit_space(c.text); R = dg.embed(r.summary + " " + r.component); rows = []
    for k in map(int, sys.argv[1:] or (120, 200)):
        for seed in range(4):
            g = DefectGroups(k, seed=seed); g.svd, g.vec = dg.svd, dg.vec; g.fit_vectors(V)
            a = g.assign(V); X = B.tensor(c, a, lines, k, len(ms)); links = g.nearest(R)
            hit, el = B.truth(r, links, lines, k, E)
            def add(name, A): rows.append(dict(k=k, seed=seed, method=name, **B.score(A, O, hit, el, lines, lo, hi, sims=200)))
            for ww in (6, 12):
                for p in (1e-3, 1e-4, 1e-6):
                    A, O, P = B.alerts(X, lines, ww, p, False); add(f"rule W{ww} {p:.0e}", A)
            F = features(c, a, X, O, P, r, links, lines, E, w)
            for kind in ("logistic", "trees"):
                for n in (1, 2, 4):
                    A, fits = rank_alerts(F, O, hit, el, E, ms, range(2015, 2018), kind, n); add(f"{kind} top {n}", A)
                    if kind == "logistic" and n == 1 and seed == 0:
                        print(k, dict(zip(NAMES, fits[2017][-1].coef_[0].round(2))))
    d = pd.DataFrame(rows)
    d["low"] = [x[0] for x in d.ci]
    print(d.groupby(["k", "method"])[["alerts", "hits", "precision", "chance", "lift", "low", "lift_same_line"]].mean()
          .join(d.groupby(["k", "method"]).lift.agg(lift_min="min", lift_max="max")).round(3).to_string())
    print(f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
