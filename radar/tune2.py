"""Tune on data up to 2018 with meaning vectors, then run the shuffle test on the winner."""
import itertools, json, sys, time
import numpy as np, pandas as pd
from radar import backtest as B, data as D
from radar.meaning import Groups, Space

SEEDS = (0, 1, 2, 3)
KS = (60, 120, 200)


def shuffled(r, rng):
    q = r.copy(); q["line"] = q.groupby(q.date.dt.year).line.transform(lambda s: rng.permutation(s.to_numpy()))
    return q


def lift(A, O, hit, el, lo, hi):
    """Lift only: the fast path used for shuffles."""
    S = A & el; S[..., :lo] = False; S[..., hi:] = False
    i, g, t = np.nonzero(S); W = O[..., lo:hi] * el[..., lo:hi]
    e = (W * hit[..., lo:hi]).sum((0, 1)) / np.maximum(W.sum((0, 1)), 1)
    return hit[i, g, t].mean() / max(e[t - lo].mean(), 1e-9)


def setup():
    c = D.complaints(D.DEV_END); r = D.recalls(D.DEV_END)
    assert c.filed.max() <= D.DEV_END and r.date.max() <= D.DEV_END
    ms = B.months("2018-12"); E = B.ends(ms)
    sp = Space().fit(c.text.tolist(), r.summary.tolist())
    return c, r, sorted(c.line.unique()), ms, E, 12, int(sum(E + np.timedelta64(365, "D") <= D.DEV_END)), sp


def grid(k):
    """Score every setting for one K. Run one process per K."""
    t0 = time.time(); c, r, lines, ms, E, lo, hi, sp = setup(); rows = []; t1 = time.time()
    for seed in SEEDS:
        g = Groups(sp, k, seed); X = B.tensor(c, g.a, lines, k, len(ms))
        hit, el = B.truth(r, g.link(sp.R), lines, k, E)
        for w, p, rise in itertools.product((6, 12), (1e-3, 1e-4, 1e-6), (False, True)):
            A, O, _ = B.alerts(X, lines, w, p, rise); s = B.score(A, O, hit, el, lines, lo, hi, sims=200)
            rows.append(dict(k=k, w=w, p=p, rising=rise, seed=seed, low=s["ci"][0],
                             **{a: float(s[a]) for a in ("alerts", "hits", "precision", "chance", "lift", "lift_same_line")}))
    pd.DataFrame(rows).to_csv(D.ROOT / "data" / f"tune2_{k}.csv", index=False)
    print(f"K {k}: load {t1-t0:.0f}s, score {time.time()-t1:.0f}s")


def pick(n=200):
    """Choose the best mean lift, then compare it with recalls given to the wrong cars."""
    t0 = time.time(); d = pd.concat(pd.read_csv(D.ROOT / "data" / f"tune2_{k}.csv") for k in KS)
    m = d.groupby(["k", "w", "p", "rising"]).agg(alerts=("alerts", "mean"), hits=("hits", "mean"), precision=("precision", "mean"),
        chance=("chance", "mean"), lift=("lift", "mean"), lift_min=("lift", "min"), low=("low", "mean"), same_line=("lift_same_line", "mean"))
    print(m.round(3).to_string()); best = m[m.alerts >= 40].lift.idxmax(); k, w, p, rise = best; real = m.loc[best].lift
    c, r, lines, ms, E, lo, hi, sp = setup(); keep = []
    for seed in SEEDS:
        g = Groups(sp, k, seed); A, O, _ = B.alerts(B.tensor(c, g.a, lines, k, len(ms)), lines, w, p, rise); keep.append((A, O, g.link(sp.R)))
    check = np.mean([lift(A, O, *B.truth(r, L, lines, k, E), lo, hi) for A, O, L in keep]); assert abs(check - real) < 1e-6, (check, real)
    rng = np.random.default_rng(7); null = []
    for _ in range(n):
        q = shuffled(r, rng); null.append(np.mean([lift(A, O, *B.truth(q, L, lines, k, E), lo, hi) for A, O, L in keep]))
    print(f"BEST K {k} W {w} P {p} rising {rise}: real {real:.2f}; shuffled mean {np.mean(null):.2f}, 95th percentile "
          f"{np.percentile(null, 95):.2f}, p {(1 + sum(np.array(null) >= real)) / (n + 1):.3f}; {time.time()-t0:.0f}s")
    json.dump(dict(k=int(k), w=int(w), p=float(p), rising=bool(rise), lift=float(real), shuffled95=float(np.percentile(null, 95))),
              open(D.ROOT / "data" / "tune2.json", "w"), indent=1)


if __name__ == "__main__":
    pick() if len(sys.argv) < 2 else grid(int(sys.argv[1]))
