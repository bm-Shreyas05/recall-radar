"""Choose settings using data up to 2018 only, then freeze them in config.json."""
import itertools, json, time
import numpy as np
from radar import backtest as B, data as D
from radar.defects import DefectGroups


def main():
    t0 = time.time()
    c = D.complaints(D.DEV_END); r = D.recalls(D.DEV_END)
    assert c.filed.max() <= D.DEV_END and r.date.max() <= D.DEV_END
    lines = sorted(c.line.unique()); ms = B.months("2018-12"); E = B.ends(ms)
    lo, hi = 12, int(sum(E + np.timedelta64(365, "D") <= D.DEV_END))
    print(f"{len(c):,} complaints, {len(r)} recall-line rows, {r['first'].sum()} first; alerts {ms[lo]}..{ms[hi-1]}")
    dg = DefectGroups(60); V = dg.fit_space(c.text); R = dg.embed(r.summary + " " + r.component)
    print(f"vectors {V.shape} in {time.time()-t0:.0f}s")
    rows = []
    for k in (60, 120, 200):
        g = DefectGroups(k); g.svd, g.vec = dg.svd, dg.vec; g.fit_vectors(V)
        X = B.tensor(c, g.assign(V), lines, k, len(ms)); links = g.nearest(R)
        hit, el = B.truth(r, links, lines, k, E)
        for w, p, rise in itertools.product((6, 12), (1e-3, 1e-4, 1e-6), (False, True)):
            A, O, _ = B.alerts(X, lines, w, p, rise)
            s = B.score(A, O, hit, el, lines, lo, hi, sims=300)
            rows.append(dict(k=k, w=w, p=p, rising=rise, **{("pval" if a == "p" else a): b for a, b in s.items()}))
            print(f"K {k:3} W {w:2} P {p:.0e} rising {rise!s:5} alerts {s['alerts']:4} hits {s['hits']:3} "
                  f"prec {s['precision']:.3f} chance {s['chance']:.3f} lift {s['lift']:.2f} {s.get('ci')} same line {s.get('lift_same_line',0):.2f}")
        print("  sample groups:", " | ".join(g.words(4)[:8]))
    ok = [x for x in rows if x["alerts"] >= 40]
    best = max(ok, key=lambda x: (round(x["lift"], 3), x["alerts"]))
    (D.ROOT / "data" / "tuning.json").write_text(json.dumps(rows, indent=1, default=float))
    print("BEST", {k: best[k] for k in ("k", "w", "p", "rising", "alerts", "hits", "lift", "ci")}, f"{time.time()-t0:.0f}s")
    return best


if __name__ == "__main__":
    main()
