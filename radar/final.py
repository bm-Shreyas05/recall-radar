"""The one-time final test with frozen settings. `--rehearse` runs the same code on development data."""
import json, sys, time
import numpy as np, pandas as pd
from radar import backtest as B, data as D
from radar.meaning import Groups, Space
from radar.tune2 import shuffled

OUT = D.ROOT / "docs" / "final_test.json"


def per_line(A, O, hit, el, lo, hi):
    """Alerts, hits, expected hits (all lines / same line) summed per model line."""
    S = (A & el)[..., lo:hi]; W = (O * el)[..., lo:hi].astype(float); H = hit[..., lo:hi]
    e = (W * H).sum((0, 1)) / np.maximum(W.sum((0, 1)), 1)
    own = (W * H).sum(1) / np.maximum(W.sum(1), 1)
    n = S.sum(1)
    return np.stack([n.sum(1), (S & H).sum((1, 2)), (n * e).sum(1), (n * own).sum(1)]).astype(float)


class FastLift:
    """Same lift as per_line, but only revisits units linked to a recall. Used for shuffles."""
    def __init__(self, A, O, links, days, lo, hi):
        self.k, self.links = A.shape[1], links
        self.A = A[..., lo:hi].reshape(-1, hi - lo); self.O = O[..., lo:hi].reshape(-1, hi - lo).astype(float)
        self.vol, self.n = self.O.sum(0), self.A.sum(0)
        d = np.repeat(days[:, lo:hi], links.shape[1], 0); self.past, self.soon = d <= 0, (d >= 1) & (d <= 365)

    def __call__(self, line_idx, first):
        m = self.links.shape[1]
        u, inv = np.unique((line_idx[:, None] * self.k + self.links).ravel(), return_inverse=True)
        past = np.zeros((len(u), self.vol.size), int); soon = past.copy()
        np.add.at(past, inv, self.past); np.add.at(soon, inv, self.soon & np.repeat(first, m)[:, None])
        el, hit, A, O = past == 0, soon > 0, self.A[u], self.O[u]
        n = self.n - (A & ~el).sum(0)
        e = (O * (el & hit)).sum(0) / np.maximum(self.vol - (O * ~el).sum(0), 1)
        return (A & el & hit).sum() / max((n * e).sum(), 1e-9)


def main(rehearse, n=2000):
    t0 = time.time(); cfg = json.loads((D.ROOT / "config.json").read_text())
    if not rehearse and OUT.exists():
        sys.exit("The final test has already been run. Its result is in docs/final_test.json.")
    until = D.DEV_END if rehearse else D.FETCHED
    dev = D.complaints(D.DEV_END); c = D.complaints(until); r = D.recalls(until); dr = D.recalls(D.DEV_END)
    sp = Space().fit(dev.text.tolist(), dr.summary.tolist())          # learned from development data only
    V, R = sp.complaints(c.text.tolist()), sp.recalls(r.summary.tolist())
    lines = sorted(dev.line.unique()); assert set(c.line) == set(lines)
    ms = B.months("2018-12" if rehearse else "2026-11"); E = B.ends(ms)
    lo = 12 if rehearse else list(ms).index(pd.Period("2019-01", "M"))
    hi = int(sum(E + np.timedelta64(365, "D") <= until))
    print(f"alerts {ms[lo]}..{ms[hi-1]}; {len(c):,} complaints; {len(r)} recall-line rows; {time.time()-t0:.0f}s", flush=True)
    k, runs, T, cov, found = cfg["k"], [], [], [], []
    for seed in cfg["seeds"]:
        g = Groups(sp, k, seed); a = g.assign(V); L = g.link(R)
        A, O, _ = B.alerts(B.tensor(c, a, lines, k, len(ms)), lines, cfg["w"], cfg["p"], cfg["rising"])
        hit, el = B.truth(r, L, lines, k, E); T.append(per_line(A, O, hit, el, lo, hi)); runs.append((A, O, L))
        cv = B.coverage(A & el, r, L, lines, E, lo, hi); cov.append(cv); found.append(cv.dropna().assign(seed=seed))
    T = np.stack(T); s = T.sum(2); lift = s[:, 1] / s[:, 2]; same = s[:, 1] / s[:, 3]
    rng = np.random.default_rng(0); boot, boot_same = [], []
    for _ in range(4000):
        b = T[..., rng.integers(0, len(lines), len(lines))].sum(2)
        boot.append((b[:, 1] / b[:, 2]).mean()); boot_same.append((b[:, 1] / b[:, 3]).mean())
    days = B.days_until(r, E); rng = np.random.default_rng(7); null = []
    idx = pd.Index(lines); first = r["first"].to_numpy(); fast = [FastLift(A, O, L, days, lo, hi) for A, O, L in runs]
    assert np.allclose([f(idx.get_indexer(r.line), first) for f in fast], lift)
    for _ in range(n):
        q = idx.get_indexer(shuffled(r, rng).line); null.append(np.mean([f(q, first) for f in fast]))
    ci = np.percentile(boot, [2.5, 97.5]); s95 = np.percentile(null, 95); real = lift.mean()
    res = dict(window=f"{ms[lo]} to {ms[hi-1]}", alerts=s[:, 0].mean(), hits=s[:, 1].mean(), precision=(s[:, 1] / s[:, 0]).mean(),
               chance=(s[:, 2] / s[:, 0]).mean(), lift=real, lift_by_seed=lift.round(2).tolist(), ci95=ci.round(2).tolist(),
               lift_same_line=same.mean(), ci95_same_line=np.percentile(boot_same, [2.5, 97.5]).round(2).tolist(),
               shuffled_mean=np.mean(null), shuffled_95th=s95, shuffled_p=(1 + sum(np.array(null) >= real)) / (n + 1),
               first_recalls=len(cov[0]), recalls_caught=np.mean([x.lead_days.notna().mean() for x in cov]),
               median_lead_days=np.mean([x.lead_days.median() for x in cov]),
               passed=bool(real >= 2 and ci[0] > 1 and real > s95))
    print(json.dumps(res, indent=1, default=float), f"\n{time.time()-t0:.0f}s")
    pd.concat(found).to_csv(D.ROOT / "data" / ("rehearsal_hits.csv" if rehearse else "final_hits.csv"), index=False)
    if not rehearse:
        OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main("--rehearse" in sys.argv)
