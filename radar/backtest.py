"""Replay history month by month. Month t uses only complaints filed up to the end of month t."""
import numpy as np, pandas as pd
from scipy.stats import poisson

START = pd.Period("2011-01", "M")
FAMILY = {"kia": "hyundai"}


def months(until):
    return pd.period_range(START, until, freq="M")


def ends(ms):
    return ms.to_timestamp("M").normalize()


def tensor(c, groups, lines, k, n_months):
    m = ((c.filed.dt.year - START.year) * 12 + c.filed.dt.month - START.month).to_numpy()
    X = np.zeros((len(lines), k, n_months), np.int32)
    ok = (m >= 0) & (m < n_months)
    np.add.at(X, (pd.Index(lines).get_indexer(c.line)[ok], groups[ok], m[ok]), 1)
    return X


def trailing(X, w):
    cs = np.concatenate([np.zeros((*X.shape[:2], 1), int), np.cumsum(X, 2)], 2)
    t = np.arange(X.shape[2]); a = np.maximum(t + 1 - w, 0); b = np.maximum(a - w, 0)
    return cs[..., t + 1] - cs[..., a], cs[..., a] - cs[..., b]


def alerts(X, lines, w, p, rising, min_n=5, quiet=12):
    O, prev = trailing(X, w)
    fam = np.array([FAMILY.get(l.split()[0], l.split()[0]) for l in lines])
    E = np.zeros(O.shape)
    for f in np.unique(fam):
        peer = O[fam != f].sum(0)
        share = (peer + 0.5) / (peer.sum(0) + 0.5 * X.shape[1])
        E[fam == f] = O[fam == f].sum(1, keepdims=True) * share
    P = poisson.sf(O - 1, np.maximum(E, 1e-9))
    raw = (O >= min_n) & (P < p)
    if rising:
        raw &= poisson.sf(O - 1, np.maximum(prev, 0.5)) < 0.05
    A = np.zeros_like(raw)
    for i, k in zip(*np.nonzero(raw.any(2))):
        free = -1
        for t in np.flatnonzero(raw[i, k]):
            if t >= free:
                A[i, k, t] = True; free = t + quiet
    return A, O, P


def days_until(r, E):
    """Days from each month end to each recall: recalls x months."""
    return (r.date.to_numpy()[:, None] - E.to_numpy()[None]).astype("timedelta64[D]").astype(int)


def truth(r, links, lines, k, E, days=None):
    """hit: a linked first recall follows within a year. eligible: no linked recall received yet."""
    hit = np.zeros((len(lines), k, len(E)), bool); eligible = np.ones_like(hit)
    li = pd.Index(lines).get_indexer(r.line)
    days = days_until(r, E) if days is None else days
    past, soon = days <= 0, (days >= 1) & (days <= 365)
    for n, (i, gs, first) in enumerate(zip(li, links, r["first"].to_numpy())):
        for g in gs:
            eligible[i, g, past[n]] = False
            if first:
                hit[i, g] |= soon[n]
    return hit, eligible


def score(A, O, hit, eligible, lines, lo, hi, sims=2000, seed=0):
    """Score alerts in months [lo, hi)."""
    S = A & eligible; S[..., :lo] = False; S[..., hi:] = False
    i, g, t = np.nonzero(S); n = len(i)
    if n == 0:
        return dict(alerts=0, hits=0, precision=0.0, chance=0.0, lift=0.0)
    W = O * eligible; h = hit[i, g, t]
    exp = np.array([(W[..., m] * hit[..., m]).sum() / W[..., m].sum() for m in t])
    own = np.array([(W[a, :, m] * hit[a, :, m]).sum() / W[a, :, m].sum() for a, m in zip(i, t)])
    rng = np.random.default_rng(seed); u = np.unique(i); B1, B2 = [], []
    where = {a: np.flatnonzero(i == a) for a in u}
    for _ in range(sims):
        s = np.concatenate([where[a] for a in rng.choice(u, len(u))])
        B1.append(h[s].mean() / max(exp[s].mean(), 1e-9)); B2.append(h[s].mean() / max(own[s].mean(), 1e-9))
    ci = lambda b: [round(float(v), 2) for v in np.percentile(b, [2.5, 97.5])]
    null = (rng.random((sims, n)) < exp).sum(1)
    return dict(alerts=n, hits=int(h.sum()), precision=h.mean(), chance=exp.mean(), lift=h.mean() / max(exp.mean(), 1e-9),
                ci=ci(B1), p=(1 + (null >= h.sum()).sum()) / (sims + 1),
                lift_same_line=h.mean() / max(own.mean(), 1e-9), ci_same_line=ci(B2))


def coverage(A, r, links, lines, E, lo, hi):
    """Share of first recalls (whose year before is inside the scored months) with a prior alert."""
    li = pd.Index(lines).get_indexer(r.line); rows = []
    for q, i, gs in zip(r.itertuples(), li, links):
        d = (q.date - E).days.to_numpy(); w = (d >= 1) & (d <= 365)
        m = np.flatnonzero(w)
        if not q.first or len(m) == 0 or m[0] < lo or m[-1] >= hi:
            continue
        got = [d[t] for g in gs for t in m if A[i, g, t]]
        rows.append((q.campaign, q.line, q.date, q.part, max(got) if got else np.nan))
    return pd.DataFrame(rows, columns=["campaign", "line", "date", "part", "lead_days"])
