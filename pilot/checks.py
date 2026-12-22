"""Try to break the pilot result. Post-hoc checks: run after seeing the main result."""
import json, re, sys
import numpy as np, pandas as pd
import replay as R


def echo():
    """Drop alerts that follow a recall of the same unit (or same vehicle) in the prior year."""
    c, r = R.load(); tab = R.counts(c); X = tab.to_numpy(); A, recent = R.alerts(X)
    A[:, R.LAST_SCORABLE:] = False
    hit = np.zeros_like(A); after = np.zeros_like(A)
    idx = {k: i for i, k in enumerate(tab.index)}
    for q in r.dropna(subset=["group"]).itertuples():
        i = idx.get((q.line, q.year, q.group))
        if i is None: continue
        d = (q.date - R.ENDS).days.to_numpy()
        hit[i] |= (d >= 1) & (d <= 365); after[i] |= (d <= 0) & (d > -365)
    ai, at = np.nonzero(A); h = hit[ai, at]; prev = after[ai, at]
    lines = np.array([tab.index[i][0] for i in ai])
    def report(name, m, elig):
        e = np.array([(hit[:, t] * recent[:, t] * elig[:, t]).sum() / (recent[:, t] * elig[:, t]).sum()
                      for t in at[m]])
        hm, L = h[m], lines[m]; u = np.unique(L); rng = np.random.default_rng(0); b = []
        for _ in range(2000):
            s = np.concatenate([np.flatnonzero(L == l) for l in rng.choice(u, len(u))])
            b.append(hm[s].mean() / e[s].mean())
        print(f"{name:38} n {m.sum():4} precision {hm.mean():.3f} volume-matched chance {e.mean():.3f} "
              f"lift {hm.mean()/e.mean():.2f} CI {np.percentile(b,[2.5,97.5]).round(2)}")
    report("all alerts", np.ones(len(h), bool), np.ones_like(hit))
    report("no recall in prior year", ~prev, ~after)
    yr = R.ENDS.year.to_numpy()[at]
    for lo, hi in ((2011, 2017), (2018, 2020), (2021, 2025)):
        report(f"  of those, alerts {lo}-{hi}", ~prev & (yr >= lo) & (yr <= hi), ~after)
    # How many recalls would random alerts (same number per unit) catch?
    rng = np.random.default_rng(1); elig = []
    first = c.groupby(["line", "year"]).filed.min()
    for q in r.dropna(subset=["group"]).itertuples():
        if (q.line, q.year) in first.index and (q.date - first[(q.line, q.year)]).days >= 90:
            i = idx.get((q.line, q.year, q.group)); d = (q.date - R.ENDS).days.to_numpy()
            elig.append((i, (d >= 1) & (d <= 365)))
    full, _ = R.alerts(X)
    st = [(first[(l, y)].year - 2011) * 12 + first[(l, y)].month - 1 for l, y, _ in tab.index]
    got = []
    for _ in range(200):
        F = np.zeros_like(full)
        for i in np.flatnonzero(full.any(1)):
            s = max(st[i], 0); F[i, rng.choice(np.arange(s, X.shape[1]), full[i].sum(), replace=False)] = True
        got.append(np.mean([i is not None and (F[i] & w).any() for i, w in elig]))
    real = np.mean([i is not None and (full[i] & w).any() for i, w in elig])
    print(f"recalls caught: real {real:.3f}, random alert timing {np.mean(got):.3f} (max of 200: {max(got):.3f})")


def text(strict=False, gap=0):
    """Do complaints filed BEFORE a recall describe that recall's defect? (crude word matching)
    Uses the recall text, so this measures whether signal exists. It is not a prediction."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    C, Q = [], {}
    for f in sorted(R.RAW.glob("*.json")):
        kind, make, rest = f.stem.split("_", 2)
        for x in json.loads(f.read_text(encoding="utf-8"))["results"]:
            if kind == "complaints":
                C.append((make, rest, x["dateComplaintFiled"], x["summary"] or ""))
            else:
                q = Q.setdefault(x["NHTSACampaignNumber"], dict(make=make, v=set(), group=R.group(x["Component"]),
                    date=pd.to_datetime(x["ReportReceivedDate"], format="%d/%m/%Y"), text=x["Summary"]))
                q["v"].add(rest)
    c = pd.DataFrame(C, columns=["make", "veh", "filed", "text"])
    c["filed"] = pd.to_datetime(c.filed, format="%m/%d/%Y")
    if strict:   # nobody who already knows about a recall, bulletin or lawsuit may count as a signal
        c = c[~c.text.str.contains(r"recall|campaign|bulletin|\btsb\b|class action|lawsuit|nhtsa", case=False)]
    c = c.sort_values("filed").reset_index(drop=True)
    names = {w for m in R.RAW.glob("*.json") for w in re.split(r"[_\-]", m.stem.lower())} | \
        {"cr", "rav4", "motor", "company", "chrysler", "fca", "gm", "general", "motors", "america", "recalling", "certain", "vehicles"}
    clean = lambda s: " ".join(w for w in re.findall(r"[a-z]{3,}", s.lower()) if w not in names)
    qs = [q for q in Q.values() if q["text"]]
    if strict:   # first recall only: no earlier recall of the same part on any of the same vehicles
        qs = [q for q in qs if not re.search(r"previously (repaired|recalled)|expand", q["text"], re.I) and not any(
            o is not q and o["group"] == q["group"] and o["v"] & q["v"] and o["make"] == q["make"]
            and o["date"] <= q["date"] for o in qs)]
    vec = TfidfVectorizer(stop_words="english", min_df=5, max_df=0.3, sublinear_tf=True, dtype=np.float32)
    M = vec.fit_transform(c.text.map(clean)); V = vec.transform([clean(q["text"]) for q in qs])
    rng = np.random.default_rng(0); rows = []
    make, veh, filed = c.make.to_numpy(), c.veh.to_numpy(), c.filed.to_numpy()
    for k, q in enumerate(qs):
        lo, hi = np.searchsorted(filed, [np.datetime64(q["date"] - pd.Timedelta(days=365)), np.datetime64(q["date"] - pd.Timedelta(days=gap))])
        mk, vh = make[lo:hi], veh[lo:hi]
        own = np.flatnonzero((mk == q["make"]) & np.isin(vh, list(q["v"])))
        same = {"hyundai", "kia"} if q["make"] in ("hyundai", "kia") else {q["make"]}
        oth = np.flatnonzero(~np.isin(mk, list(same)))
        n = len(own)
        if n < 10 or len(oth) < n: continue
        s = np.asarray((M[lo:hi] @ V[k].T).todense()).ravel()
        top = lambda i: np.sort(s[i])[-3:].mean()
        pl = np.array([top(rng.choice(oth, n, replace=False)) for _ in range(200)])
        rows.append((q["group"], q["date"].year, n, top(own), (1 + (pl >= top(own)).sum()) / 201,
                     q["text"][:150], c.text.iloc[lo + own[np.argmax(s[own])]][:220]))
    d = pd.DataFrame(rows, columns=["group", "year", "n", "score", "p", "recall", "best"])
    print(f"campaigns tested {len(d)}; complaints match recall text at p<0.05: {(d.p<.05).mean():.3f} "
          f"(chance 0.05); p<0.01: {(d.p<.01).mean():.3f} (chance 0.01)")
    print(d.groupby("group").p.agg(n="size", matched=lambda x: (x < .05).mean()).sort_values("n", ascending=False).round(2).to_string())
    for t, s in (("MATCHED, random sample", d[d.p < .05]), ("UNMATCHED, random sample", d[d.p >= .05])):
        print("\n##", t)
        for x in s.sample(8, random_state=3).itertuples(): print(f"- [{x.group} {x.year}] {x.recall}\n    >> {x.best}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); {
        "echo": echo, "text": text, "strict": lambda: text(True), "strict30": lambda: text(True, 30),
        "strict90": lambda: text(True, 90), "strict180": lambda: text(True, 180)}[sys.argv[1]]()
