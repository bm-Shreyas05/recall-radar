"""Replay complaint history month by month and score alerts against later recalls."""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TODAY = pd.Timestamp("2026-12-22")   # date the data was fetched
START = pd.Period("2011-01", "M")
MONTHS = pd.period_range(START, "2026-11", freq="M")   # complete months only
ENDS = MONTHS.to_timestamp("M").normalize()
LAST_SCORABLE = int(np.sum(ENDS + pd.Timedelta(days=365) <= TODAY))  # months with full follow-up

# Order matters: first matching prefix wins. Text after a comma ("..., GASOLINE") matches nothing.
GROUPS = [("ENGINE", "engine"), ("POWER TRAIN", "powertrain"), ("ELECTRICAL SYSTEM", "electrical"),
          ("STEERING", "steering"), ("SERVICE BRAKES", "brakes"), ("PARKING BRAKE", "brakes"),
          ("FUEL", "fuel"), ("STRUCTURE", "structure"), ("AIR BAGS", "airbags"),
          ("VEHICLE SPEED CONTROL", "speed control"), ("EXTERIOR LIGHTING", "lighting"),
          ("VISIBILITY", "visibility"), ("FORWARD COLLISION", "driver assist"),
          ("LANE DEPARTURE", "driver assist"), ("SUSPENSION", "suspension"),
          ("ELECTRONIC STABILITY", "stability"), ("TRACTION CONTROL", "stability"),
          ("SEAT BELTS", "seat belts"), ("SEATS", "seats"), ("WHEELS", "wheels/tires"),
          ("TIRES", "wheels/tires"), ("BACK OVER", "backup camera"), ("LATCHES", "latches")]


def group(name):
    return next((g for p, g in GROUPS if name.startswith(p)), None)


def load():
    comp, rec = [], []
    for f in sorted(RAW.glob("*.json")):
        kind, make, model, year = f.stem.split("_", 1)[0], *f.stem.split("_", 1)[1].split("_", 1)[:1], \
            f.stem.split("_", 1)[1].split("_", 1)[1].rsplit("_", 1)[0], f.stem.rsplit("_", 1)[1]
        line = f"{make} {model.replace('_', ' ')}"
        for x in json.loads(f.read_text(encoding="utf-8"))["results"]:
            if kind == "complaints":
                for g in {group(p) for p in x["components"].split(",")} - {None}:
                    comp.append((line, year, g, x["dateComplaintFiled"], x["odiNumber"]))
            else:
                rec.append((line, year, group(x["Component"]), x["ReportReceivedDate"],
                            x["NHTSACampaignNumber"], x["Component"]))
    c = pd.DataFrame(comp, columns=["line", "year", "group", "filed", "odi"])
    r = pd.DataFrame(rec, columns=["line", "year", "group", "date", "campaign", "component"])
    c["filed"] = pd.to_datetime(c.filed, format="%m/%d/%Y")    # complaints: month first
    r["date"] = pd.to_datetime(r.date, format="%d/%m/%Y")      # recalls: day first
    return c.drop_duplicates(["line", "year", "group", "odi"]), \
        r.drop_duplicates(["line", "year", "group", "campaign"])


def counts(c):
    m = (c.filed.dt.year - START.year) * 12 + c.filed.dt.month - START.month
    c = c.assign(m=m)[(m >= 0) & (m < len(MONTHS))]
    t = c.groupby(["line", "year", "group", "m"]).size().unstack(fill_value=0)
    return t.reindex(columns=range(len(MONTHS)), fill_value=0)


def alerts(X, min_n=5, p=0.001):
    """Boolean unit x month. Month t uses only months <= t."""
    cs = np.hstack([np.zeros((len(X), 1)), np.cumsum(X, axis=1)])
    T = X.shape[1]; t = np.arange(T)
    a, b = np.maximum(t - 2, 0), np.maximum(t - 14, 0)
    recent, prior = cs[:, t + 1] - cs[:, a], cs[:, a] - cs[:, b]
    raw = (recent >= min_n) & (poisson.sf(recent - 1, np.maximum(prior / 4, 0.5)) < p)
    out = np.zeros_like(raw)
    for i in np.flatnonzero(raw.any(1)):
        quiet = -1
        for j in np.flatnonzero(raw[i]):
            if j >= quiet:
                out[i, j] = True; quiet = j + 12
    return out, recent


def evaluate(c, r, min_n=5, p=0.001, sims=1000, seed=0):
    tab = counts(c); X = tab.to_numpy(); idx = {k: i for i, k in enumerate(tab.index)}
    A, recent = alerts(X, min_n, p)
    first = c.groupby(["line", "year"]).filed.min()
    hit = np.zeros_like(A); lead = np.full(A.shape, np.nan)
    elig = []
    for q in r.dropna(subset=["group"]).sort_values("date", ascending=False).itertuples():
        i = idx.get((q.line, q.year, q.group))
        d = (q.date - ENDS).days.to_numpy()
        w = (d >= 1) & (d <= 365)
        if i is not None:
            hit[i, w] = True; lead[i, w] = d[w]     # earliest following recall wins
        if (q.line, q.year) in first.index and (q.date - first[(q.line, q.year)]).days >= 90:
            got = i is not None and bool((A[i] & w).any())
            elig.append((q.line, q.year, q.group, q.campaign, q.date, got,
                         int(d[A[i] & w].max()) if got else np.nan))
    E = pd.DataFrame(elig, columns=["line", "year", "group", "campaign", "date", "caught", "lead"])
    S = A.copy(); S[:, LAST_SCORABLE:] = False
    ai, at = np.nonzero(S); n = len(ai); prec = hit[ai, at].mean()
    rng = np.random.default_rng(seed)
    start = np.array([(first[(l, y)].year - START.year) * 12 + first[(l, y)].month - START.month
                      for l, y, _ in tab.index]).clip(0)
    # Chance 1: same unit, random month.
    m1 = (start[ai] + rng.random((sims, n)) * (LAST_SCORABLE - start[ai])).astype(int)
    s1 = hit[ai, m1].mean(1)
    # Chance 2: same month, random unit weighted by its recent complaint volume.
    s2 = np.zeros((sims, n))
    for k, t in enumerate(at):
        w = recent[:, t]; s2[:, k] = hit[rng.choice(len(w), sims, p=w / w.sum()), t]
    s2 = s2.mean(1)
    # Uncertainty: resample whole model lines, since one recall can cover several units.
    lines = np.array([tab.index[i][0] for i in ai]); u = np.unique(lines)
    exp2 = np.array([hit[:, t] @ recent[:, t] / recent[:, t].sum() for t in at]); h = hit[ai, at]
    boot = []
    for _ in range(2000):
        s = np.concatenate([np.flatnonzero(lines == l) for l in rng.choice(u, len(u))])
        boot.append(h[s].mean() / exp2[s].mean())
    camp = E.groupby("campaign").caught.any()
    return dict(alerts=n, precision=prec, chance_month=s1.mean(), p_month=(1 + (s1 >= prec).sum()) / (sims + 1),
                chance_volume=s2.mean(), p_volume=(1 + (s2 >= prec).sum()) / (sims + 1),
                lift_month=prec / s1.mean(), lift_volume=prec / s2.mean(),
                lift_volume_ci=[float(v) for v in np.percentile(boot, [2.5, 97.5])],
                eligible_recalls=len(E), caught=E.caught.mean(), campaigns=len(camp),
                campaigns_caught=camp.mean(), median_lead_days=E.lead.median()), E


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--sims", type=int, default=1000)
    a = ap.parse_args()
    c, r = load()
    print(f"complaint-group rows {len(c):,}; recall rows {len(r)}, no group: {r.group.isna().sum()}")
    main, E = evaluate(c, r, sims=a.sims)
    out = {"main": main, "sensitivity": {}}
    print(json.dumps(main, indent=1, default=float))
    for n in (3, 5, 10):
        for p in (0.01, 0.001, 0.0001):
            s, _ = evaluate(c, r, n, p, sims=200)
            out["sensitivity"][f"min{n}_p{p}"] = s
            print(f"min {n:2} p {p:<6} alerts {s['alerts']:4} prec {s['precision']:.3f} "
                  f"lift month {s['lift_month']:.2f} volume {s['lift_volume']:.2f} caught {s['caught']:.3f}")
    print(E.groupby("group").caught.agg(["size", "mean"]).sort_values("size", ascending=False).round(2))
    (ROOT / "data" / "pilot_result.json").write_text(json.dumps(out, indent=1, default=float))
    E.to_csv(ROOT / "data" / "pilot_recalls.csv", index=False)
