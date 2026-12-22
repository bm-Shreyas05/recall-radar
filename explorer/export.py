"""Write the static website data (site/data) from data/radar.db."""
import json, re, shutil, sqlite3
import numpy as np, pandas as pd
from explorer import ai
from explorer.build import DB, scrub
from radar import data as D

OUT = D.ROOT / "site" / "data"
SPECIAL = {"cr-v": "CR-V", "rav4": "RAV4"}
LAST = "2026Q3"             # last complete quarter in the data
SEARCH_N = 12000


def title(line): return " ".join(SPECIAL.get(w, w.capitalize()) for w in line.split())
def slug(line): return line.replace(" ", "-")
def dump(path, o): path.write_text(json.dumps(o, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
def calm(t):
    """Many complaints are typed in capitals. Show those in sentence case; the wording is unchanged."""
    letters = [ch for ch in t if ch.isalpha()]
    if letters and sum(ch.isupper() for ch in letters) / len(letters) > .7:
        t = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m[1] + m[2].upper(), t.lower()); t = re.sub(r"\bi\b", "I", t)
    return re.sub(r"^TL\*\s*|\s*\*[A-Z]{2,3}$", "", t, flags=re.I)


def cut(t, n): return t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + "…"


def quarters():
    q = [f"{y}Q{i}" for y in range(2011, 2027) for i in range(1, 5)]
    return q[:q.index(LAST) + 1]


def complaint(r, n=420): return dict(odi=r.odi, year=r.model_year, filed=r.filed, text=cut(calm(scrub(r.text)), n), crash=r.crash, fire=r.fire, hurt=r.hurt)


def main():
    if OUT.exists(): shutil.rmtree(OUT)
    (OUT / "car").mkdir(parents=True)
    db = sqlite3.connect(DB); Q = lambda s, *p: pd.read_sql(s, db, params=p); o = ai.load(); qs = quarters()
    u = Q("""SELECT u.*, d.name, d.main_part AS part FROM mart_unusual u JOIN dim_defect d USING (defect_id)
             WHERE d.vague = 0 AND u.observed >= 25 AND u.low > 1.25 ORDER BY u.low DESC""")
    mq = Q("SELECT * FROM mart_quarter"); my = Q("SELECT * FROM mart_model_year")
    tot = my.groupby(["line", "model_year"]).n.sum()
    rec = Q("SELECT c.line, c.model_year, r.* FROM fact_recall r JOIN dim_car c USING (car_id)")
    series = {k: g.set_index("quarter").n.reindex(qs, fill_value=0) for k, g in mq.groupby(["line", "defect_id"])}
    rows, cars = [], []
    for r in u.itertuples():
        s = series[r.line, r.defect_id]
        rows.append(dict(car=slug(r.line), id=r.defect_id, name=r.name, part=r.part, n=r.observed, exp=round(r.expected, 1), ratio=round(r.ratio, 2),
                         low=round(r.low, 2), pct=r.pct_of_car, crash=r.crashes, fire=r.fires, hurt=r.injuries, recent=int(s.iloc[-4:].sum()), before=int(s.iloc[-8:-4].sum())))
    for line, g in u.groupby("line"):
        g = g.head(14); years = sorted(int(y) for y in tot[line].index); defects = []
        for r in g.itertuples():
            ex = Q("""SELECT f.*, c.model_year FROM fact_complaint f JOIN dim_car c USING (car_id) WHERE c.line=? AND f.defect_id=?
                      ORDER BY f.closeness DESC LIMIT 60""", line, r.defect_id)
            ex = ex[~ex.text.str[:120].duplicated()]
            points = o["summaries"].get(f"{line}|{r.defect_id}", {}).get("points", []); cited = {i for p in points for i in p["odi"]}
            shown = pd.concat([ex[ex.odi.isin(cited)], ex[~ex.odi.isin(cited)].head(max(0, 6 - len(cited)))])
            missing = cited - set(shown.odi)
            if missing:
                shown = pd.concat([shown, Q(f"SELECT f.*, c.model_year FROM fact_complaint f JOIN dim_car c USING (car_id) WHERE c.line=? AND f.odi IN ({','.join(map(str, missing))})", line)])
            assert cited <= set(shown.odi)
            ny = my[(my.line == line) & (my.defect_id == r.defect_id)].set_index("model_year").n.reindex(years, fill_value=0)
            rl = rec[(rec.line == line) & (rec.defect_id == r.defect_id)].groupby("campaign").agg(date=("received", "first"), summary=("summary", "first"), years=("model_year", lambda x: sorted(map(int, x))))
            defects.append(dict(id=r.defect_id, quarters=series[line, r.defect_id].tolist(), years=ny.tolist(), summary=points,
                                examples=[complaint(x) for x in shown.itertuples()], recalls=[dict(id=i, date=x.date, years=x.years, text=cut(x.summary, 330)) for i, x in rl.iterrows()]))
        dump(OUT / "car" / f"{slug(line)}.json", dict(years=years, totals=[int(tot[line, y]) for y in years], defects=defects))
    n_rec = rec.groupby("line").campaign.nunique()
    for line, n in Q("SELECT c.line, COUNT(*) n FROM fact_complaint f JOIN dim_car c USING (car_id) GROUP BY 1").itertuples(index=False):
        cars.append(dict(slug=slug(line), name=title(line), n=int(n), recalls=int(n_rec.get(line, 0))))
    # Search: an even sample across cars, with exact copies removed. Vectors are stored as whole numbers from -127 to 127.
    f = Q("SELECT f.complaint_id, f.odi, f.filed, f.text, f.defect_id, c.line, c.model_year, d.name, d.vague FROM fact_complaint f JOIN dim_car c USING (car_id) JOIN dim_defect d USING (defect_id)")
    f = f[(f.text.str.len() > 60) & ~f.text.str[:160].duplicated()]
    f = pd.concat(g.sample(min(len(g), SEARCH_N // 24), random_state=0) for _, g in f.groupby("line")).sort_values("complaint_id")
    z = np.load(D.ROOT / "data" / "explorer_vectors.npz"); V = z["V"][f.complaint_id.to_numpy()].astype(np.float32)
    np.clip(np.round(V * 400), -127, 127).astype(np.int8).tofile(OUT / "search.bin")
    ix = {c["slug"]: i for i, c in enumerate(cars)}
    dump(OUT / "search.json", dict(mean=[round(float(x), 5) for x in z["mean"]], rows=[[ix[slug(r.line)], r.model_year, r.filed, r.odi, r.defect_id, cut(calm(scrub(r.text)), 300)] for r in f.itertuples()]))
    acc = D.ROOT / "docs" / "explorer_accuracy.json"
    dump(OUT / "overview.json", dict(complaints=int(sum(c["n"] for c in cars)), recalls=int(rec.campaign.nunique()), quarters=qs, cars=cars,
         defects={int(k): n for k, n in Q("SELECT defect_id, name FROM dim_defect WHERE vague=0").itertuples(index=False)}, findings=rows, search=len(f),
         accuracy=json.loads(acc.read_text()) if acc.exists() else None, final=json.loads((D.ROOT / "docs" / "final_test.json").read_text())))
    print(f"{len(rows)} findings; {sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())/1e6:.1f} MB")


if __name__ == "__main__":
    main()
