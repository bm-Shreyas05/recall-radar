"""Measure the AI parts. Automatic checks now; human labels are added once labels/labels.json exists.
  python -m explorer.accuracy          write docs/explorer_accuracy.json
  python -m explorer.accuracy page     write labels/label.html, a page for labelling 200 complaints"""
import json, sqlite3, sys
import numpy as np, pandas as pd
from explorer.ai import load
from explorer.build import DB, REVIEW
from radar import data as D

LABELS, OUT = D.ROOT / "labels", D.ROOT / "docs" / "explorer_accuracy.json"
REAL, DECOY = 160, 40


def part_agreement():
    """The owner's own choice of car part was never shown to the grouping, so it is an independent check.
    Each group's main part is learned on half the complaints and tested on the other half."""
    db = sqlite3.connect(DB); f = pd.read_sql("SELECT odi, defect_id, line, model_year FROM fact_complaint JOIN dim_car USING (car_id)", db)
    c = D.complaints(D.FETCHED, drop_aware=False)[["odi", "line", "year", "parts"]].rename(columns={"year": "model_year"})
    f = f.merge(c, on=["odi", "line", "model_year"]); f = f[f.parts.str.len() > 0].sample(frac=1, random_state=0)
    a, b = f.iloc[::2], f.iloc[1::2]; e = a.explode("parts"); best = e.groupby("defect_id").parts.agg(lambda x: x.value_counts().index[0]); top = e.parts.value_counts().index[0]
    v = pd.read_sql("SELECT defect_id FROM dim_defect WHERE vague=0", db).defect_id; b = b[b.defect_id.isin(v)]
    ok = np.mean([best.get(k) in p for k, p in zip(b.defect_id, b.parts)]); base = np.mean([top in p for p in b.parts])
    return dict(tested=len(b), agree=round(float(ok), 3), always_guess=top, baseline=round(float(base), 3))


def wilson(k, n, z=1.96):
    p = k / n; m = p + z * z / (2 * n); w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); d = 1 + z * z / n
    return [round(float((m - w) / d), 3), round(float((m + w) / d), 3)]


def human():
    p = LABELS / "labels.json"
    if not p.exists(): return None
    got = pd.DataFrame(json.loads(p.read_text(encoding="utf-8"))).merge(pd.read_csv(LABELS / "key.csv"), on="n"); got = got[got.answer != "unsure"]
    real, decoy = got[got.decoy == 0], got[got.decoy == 1]; k = int((real.answer == "yes").sum())
    return dict(labelled=len(real), correct=round(k / len(real), 3), ci95=wilson(k, len(real)), decoys=len(decoy), decoys_accepted=int((decoy.answer == "yes").sum()))


def page():
    LABELS.mkdir(exist_ok=True); db = sqlite3.connect(DB)
    if (LABELS / "labels.json").exists(): sys.exit("labels/labels.json already exists. Move it first, so finished labels are not mismatched.")
    f = pd.read_sql("SELECT f.text, f.defect_id, d.name FROM fact_complaint f JOIN dim_defect d USING (defect_id) WHERE d.vague=0 AND LENGTH(f.text) BETWEEN 80 AND 1200", db).sample(REAL + DECOY, random_state=11).reset_index(drop=True)
    names = pd.read_sql("SELECT defect_id, name FROM dim_defect WHERE vague=0", db); rng = np.random.default_rng(11); f["decoy"] = 0
    for i in range(REAL, REAL + DECOY): f.loc[i, ["name", "decoy"]] = [names[names.defect_id != f.defect_id[i]].name.sample(1, random_state=int(rng.integers(1e9))).iloc[0], 1]
    f = f.sample(frac=1, random_state=5).reset_index(drop=True); f["n"] = f.index
    f[["n", "defect_id", "decoy"]].to_csv(LABELS / "key.csv", index=False)
    items = json.dumps(f[["n", "text", "name"]].to_dict("records")).replace("<", "\\u003c")
    (LABELS / "label.html").write_text(PAGE.replace("ITEMS", items), encoding="utf-8"); print("labels/label.html")


PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width"><title>Label complaints</title>
<style>:root{color-scheme:light dark}body{font:18px/1.55 system-ui;max-width:680px;margin:40px auto;padding:0 20px}button{font:inherit;padding:10px 18px;margin:0 8px 8px 0;border-radius:8px;border:1px solid #888;cursor:pointer}#name{font-size:26px;font-weight:650;margin:6px 0 20px}#text{border-left:3px solid #257de0;padding-left:16px;min-height:200px}progress{width:100%}small{color:#777}</style>
<progress id=bar max=200></progress><p><small id=pos></small></p><p>Does this complaint describe the problem below?</p><div id=name></div><p id=text></p>
<p><button data-a=yes>Yes (Y)</button><button data-a=no>No (N)</button><button data-a=unsure>Unsure (U)</button><button id=back>Back (B)</button></p>
<p><button id=save>Download labels</button> <small>Progress is saved in this browser. When finished, put labels.json in the labels folder.</small></p>
<script>const I=ITEMS,K='recall-radar-labels',A=JSON.parse(localStorage[K]||'{}'),$=i=>document.getElementById(i);let i=I.findIndex(x=>!(x.n in A));if(i<0)i=I.length;
function draw(){const x=I[i],d=Object.keys(A).length;$('bar').max=I.length;$('bar').value=d;$('pos').textContent=d+' of '+I.length+' done';$('name').textContent=x?x.name:'All done. Download your labels.';$('text').textContent=x?x.text:''}
function put(a){if(i>=I.length)return;A[I[i].n]=a;localStorage[K]=JSON.stringify(A);i++;draw()}function back(){if(i>0){i--;draw()}}
document.querySelectorAll('[data-a]').forEach(b=>b.onclick=()=>put(b.dataset.a));$('back').onclick=back;addEventListener('keydown',e=>{const a={y:'yes',n:'no',u:'unsure'}[e.key.toLowerCase()];if(a)put(a);if(e.key.toLowerCase()=='b')back()});
$('save').onclick=()=>{const u=document.createElement('a');u.href=URL.createObjectURL(new Blob([JSON.stringify(Object.entries(A).map(([n,answer])=>({n:+n,answer})))]));u.download='labels.json';u.click()};draw()</script>"""


def main():
    o = load(); db = sqlite3.connect(DB); s = o["summaries"].values(); kept = sum(len(x["points"]) for x in s); drop = [w for x in s for w in x["dropped"]]
    g = part_agreement(); h = human(); vague = db.execute("SELECT SUM(vague), COUNT(*) FROM dim_defect").fetchone()
    cover = db.execute("SELECT AVG(1 - vague) FROM fact_complaint JOIN dim_defect USING (defect_id)").fetchone()[0]
    r = dict(parts=g, summaries=dict(findings=len(s), sentences_kept=kept, sentences_dropped=len(drop), reasons={w: drop.count(w) for w in sorted(set(drop))}),
             groups=dict(total=vague[1], hidden=vague[0], names_changed=len(REVIEW["rename"]), complaints_shown=round(cover, 3)), human=h)
    r["notes"] = [
        f"Grouping: owners pick a car part when they file, and the grouping never sees that choice. The group's usual part matched the owner's choice {g['agree']:.0%} of the time on {g['tested']:,} complaints. Always guessing \"{g['always_guess']}\" gets {g['baseline']:.0%}.",
        f"Names: a small local AI model named 120 groups. Claude, a larger AI assistant, then read typical complaints, corrected or reworded {len(REVIEW['rename'])} names, joined duplicates and hid {vague[0]} groups that mixed problems or were not about a fault. The groups shown cover {cover:.0%} of complaints. The small model had called every group clear, so its own opinion was not used.",
        f"Summaries: a sentence is shown only if its sources exist, its numbers appear in them, and its meaning is close to theirs. {len(drop)} of {kept + len(drop)} sentences failed and were removed. This catches invented numbers, not every mistake.",
        (f"Human check: a person agreed with the group on {h['correct']:.0%} of {h['labelled']} complaints (likely range {h['ci95'][0]:.0%} to {h['ci95'][1]:.0%}). They accepted {h['decoys_accepted']} of {h['decoys']} deliberately wrong names."
         if h else "Human check: not done yet. The figures above are automatic checks only.")]
    OUT.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8"); print(json.dumps(r, indent=1))


if __name__ == "__main__":
    page() if sys.argv[1:] == ["page"] else main()
