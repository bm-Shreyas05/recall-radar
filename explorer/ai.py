"""Local AI writing: names each defect group and summarises the main findings, then checks the output.
Runs through Ollama on this machine. Results are cached, so an interrupted run resumes."""
import json, re, sqlite3, sys, time, urllib.request
import numpy as np
from explorer.build import DB, REVIEW
from radar import data as D, embed

MODEL = "llama3.2:3b"
CACHE = D.ROOT / "explorer" / "ai_output.json"        # committed, so the site can be rebuilt without a model


def ask(prompt, schema, tokens):
    body = dict(model=MODEL, prompt=prompt, stream=False, format=schema, keep_alive="10m",
                options=dict(temperature=0, seed=0, num_predict=tokens, num_ctx=3072, num_thread=8))
    q = urllib.request.Request("http://localhost:11434/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(json.load(urllib.request.urlopen(q, timeout=300))["response"])


def load(): return json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {"names": {}, "summaries": {}}
def save(o): CACHE.write_text(json.dumps(o, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def excerpts(db, defect, line=None, n=8, size=260):
    """The most typical complaints, one per distinct text, so copy-pasted complaints count once."""
    q = """SELECT f.odi, f.text FROM fact_complaint f JOIN dim_car c USING (car_id) WHERE f.defect_id=? {} AND LENGTH(f.text) > 60
           GROUP BY SUBSTR(f.text, 1, 120) ORDER BY MAX(f.closeness) DESC LIMIT ?"""
    rows = db.execute(q.format("AND c.line=?" if line else ""), [defect, *([line] if line else []), n]).fetchall()
    return [(odi, embed.tidy(t)[:size]) for odi, t in rows]


NAME = {"type": "object", "required": ["problem", "clear"], "properties": {
    "problem": {"type": "string"}, "clear": {"type": "boolean"}}}


def name(db, k, words):
    ex = "\n".join(f"- {t}" for _, t in excerpts(db, k))
    return ask(f"""These car owner complaints were grouped because they are similar.
{ex}
Common words: {words}

Name the single car problem most of them share, in 2 to 6 plain words, like "Hood opens while driving" or "Transmission shudders at low speed". Do not name a car brand.
Set clear to false if they do not share one specific problem.""", NAME, 60)


SUMMARY = {"type": "object", "required": ["points"], "properties": {"points": {"type": "array", "minItems": 2, "maxItems": 3, "items": {
    "type": "object", "required": ["text", "sources"], "properties": {
        "text": {"type": "string"}, "sources": {"type": "array", "minItems": 1, "maxItems": 3, "items": {"type": "integer"}}}}}}}


def check(point, texts, vec=embed.embed):
    """Keep a sentence only if its sources exist, its numbers appear in them, and it means something close to one of them."""
    src = [s for s in dict.fromkeys(point["sources"]) if 1 <= s <= len(texts)]
    if not src or len(src) < len(set(point["sources"])): return None, "source does not exist"
    joined = " ".join(texts[s - 1] for s in src)
    if set(re.findall(r"\d+", point["text"])) - set(re.findall(r"\d+", joined)): return None, "number not in source"
    E = vec([point["text"]] + [texts[s - 1] for s in src]); sim = E[1:] @ E[0]
    good = [s for s, x in zip(src, sim) if x >= 0.45]
    return (dict(text=point["text"].strip(), sources=good), None) if good else (None, "not close to its source")


def summarise(db, line, k):
    ex = excerpts(db, k, line)
    out = ask("Complaints from owners about the same car problem:\n" + "\n".join(f"[{i}] {t}" for i, (_, t) in enumerate(ex, 1)) +
              "\n\nWrite 2 or 3 short factual sentences on what owners report: what happens, when it happens, and what the dealer did. "
              "Use only facts stated above. For each sentence, list the numbers of the complaints that say it.", SUMMARY, 260)
    kept, dropped = [], []
    for p in out["points"]:
        ok, why = check(p, [t for _, t in ex])
        if ok: kept.append(dict(text=ok["text"], odi=[ex[s - 1][0] for s in ok["sources"]]))
        else: dropped.append(why)
    return dict(points=kept, dropped=dropped)


def findings(db, n):
    """Top findings: clearly named defects, enough complaints, ranked by the cautious lower bound."""
    return db.execute("""SELECT u.line, u.defect_id FROM mart_unusual u JOIN dim_defect d USING (defect_id)
        WHERE d.vague = 0 AND u.observed >= 40 AND u.low > 1.5 ORDER BY u.low * MIN(u.observed, 400) / 400.0 DESC LIMIT ?""", (n,)).fetchall()


def apply_names(db, names):
    """Machine names, then the recorded review. The model called every group clear, so its own flag is not used."""
    for k, v in names.items():
        t = " ".join(w.upper() if w.lower() in ("cvt", "abs", "tpms", "ptu") else w.lower() for w in v["problem"].strip().rstrip(".").split())
        db.execute("UPDATE dim_defect SET name=?, vague=? WHERE defect_id=?", (REVIEW["rename"].get(k, (t[0].upper() + t[1:]))[:60], int(k in REVIEW["hide"]), int(k)))
    db.commit()


def main(what, limit):
    db = sqlite3.connect(DB); o = load(); t0 = time.time(); done = 0
    if what == "names":
        for k, w in db.execute("SELECT defect_id, words FROM dim_defect ORDER BY defect_id"):
            if str(k) not in o["names"] and done < limit:
                o["names"][str(k)] = name(db, k, w); save(o); done += 1
        apply_names(db, o["names"])
    else:
        for line, k in findings(db, 60):
            if f"{line}|{k}" not in o["summaries"] and done < limit:
                o["summaries"][f"{line}|{k}"] = summarise(db, line, k); save(o); done += 1
    db.commit(); print(f"{done} {what} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10**6)
