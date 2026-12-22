"""Meaning vectors from a local sentence model. Cached per text, so reruns are instant."""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")     # never contact the network
import hashlib, re, sys, time
import numpy as np
from radar.data import ROOT
from radar.defects import NAMES

MODEL = ROOT / "data" / "models" / "all-MiniLM-L6-v2"
CACHE = ROOT / "data" / "vectors"
FORM = [r"^tl\*", r"\*(tr|tt|jb|ld|js|tgw|kb|cn|bf|sc|dt|jj)\b", r"the (approximate )?failure mileage was[^.]*\.?",
        r"the vin was (not available|unknown|unavailable)[^.]*\.?", r"the contact owns an?[^.]*\.",
        r"the contact stated that", r"the manufacturer was (not )?(notified|made aware|contacted)[^.]*\.?",
        r"the vehicle was not (diagnosed|repaired)[^.]*\.?",
        # recall opening: "X (X) is recalling certain ... vehicles manufactured ... ."
        r"^.{0,120}?\bis recalling\b.*?\bvehicles\b[^.]*\.", r"\b(19|20)\d\d\b"]
FORM = [re.compile(p, re.I | re.S) for p in FORM]


def tidy(text):
    t = text
    for p in FORM: t = p.sub(" ", t)
    t = " ".join(w for w in t.lower().split() if re.sub(r"\W", "", w) not in NAMES or w in ("general", "focus"))
    return t if len(t) > 15 else text.lower()


def embed(texts, max_len=128, batch=64, log=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    tidied = [tidy(t) for t in texts]
    keys = [hashlib.md5(f"{max_len}|{t}".encode()).hexdigest() for t in tidied]
    store = {}
    for f in CACHE.glob("*.npz"):
        z = np.load(f); store.update(zip(z["k"].tolist(), z["v"]))
    todo = {k: t for k, t in zip(keys, tidied) if k not in store}
    if todo:
        import torch                              # slow to load, so only when needed
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL); net = AutoModel.from_pretrained(MODEL).eval()
        items = sorted(todo.items(), key=lambda x: len(x[1])); t0 = time.time()
        for a in range(0, len(items), 8192):      # saved in chunks, so an interruption loses little
            part = items[a:a + 8192]; out = []
            with torch.inference_mode():
                for b in range(0, len(part), batch):
                    x = tok([t for _, t in part[b:b + batch]], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
                    m = x["attention_mask"].unsqueeze(-1); h = net(**x).last_hidden_state
                    out.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=1).numpy().astype(np.float16))
            k = [i for i, _ in part]; v = np.concatenate(out)
            np.savez(CACHE / f"{k[0]}.npz", k=np.array(k), v=v); store.update(zip(k, v))
            if log: print(f"  {a+len(part):,}/{len(items):,} in {time.time()-t0:.0f}s", flush=True)
    return np.stack([store[k] for k in keys]).astype(np.float32)
