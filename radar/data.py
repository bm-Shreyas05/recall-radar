"""Load complaints and recalls with an enforced cut-off date."""
import json, re
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FETCHED = pd.Timestamp("2026-12-22")
DEV_END = pd.Timestamp("2018-12-31")
AWARE = r"recall|campaign|bulletin|\btsb\b|class action|lawsuit|nhtsa"

PARTS = [("ENGINE", "engine"), ("POWER TRAIN", "powertrain"), ("ELECTRICAL SYSTEM", "electrical"),
         ("STEERING", "steering"), ("SERVICE BRAKES", "brakes"), ("PARKING BRAKE", "brakes"),
         ("FUEL", "fuel"), ("STRUCTURE", "structure"), ("AIR BAGS", "airbags"),
         ("VEHICLE SPEED CONTROL", "speed control"), ("EXTERIOR LIGHTING", "lighting"),
         ("VISIBILITY", "visibility"), ("FORWARD COLLISION", "driver assist"),
         ("LANE DEPARTURE", "driver assist"), ("SUSPENSION", "suspension"),
         ("ELECTRONIC STABILITY", "stability"), ("TRACTION CONTROL", "stability"),
         ("SEAT BELTS", "seat belts"), ("SEATS", "seats"), ("WHEELS", "wheels/tires"),
         ("TIRES", "wheels/tires"), ("BACK OVER", "backup camera"), ("LATCHES", "latches")]


def part(component):
    return next((g for p, g in PARTS if component.startswith(p)), component.split(":")[0].lower())


def _files(kind):
    for f in sorted(RAW.glob(f"{kind}_*.json")):
        _, make, rest = f.stem.split("_", 2)
        model, year = rest.rsplit("_", 1)
        yield make, f"{make} {model.replace('_', ' ')}", int(year), \
            json.loads(f.read_text(encoding="utf-8"))["results"]


def complaints(until, drop_aware=True):
    rows = [(make, line, year, x["odiNumber"], x["dateComplaintFiled"], x["summary"] or "",
             bool(x["crash"]), bool(x["fire"]), (x["numberOfInjuries"] or 0) + (x["numberOfDeaths"] or 0) > 0,
             sorted({g for p, g in PARTS for n in x["components"].split(",") if n.startswith(p)}))
            for make, line, year, xs in _files("complaints") for x in xs]
    c = pd.DataFrame(rows, columns=["make", "line", "year", "odi", "filed", "text",
                                    "crash", "fire", "hurt", "parts"])
    c["filed"] = pd.to_datetime(c.filed, format="%m/%d/%Y")
    c = c[c.filed <= until].drop_duplicates(["line", "year", "odi"])
    if drop_aware:
        c = c[~c.text.str.contains(AWARE, case=False)]
    return c.sort_values(["filed", "odi"]).reset_index(drop=True)


def recalls(until):
    """One row per campaign and model line."""
    out = {}
    for make, line, year, xs in _files("recalls"):
        for x in xs:
            q = out.setdefault((x["NHTSACampaignNumber"], line), dict(
                campaign=x["NHTSACampaignNumber"], make=make, line=line, years=set(),
                date=pd.to_datetime(x["ReportReceivedDate"], format="%d/%m/%Y"),
                part=part(x["Component"]), summary=x["Summary"] or "", component=x["Component"]))
            q["years"].add(year)
    r = pd.DataFrame(out.values())
    r = r[r.date <= until].sort_values(["date", "campaign"]).reset_index(drop=True)
    return r.assign(first=first_recalls(r))


def first_recalls(r):
    repeat = r.summary.str.contains(r"previously (?:repaired|recalled)|expand", case=False).to_numpy()
    first = []
    for i, q in enumerate(r.itertuples()):
        prior = r.iloc[:i]
        prior = prior[(prior.line == q.line) & (prior.part == q.part) & (prior.campaign != q.campaign)]
        first.append(not repeat[i] and not any(y & q.years for y in prior.years))
    return np.array(first, bool)
