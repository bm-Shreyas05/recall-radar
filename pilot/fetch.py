"""Fetch complaints and recalls per vehicle from the public NHTSA API (cached, resumable)."""
import json, sys, time, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
MODELS = """honda:accord honda:civic honda:cr-v honda:odyssey toyota:camry toyota:corolla
toyota:rav4 toyota:highlander nissan:altima nissan:rogue nissan:sentra ford:escape
ford:explorer ford:fusion ford:focus chevrolet:malibu chevrolet:equinox chevrolet:cruze
jeep:cherokee jeep:grand_cherokee hyundai:sonata hyundai:elantra kia:optima subaru:outback""".split()
YEARS = range(2012, 2020)
ENDPOINTS = {"complaints": "complaints/complaintsByVehicle", "recalls": "recalls/recallsByVehicle"}


def fetch(job):
    kind, make, model, year = job
    out = RAW / f"{kind}_{make}_{model}_{year}.json"
    if out.exists():
        return "cached"
    q = urllib.parse.urlencode({"make": make, "model": model.replace("_", " "), "modelYear": year})
    err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(f"https://api.nhtsa.gov/{ENDPOINTS[kind]}?{q}",
                                         headers={"User-Agent": "Mozilla/5.0"})
            data = json.load(urllib.request.urlopen(req, timeout=40))
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            tmp.replace(out)
            return "fetched"
        except Exception as e:
            err = e
            # The API answers 400 with an empty, "successful" body when a vehicle has no records.
            if isinstance(e, urllib.error.HTTPError) and e.code == 400:
                body = json.loads(e.read() or b"{}")
                if body.get("results") == []:
                    out.write_text(json.dumps(body), encoding="utf-8")
                    return "fetched"
            time.sleep(2 * (attempt + 1))
    return f"FAILED {out.name}: {err}"


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = [(k, *m.split(":"), y) for m in MODELS for y in YEARS for k in ENDPOINTS]
    t = time.time()
    with ThreadPoolExecutor(6) as pool:
        res = list(pool.map(fetch, jobs))
    fails = [r for r in res if r.startswith("FAILED")]
    print(f"{len(jobs)} jobs, {res.count('fetched')} fetched, {res.count('cached')} cached, "
          f"{len(fails)} failed in {time.time()-t:.0f}s")
    print("\n".join(fails))
    sys.exit(bool(fails))
