import sqlite3
import numpy as np
from explorer.build import SQL, scrub, shrink


def test_private_details_are_removed():
    t = scrub("Call me 555-123-4567 or (555) 123-4567, joe.b@mail.com VIN 5NPEB4AC1DH123456 see https://x.co/a at 70 MPH in 2015")
    assert "555" not in t and "joe" not in t and "5NPEB" not in t and "x.co" not in t and "70 MPH in 2015" in t


def test_street_addresses_go_but_ordinary_phrases_stay():
    assert "Collier" not in scrub("dealer at 1090 Collier Drive, Dallas, TX 75201 refused")
    assert "Albemarle" not in scrub("parked at 27 Albemarle Road. I was taking my son")
    for t in ("on a 50 mph road it died", "on 6/24/2015 on highway I drove, it died, in rain", "after a 20 minute drive home it stalled", "at 65 mph on the highway, the car died", "I had 45 miles to drive, it died"): assert scrub(t) == t


def test_shrinkage_distrusts_small_counts():
    rng = np.random.default_rng(0); true = rng.gamma(1.5, 1 / 1.5, 400); exp = rng.uniform(5, 60, 400)   # real spread
    ratio, low = shrink(np.r_[3, 300, rng.poisson(true * exp)], np.r_[.5, 50, exp])
    assert ratio[0] < 4 and abs(ratio[1] - 6) < .6 and low[1] > low[0] and (low < ratio).all()
    assert (true >= low[2:]).mean() > .9                   # the 5% bound holds about 95% of the time


def test_expected_uses_other_families_of_the_same_model_year():
    db = sqlite3.connect(":memory:"); db.executescript((SQL / "schema.sql").read_text())
    cars = [(1, "kia a", "kia", "hyundai", 2012), (2, "hyundai b", "hyundai", "hyundai", 2012), (3, "ford c", "ford", "ford", 2012), (4, "ford c", "ford", "ford", 2013)]
    db.executemany("INSERT INTO dim_car VALUES (?,?,?,?,?)", cars); db.executemany("INSERT INTO dim_defect (defect_id) VALUES (?)", [(0,), (1,)])
    rows = [(1, 0)] * 8 + [(1, 1)] * 2 + [(2, 0)] * 9 + [(2, 1)] + [(3, 0)] * 1 + [(3, 1)] * 3 + [(4, 0)] * 50
    db.executemany("INSERT INTO fact_complaint VALUES (?,?,?,?,'2015-01-01',0,0,0,1,'x')", [(i, i, c, d) for i, (c, d) in enumerate(rows)])
    # 2013 has only one family, so it has no peers to compare with: drop it here as the real data always has peers.
    db.execute("DELETE FROM fact_complaint WHERE car_id=4"); db.executescript((SQL / "marts.sql").read_text())
    e = dict(((l, d), x) for l, d, x in db.execute("SELECT line, defect_id, expected FROM mart_unusual"))
    assert abs(e["kia a", 0] - 10 * 1 / 4) < 1e-9          # peers are Ford 2012 only: 1 of 4
    assert abs(e["ford c", 0] - 4 * 17 / 20) < 1e-9


def test_unsupported_summary_sentences_are_dropped():
    from explorer.ai import check
    fake = lambda close: lambda t: np.array([[1, 0]] + [[1, 0] if close else [0, 1]] * (len(t) - 1), float)
    texts = ["hood opened at 60 mph", "dealer refused repair"]; p = lambda t, s: dict(text=t, sources=s)
    assert check(p("Hoods opened at 60 mph.", [1]), texts, fake(True))[0]["sources"] == [1]
    assert check(p("Hoods opened at 70 mph.", [1]), texts, fake(True))[1] == "number not in source"
    assert check(p("Hoods opened.", [1, 9]), texts, fake(True))[1] == "source does not exist"
    assert check(p("Engines caught fire.", [1]), texts, fake(False))[1] == "not close to its source"


def test_reviewed_names_are_unique_and_not_for_hidden_groups():
    from explorer.build import REVIEW
    names = [n.lower() for n in REVIEW["rename"].values()]
    joined = {str(k) for g in REVIEW["join"] for k in g[1:]}
    assert len(names) == len(set(names)) and all(len(n) <= 60 for n in names)
    assert not set(REVIEW["rename"]) & (set(REVIEW["hide"]) | joined)
