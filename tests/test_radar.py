import numpy as np, pandas as pd
from radar import backtest as B, data as D

LINES = ["ford a", "honda b", "kia c", "hyundai d"]


def test_alerts_never_use_the_future():
    X = np.random.default_rng(0).poisson(np.linspace(0.3, 4, 60), (4, 6, 60)); X[0, 1, 30:] += 9
    full, _, _ = B.alerts(X, LINES, 6, 1e-3, True)
    assert full.any()
    for t in range(8, 60, 6):
        assert (B.alerts(X[..., :t], LINES, 6, 1e-3, True)[0] == full[..., :t]).all()


def test_only_the_unusual_unit_alerts():
    X = np.full((4, 6, 24), 3); X[0, 2, 18:] = 20
    A, _, _ = B.alerts(X, LINES, 6, 1e-6, False)
    assert {(i, k) for i, k, _ in zip(*np.nonzero(A))} == {(0, 2)}


def test_sister_make_is_not_a_peer():
    X = np.full((4, 6, 24), 3); X[2:, 2, :] = 20     # kia and hyundai share the defect
    A, _, _ = B.alerts(X, LINES, 6, 1e-6, False)
    assert A[2, 2].any() and A[3, 2].any() and not A[:2, 2].any()


def _r(rows):
    r = pd.DataFrame(rows, columns=["campaign", "line", "date", "part", "years", "summary"])
    r["date"] = pd.to_datetime(r.date); return r.assign(first=D.first_recalls(r))


def test_first_recall_rules():
    r = _r([("1", "ford a", "2015-01-01", "engine", {2012, 2013}, "x"), ("2", "ford a", "2016-01-01", "engine", {2013}, "x"),
            ("3", "ford a", "2016-02-01", "engine", {2018}, "x"), ("4", "ford a", "2016-03-01", "seats", {2013}, "Expanding recall"),
            ("5", "honda b", "2016-03-01", "engine", {2013}, "x")])
    assert r["first"].tolist() == [True, False, True, False, True]


def test_truth_window_and_eligibility():
    E = B.ends(B.months("2014-12")); r = _r([("1", "ford a", "2013-03-15", "engine", {2012}, "x")])
    hit, el = B.truth(r, [[2]], LINES, 6, E)
    assert np.flatnonzero(hit[0, 2]).tolist() == list(range(14, 26))   # Mar 2012 .. Feb 2013
    assert el[0, 2, 25] and not el[0, 2, 26] and hit.sum() == 12


def test_score_matches_hand_count():
    A = np.zeros((4, 6, 3), bool); A[0, 0, 1] = A[1, 1, 1] = True
    hit = np.zeros_like(A); hit[0, 0, 1] = True; O = np.ones(A.shape, int)
    s = B.score(A, O, hit, np.ones_like(A), LINES, 0, 3, sims=50)
    assert (s["alerts"], s["hits"], s["precision"]) == (2, 1, .5) and abs(s["chance"] - 1 / 24) < 1e-12
