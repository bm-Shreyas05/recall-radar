import numpy as np, pandas as pd
from radar import backtest as B
from radar.final import FastLift, per_line


def test_per_line_totals_match_score():
    rng = np.random.default_rng(3); sh = (4, 6, 30)
    A, hit, el = rng.random(sh) < .1, rng.random(sh) < .2, rng.random(sh) < .8; O = rng.integers(1, 9, sh)
    n, h, e, own = per_line(A, O, hit, el, 5, 25).sum(1); s = B.score(A, O, hit, el, list("abcd"), 5, 25, sims=5)
    assert (n, h) == (s["alerts"], s["hits"]) and abs(h / e - s["lift"]) < 1e-9 and abs(h / own - s["lift_same_line"]) < 1e-9


def test_fast_lift_is_exact():
    rng = np.random.default_rng(4); lines = list("abcd"); E = B.ends(B.months("2014-12"))
    A, O = rng.random((4, 6, 48)) < .2, rng.integers(0, 9, (4, 6, 48))
    r = pd.DataFrame(dict(line=rng.choice(lines, 12), date=pd.Timestamp("2011-06-15") + pd.to_timedelta(rng.integers(0, 1300, 12), "D"),
                          first=rng.random(12) < .7))
    links = np.array([rng.choice(6, 2, replace=False) for _ in range(12)])
    s = per_line(A, O, *B.truth(r, links, lines, 6, E), 5, 40).sum(1)
    f = FastLift(A, O, links, B.days_until(r, E), 5, 40)
    assert s[1] > 0 and abs(f(pd.Index(lines).get_indexer(r.line), r["first"].to_numpy()) - s[1] / s[2]) < 1e-9
