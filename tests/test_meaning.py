import numpy as np
from radar import backtest as B, embed
from radar.tune2 import lift


def test_tidy_drops_boilerplate_but_keeps_the_defect():
    t = embed.tidy("TL* THE CONTACT OWNS A 2013 NISSAN ALTIMA. THE CONTACT STATED THAT THE HOOD UNLATCHED. THE FAILURE MILEAGE WAS 9,000.")
    assert "hood unlatched" in t and "altima" not in t and "mileage" not in t and "2013" not in t
    r = embed.tidy("Nissan North America, Inc. (Nissan) is recalling certain model year 2013 Altima vehicles manufactured March 6, 2012. The hood latch may bind.")
    assert r == "the hood latch may bind."


def test_fast_lift_equals_full_score():
    rng = np.random.default_rng(0); sh = (4, 6, 30)
    A, hit, el = rng.random(sh) < .1, rng.random(sh) < .2, rng.random(sh) < .8; O = rng.integers(1, 9, sh)
    s = B.score(A, O, hit, el, list("abcd"), 5, 25, sims=5)
    assert abs(lift(A, O, hit, el, 5, 25) - s["lift"]) < 1e-9
