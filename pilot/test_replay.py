import numpy as np, pandas as pd
import replay as R


def test_group_mapping():
    assert R.group("FUEL SYSTEM, GASOLINE:DELIVERY") == "fuel"
    assert R.group(" GASOLINE") is None and R.group("UNKNOWN OR OTHER") is None
    assert R.group("SEATS") == "seats" and R.group("SEAT BELTS:FRONT") == "seat belts"


def test_alerts_never_use_the_future():
    X = np.random.default_rng(1).poisson(np.linspace(0.2, 6, 60), (40, 60))
    full, _ = R.alerts(X)
    assert full.any()
    for t in range(5, 60, 7):
        assert (R.alerts(X[:, :t])[0] == full[:, :t]).all()


def test_burst_alerts_once_then_silent():
    X = np.zeros((1, 40), int); X[0, 20:30] = 8
    assert np.flatnonzero(R.alerts(X)[0][0]).tolist() == [20]


def _case(recall_day):
    c = pd.DataFrame([("a b", "2015", "engine", pd.Timestamp("2016-01-05"), 0)] +
                     [("a b", "2015", "engine", pd.Timestamp("2018-03-10"), i) for i in range(1, 10)] +
                     [("a b", "2015", "brakes", pd.Timestamp("2018-03-10"), 99)],
                     columns=["line", "year", "group", "filed", "odi"])
    r = pd.DataFrame([("a b", "2015", "engine", pd.Timestamp(recall_day), "X", "E")],
                     columns=["line", "year", "group", "date", "campaign", "component"])
    return R.evaluate(c, r, sims=20)


def test_recall_after_alert_counts():
    s, E = _case("2018-05-01"); assert s["precision"] == 1 and E.caught.all() and E.lead[0] == 31


def test_recall_same_month_does_not_count():
    s, E = _case("2018-03-28"); assert s["precision"] == 0 and not E.caught.any()
