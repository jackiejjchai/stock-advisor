import pandas as pd
import pytest

from advisor.config import resolve_risk
from advisor.decide import decide


def _scores(vols):
    return pd.DataFrame({"vol_63": vols}, index=[f"T{i}" for i in range(len(vols))])


def test_vol_filter_blocks():
    scores = _scores([0.10, 0.20, 0.90])
    proba = pd.Series([0.6, 0.6, 0.9], index=scores.index)
    calls, _ = decide(scores, proba, resolve_risk("low"), 1000)
    assert calls.loc["T2", "call"] == "Hold off"
    assert "volatile" in calls.loc["T2", "reason"]
    assert calls.loc["T0", "call"] == "Invest"


def test_no_vol_filter_on_high():
    scores = _scores([0.10, 0.20, 0.90])
    proba = pd.Series([0.6, 0.6, 0.9], index=scores.index)
    calls, _ = decide(scores, proba, resolve_risk("high"), 1000)
    assert calls.loc["T2", "call"] == "Invest"


def test_max_picks_cap():
    scores = _scores([0.1] * 6)
    proba = pd.Series([0.9, 0.8, 0.7, 0.66, 0.65, 0.64], index=scores.index)
    calls, alloc = decide(scores, proba, resolve_risk("low"), 1000)
    assert list(calls.index[calls["call"] == "Invest"]) == ["T0", "T1", "T2"]
    assert "top" in calls.loc["T3", "reason"]
    assert calls.index[0] == "T0"  # sorted by proba desc


def test_no_picks_all_index():
    scores = _scores([0.1, 0.2])
    proba = pd.Series([0.5, 0.4], index=scores.index)
    calls, alloc = decide(scores, proba, resolve_risk("low"), 1000)
    assert (calls["call"] == "Hold off").all()
    assert alloc == {"index": 1000, "picks": {}}


def test_allocation_sums_to_capital():
    scores = _scores([0.1, 0.1, 0.1])
    proba = pd.Series([0.7, 0.7, 0.2], index=scores.index)
    calls, alloc = decide(scores, proba, resolve_risk("low"), 1000)
    assert alloc["index"] == pytest.approx(800)
    assert alloc["picks"] == {"T0": pytest.approx(100), "T1": pytest.approx(100)}
    assert alloc["index"] + sum(alloc["picks"].values()) == pytest.approx(1000)
