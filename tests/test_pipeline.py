import json

import numpy as np
import pandas as pd

from advisor.pipeline import HORIZON, run
from advisor.signals import SIGNALS


def _read(state):
    return pd.read_csv(state / "predictions.csv", parse_dates=["date", "outcome_date"])


def test_backfill_creates_state(prices, cfg, tmp_path):
    run(prices, cfg, tmp_path)
    preds = _read(tmp_path)
    assert (tmp_path / "model.json").exists()
    assert (tmp_path / "weights_history.csv").exists()
    assert json.loads((tmp_path / "latest.json").read_text())["date"] == str(prices.index[-1].date())
    assert preds["date"].max() == prices.index[-1]
    assert preds["proba"].between(0, 1).all()
    graded = preds[preds["label"].notna()]
    assert len(graded) > 0
    # nothing predicted in the last HORIZON days can be graded yet
    assert preds.loc[preds["date"] > prices.index[-HORIZON - 1], "label"].isna().all()
    assert set(SIGNALS) <= set(preds.columns)


def test_grading_uses_exact_horizon(prices, cfg, tmp_path):
    run(prices, cfg, tmp_path)
    preds = _read(tmp_path)
    g = preds[preds["label"].notna()].iloc[0]
    pos = prices.index.get_loc(g["date"])
    assert g["outcome_date"] == prices.index[pos + HORIZON]
    p0, p1 = prices.iloc[pos], prices.iloc[pos + HORIZON]
    expect = (p1[g["ticker"]] / p0[g["ticker"]] - 1) - (p1["SPY"] / p0["SPY"] - 1)
    assert np.isclose(g["fwd_rel_return"], expect)
    assert g["label"] == float(expect > 0)


def test_no_lookahead(prices, cfg, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    run(prices, cfg, a)
    altered = prices.copy()
    altered.iloc[450:] *= np.linspace(1, 5, len(altered) - 450)[:, None]
    run(altered, cfg, b)
    pa, pb = _read(a), _read(b)
    cutoff = prices.index[449]
    cols = ["date", "ticker", "proba", "call"]
    assert pa.loc[pa["date"] <= cutoff, cols].equals(pb.loc[pb["date"] <= cutoff, cols])


def test_rerun_is_noop(prices, cfg, tmp_path):
    run(prices, cfg, tmp_path)
    before = {f.name: f.read_bytes() for f in tmp_path.iterdir()}
    run(prices, cfg, tmp_path)
    after = {f.name: f.read_bytes() for f in tmp_path.iterdir()}
    assert before == after


def test_incremental_equals_full(prices, cfg, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    start = prices.index[300]
    run(prices.iloc[:550], cfg, a, start=start)
    run(prices, cfg, a)
    run(prices, cfg, b, start=start)
    pa, pb = _read(a), _read(b)
    pd.testing.assert_frame_equal(pa, pb)
    assert json.loads((a / "model.json").read_text()) == json.loads((b / "model.json").read_text())


def test_missing_ticker_days(prices, cfg, tmp_path):
    p = prices.copy()
    p.iloc[350:360, p.columns.get_loc("AAA")] = np.nan
    run(p, cfg, tmp_path)
    preds = _read(tmp_path)
    assert preds["proba"].notna().all()
    day = p.index[355]
    assert "AAA" not in set(preds.loc[preds["date"] == day, "ticker"])


def test_pipeline_uses_slow_learning_rate(prices, cfg, tmp_path):
    from advisor.pipeline import LEARNING_RATE
    run(prices, cfg, tmp_path)
    assert json.loads((tmp_path / "model.json").read_text())["lr0"] == LEARNING_RATE == 0.005
