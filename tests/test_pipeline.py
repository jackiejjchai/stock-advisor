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


def test_ticker_dropped_from_prices_does_not_crash(prices, cfg, tmp_path):
    run(prices.iloc[:590], cfg, tmp_path)
    run(prices.drop(columns=["AAA"]), cfg, tmp_path)  # e.g. a download failure today
    preds = _read(tmp_path)
    aaa = preds[preds["ticker"] == "AAA"]
    # AAA's last calls are still waiting to be graded, not thrown away
    assert aaa["outcome_date"].isna().sum() > 0


def test_ticker_gone_for_good_is_given_up_after_grace(prices, cfg, tmp_path):
    from advisor.pipeline import GRACE_DAYS
    run(prices.iloc[:550], cfg, tmp_path)
    run(prices.drop(columns=["AAA"]), cfg, tmp_path)  # 50 days later
    preds = _read(tmp_path)
    aaa = preds[preds["ticker"] == "AAA"]
    was_pending = aaa["date"] > prices.index[549 - HORIZON]
    old = aaa[was_pending & (aaa["date"] <= prices.index[599 - HORIZON - GRACE_DAYS])]
    assert len(old) > 0
    assert old["outcome_date"].notna().all() and old["label"].isna().all()
    recent = aaa[aaa["date"] > prices.index[599 - HORIZON - GRACE_DAYS]]
    assert recent["outcome_date"].isna().all()


def test_gap_on_outcome_day_is_regraded_later(prices, cfg, tmp_path):
    p = prices.iloc[:580].copy()
    p.iloc[-1, p.columns.get_loc("BBB")] = np.nan  # Yahoo is late with BBB today
    run(p, cfg, tmp_path)
    run(prices, cfg, tmp_path)
    preds = _read(tmp_path)
    row = preds[(preds["ticker"] == "BBB") & (preds["date"] == prices.index[579 - HORIZON])]
    assert row["label"].notna().all()


def test_live_since_is_recorded_once(prices, cfg, tmp_path):
    run(prices.iloc[:580], cfg, tmp_path)
    first = json.loads((tmp_path / "latest.json").read_text())["live_since"]
    assert first == str(prices.index[579].date())
    run(prices, cfg, tmp_path)
    assert json.loads((tmp_path / "latest.json").read_text())["live_since"] == first
