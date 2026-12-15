import json

import numpy as np
import pandas as pd

from advisor.dashboard import render, scoreboard
from advisor.pipeline import run


def _preds(rows):
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df


def test_scoreboard_empty():
    df = _preds([{"date": "2024-01-02", "ticker": "A", "proba": 0.6, "call": "Invest",
                  "fwd_rel_return": np.nan, "label": np.nan}])
    s = scoreboard(df)
    assert s["n_graded"] == 0
    assert s["hit_rate_invest"] is None
    assert s["calibration"] == []
    assert s["cumulative"] == []


def test_calibration_small_bucket():
    rows = [{"date": "2024-01-02", "ticker": f"T{i}", "proba": 0.52, "call": "Hold off",
             "fwd_rel_return": 0.01 if i % 2 else -0.01, "label": float(i % 2)} for i in range(10)]
    rows.append({"date": "2024-01-02", "ticker": "X", "proba": 0.71, "call": "Invest",
                 "fwd_rel_return": 0.05, "label": 1.0})
    s = scoreboard(_preds(rows))
    b = {c["bucket"]: c for c in s["calibration"]}
    assert b["70–80%"]["n"] == 1 and b["70–80%"]["actual"] == 1.0
    assert b["50–60%"]["n"] == 10 and b["50–60%"]["actual"] == 0.5
    assert s["hit_rate_invest"] == 1.0
    assert s["hit_rate_all"] == 6 / 11


def test_render_writes_file(prices, cfg, tmp_path):
    run(prices, cfg, tmp_path / "state")
    out = tmp_path / "site" / "index.html"
    render(cfg, prices, tmp_path / "state", out)
    html = out.read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>")
    for t in cfg["universe"]:
        assert t in html
    assert "Track record" in html and "not financial advice" in html.lower()


def test_render_no_picks(prices, cfg, tmp_path):
    state = tmp_path / "state"
    run(prices, cfg, state)
    preds = pd.read_csv(state / "predictions.csv")
    last = preds["date"] == preds["date"].max()
    preds.loc[last, "call"] = "Hold off"
    preds.to_csv(state / "predictions.csv", index=False)
    latest = json.loads((state / "latest.json").read_text())
    latest["allocation"] = {"index": 1000.0, "picks": {}}
    (state / "latest.json").write_text(json.dumps(latest))
    out = tmp_path / "index.html"
    render(cfg, prices, state, out)
    assert "No picks today" in out.read_text(encoding="utf-8")


def test_scoreboard_skill_vs_coin_flip():
    rows = [{"date": "2024-01-02", "ticker": f"T{i}", "proba": 0.8 if i % 2 else 0.2,
             "call": "Hold off", "fwd_rel_return": 0.0, "label": float(i % 2)} for i in range(10)]
    s = scoreboard(_preds(rows))
    assert s["skill"] > 0  # confident and right: better than a coin flip
    rows = [dict(r, label=1 - r["label"]) for r in rows]
    assert scoreboard(_preds(rows))["skill"] < 0  # confident and wrong


def test_scoreboard_tracks_top3_even_without_invest_calls():
    rows = []
    for d in ["2024-01-02", "2024-01-03"]:
        for i in range(5):  # T4 has the highest proba and is the only winner
            rows.append({"date": d, "ticker": f"T{i}", "proba": 0.40 + i * 0.01, "call": "Hold off",
                         "fwd_rel_return": 0.03 if i == 4 else -0.01, "label": float(i == 4)})
    s = scoreboard(_preds(rows))
    assert s["n_invest"] == 0
    assert s["top3_hit"] == 1 / 3
    assert abs(s["top3_typical"] - (0.03 - 0.01 - 0.01) / 3) < 1e-12
    # two start days, each in its own slice of 20: average slice gained 2 * (1/300) / 20
    assert len(s["cumulative"]) == 2 and abs(s["cumulative"][-1]["value"] - 2 / 300 / 20) < 1e-12
    assert s["cumulative"][0]["picks"] == ["T4", "T3", "T2"]


def _graded_days(n_days, rel_for_day):
    rows = []
    for k, d in enumerate(pd.bdate_range("2024-01-01", periods=n_days)):
        for i in range(4):
            rel = rel_for_day(k) if i == 3 else -0.01
            rows.append({"date": d, "ticker": f"T{i}", "proba": 0.4 + i * 0.01, "call": "Hold off",
                         "fwd_rel_return": rel, "label": float(rel > 0)})
    return _preds(rows)


def test_cumulative_does_not_depend_on_start_day():
    # one huge winner on day 0 only: a single "every 20th day" path would be dominated by it
    s = scoreboard(_graded_days(40, lambda k: 3.0 if k == 0 else 0.01))
    assert s["cumulative"][-1]["value"] < 0.2


def test_typical_month_is_median_not_mean():
    s = scoreboard(_graded_days(40, lambda k: 3.0 if k == 0 else 0.01))
    assert abs(s["top3_typical"] - (0.01 - 0.01 - 0.01) / 3) < 1e-12


def test_live_results_are_separated():
    preds = _graded_days(40, lambda k: 0.01)
    s = scoreboard(preds, live_since=str(preds["date"].unique()[29].date()))
    assert s["n_live_graded"] == 10 * 4


def test_tiny_weights_are_called_too_small():
    from advisor.dashboard import _weight_bars
    from advisor.signals import SIGNALS
    html = _weight_bars({s: 0.01 for s in SIGNALS})
    assert html.count("too small to matter") == len(SIGNALS)
