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
