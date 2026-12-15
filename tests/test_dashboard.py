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
    assert abs(s["top3_vs_spy"] - (0.03 - 0.01 - 0.01) / 3) < 1e-12
    assert len(s["cumulative"]) == 1 and abs(s["cumulative"][0]["value"] - 1 / 300) < 1e-12
    assert s["cumulative"][0]["picks"] == ["T4", "T3", "T2"]
