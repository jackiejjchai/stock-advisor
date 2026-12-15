"""Daily pipeline: grade old calls, learn from them, make today's calls.

The same `run` does the first-time 3-year replay and each daily update: it walks
every trading day after the last one it has predicted, so re-running on the same
data does nothing.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from advisor.decide import decide
from advisor.model import OnlineLogit
from advisor.signals import MIN_HISTORY, SIGNALS, compute_signals

HORIZON = 20          # trading days (~1 month)
BACKFILL_DAYS = 756   # ~3 years of replay on first run
GRACE_DAYS = 10      # wait this many extra trading days for a missing price before giving up
LEARNING_RATE = 0.005  # slow: faster rates chased last month's winners and were overconfident
PRED_COLS = ["date", "ticker", *SIGNALS, "vol_63", "proba", "call", "reason",
             "outcome_date", "fwd_rel_return", "label"]


def _load(state_dir: Path):
    pf = state_dir / "predictions.csv"
    if pf.exists():
        preds = pd.read_csv(pf, parse_dates=["date", "outcome_date"])
    else:
        preds = pd.DataFrame(columns=PRED_COLS)
    mf = state_dir / "model.json"
    model = OnlineLogit.from_dict(json.loads(mf.read_text())) if mf.exists() else OnlineLogit(len(SIGNALS), lr0=LEARNING_RATE)
    wf = state_dir / "weights_history.csv"
    weights = pd.read_csv(wf) if wf.exists() else pd.DataFrame(
        columns=["date", "n_graded", "bias", *SIGNALS])
    return preds, model, weights


def _grade(rows: list[dict], prices: pd.DataFrame, d_i: int, benchmark: str) -> list[dict]:
    """Grade pending rows whose outcome day (date + HORIZON trading days) is <= day d_i.

    If a price is missing (ticker not downloaded today, or Yahoo is late), the row stays
    pending and is retried on later runs; after GRACE_DAYS more trading days it is closed
    with no label. Only rows with a real label are returned for learning."""
    idx = prices.index
    graded = []
    for r in rows:
        if r["graded"]:
            continue
        pos = r.get("_pos")
        if pos is None:
            pos = r["_pos"] = int(idx.get_indexer([r["date"]])[0])
        if pos < 0 or pos + HORIZON > d_i:
            continue
        rel = np.nan
        if r["ticker"] in prices.columns:
            p0, p1 = prices.iloc[pos], prices.iloc[pos + HORIZON]
            rel = (p1[r["ticker"]] / p0[r["ticker"]] - 1) - (p1[benchmark] / p0[benchmark] - 1)
        if np.isfinite(rel):
            r.update(graded=True, outcome_date=idx[pos + HORIZON], fwd_rel_return=float(rel),
                     label=float(rel > 0))
            graded.append(r)
        elif pos + HORIZON + GRACE_DAYS <= d_i:
            r.update(graded=True, outcome_date=idx[pos + HORIZON])  # gave up: no label
    return graded


def run(prices: pd.DataFrame, cfg: dict, state_dir: Path, start=None) -> None:
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    bench = cfg["benchmark"]
    cols = [c for c in [*cfg["universe"], bench] if c in prices.columns]
    prices = prices[cols]
    idx = prices.index

    preds, model, weights = _load(state_dir)
    if len(preds):
        last = preds["date"].max()
        start_i = int(idx.searchsorted(last, side="right"))
    else:
        start_i = int(idx.searchsorted(pd.Timestamp(start))) if start is not None \
            else max(MIN_HISTORY, len(idx) - BACKFILL_DAYS)
    if start_i >= len(idx):
        return  # no new trading day: nothing to do

    rows = preds.to_dict("records")
    for r in rows:
        r["graded"] = pd.notna(r.get("outcome_date"))
    pending = [r for r in rows if not r["graded"]]
    new_weights = []
    latest = None

    for d_i in range(start_i, len(idx)):
        d = idx[d_i]
        # 1) grade calls whose month is up, and learn from them
        graded = _grade(pending, prices, d_i, bench)
        pending = [r for r in pending if not r["graded"]]
        if graded:
            X = np.array([[g[s] for s in SIGNALS] for g in graded], dtype=float)
            y = np.array([g["label"] for g in graded], dtype=float)
            model.update(X, y)
            new_weights.append({"date": d.date().isoformat(), "n_graded": len(graded),
                                "bias": model.bias, **dict(zip(SIGNALS, model.weights))})
        # 2) today's calls, using only data up to d
        scores = compute_signals(prices, d, bench)
        if scores.empty:
            continue
        proba = pd.Series(model.predict_proba(scores[SIGNALS].to_numpy()), index=scores.index)
        calls, alloc = decide(scores, proba, cfg["risk"], cfg["capital"])
        for t, c in calls.iterrows():
            rows.append({"date": d, "ticker": t, **scores.loc[t, SIGNALS + ["vol_63"]].to_dict(),
                         "proba": c["proba"], "call": c["call"], "reason": c["reason"],
                         "outcome_date": pd.NaT, "fwd_rel_return": np.nan, "label": np.nan,
                         "graded": False, "_pos": d_i})
            pending.append(rows[-1])
        latest = {"date": d.date().isoformat(), "allocation": alloc}

    out = pd.DataFrame(rows).drop(columns=["graded", "_pos"], errors="ignore")[PRED_COLS]
    out.to_csv(state_dir / "predictions.csv", index=False, date_format="%Y-%m-%d",
               lineterminator="\n")
    (state_dir / "model.json").write_text(json.dumps(model.to_dict(), indent=1))
    if new_weights:
        weights = pd.concat([weights, pd.DataFrame(new_weights)], ignore_index=True)
    weights.to_csv(state_dir / "weights_history.csv", index=False, lineterminator="\n")
    if latest:
        lf = state_dir / "latest.json"
        # live_since: the last replayed day; every call after it was made live, day by day
        prev = json.loads(lf.read_text()) if lf.exists() else {}
        latest["live_since"] = prev.get("live_since", latest["date"])
        lf.write_text(json.dumps(latest, indent=1))


def main() -> int:
    from advisor.config import load_config
    from advisor.dashboard import render
    from advisor.data import DataError, fetch_prices

    cfg = load_config("config.yaml")
    try:
        prices = fetch_prices(cfg["universe"] + [cfg["benchmark"]], years=4.5)
    except DataError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    state = Path("state")
    run(prices, cfg, state)
    render(cfg, prices, state, Path("site/index.html"))
    print("done:", json.loads((state / "latest.json").read_text()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
