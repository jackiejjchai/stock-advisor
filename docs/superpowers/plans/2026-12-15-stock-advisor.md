# Self-correcting Stock Advisor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A daily GitHub Actions job that scores ~30 US stocks, says Invest / Hold off for each with calibrated confidence, grades its own past calls, updates its signal weights, and publishes a static dashboard.

**Architecture:** Pure-Python pipeline. Prices → per-day cross-sectional signal scores → online logistic model → risk rules → calls + allocation. All state (predictions, weights history, model) is CSV/JSON in `state/`, committed back by the Action. A Jinja-free HTML renderer writes `site/index.html`, deployed to GitHub Pages.

**Tech Stack:** Python 3.12, pandas, numpy, yfinance, PyYAML, pytest. No other runtime deps.

**Spec:** `docs/superpowers/specs/2026-12-15-stock-advisor-design.md`

## Global Constraints

- Horizon H = 20 trading days. Label = 1 if stock's H-day forward return > SPY's H-day forward return, else 0.
- Benchmark ticker `SPY`; it is never a candidate itself.
- Risk presets (verbatim from spec): low = threshold 0.58, max 3 picks, exclude top-volatility third, 80% index / 20% picks; medium = 0.55, 5 picks, vol filter on, 60:40; high = 0.53, 8 picks, no vol filter, 40:60. Default `low`.
- No look-ahead: on date d, signals use only prices ≤ d; the model is updated only with predictions whose outcome date ≤ d, before predicting for d.
- Backfill replays ~3 years (756 trading days); data fetch covers 4.5 years so 12-month signals exist at the replay start.
- Data fetch failure must exit non-zero without writing to `state/`.
- Schedule: weekdays 22:00 UTC.

## Review Focus

- A ticker missing data on some days (IPO, halt, yfinance gap): it is skipped that day, never crashes the run or gets a NaN score fed to the model. → test in Task 2 and Task 4.
- Running the daily job twice on the same day: no duplicate predictions, no double model update. → test in Task 4.
- Daily run on a day with no new market data (holiday): no-op, exit 0. → test in Task 4.
- Zero stocks pass the risk rules: dashboard shows "No picks today — 100% index" rather than an empty table. → test in Task 3 and Task 5.
- Calibration buckets with very few samples: shown with their count, not hidden or divided by zero. → test in Task 5.

---

## File structure

```
config.yaml                    universe, capital, risk level
advisor/__init__.py
advisor/config.py              load_config, risk preset resolution
advisor/data.py                fetch + cache prices
advisor/signals.py             signal computation
advisor/model.py               OnlineLogit
advisor/decide.py              risk rules → calls + allocation
advisor/pipeline.py            backfill / daily orchestration, ledger I/O, CLI
advisor/dashboard.py           HTML rendering + scoreboard stats
state/                         predictions.csv, model.json, weights_history.csv, prices.csv
site/index.html                generated
.github/workflows/daily.yml
tests/...
requirements.txt
README.md                      setup steps for the owner
```

### Task 1: Config, data, signals

**Files:** Create `config.yaml`, `requirements.txt`, `advisor/__init__.py`, `advisor/config.py`, `advisor/data.py`, `advisor/signals.py`; Test `tests/test_config.py`, `tests/test_signals.py`

**Interfaces — Produces:**
- `load_config(path="config.yaml") -> dict` with keys `universe: list[str]`, `benchmark: str`, `capital: float`, `risk: dict(level, threshold, max_picks, vol_filter: bool, index_share: float)`.
- `fetch_prices(tickers: list[str], years: float) -> pd.DataFrame` — wide adjusted-close, DatetimeIndex, one column per ticker. Raises `DataError` if benchmark column empty or all-NaN.
- `SIGNALS: list[str]` = `["trend", "momentum", "reversal", "rel_strength", "low_vol", "drawdown", "rsi"]`
- `compute_signals(prices: pd.DataFrame, date, benchmark: str) -> pd.DataFrame` — index tickers (benchmark excluded, tickers lacking 253 valid prices up to `date` excluded), columns `SIGNALS` plus raw `vol_63` (annualized 63-day vol); each signal column is a cross-sectional rank mapped to [-1, 1].

Signal raw values (higher = more bullish before ranking):
- trend: `(P/SMA50 - 1) + (P/SMA200 - 1)`
- momentum: mean of 63/126/252-day returns
- reversal: minus 21-day return
- rel_strength: 126-day return minus SPY's 126-day return
- low_vol: minus `vol_63`
- drawdown: `P / max(P over 252d) - 1`
- rsi: `50 - RSI14` (oversold = bullish)
Rank mapping: with rank r in 1..n, score = `(r - 1)/(n - 1) * 2 - 1` (min → -1, max → 1). The model learns the sign, so a signal that is actually bearish gets a negative weight.

- [ ] Step 1: tests — `test_load_config_low_preset` (threshold 0.58, max_picks 3, vol_filter True, index_share 0.8); `test_signals_in_range` (synthetic 300-day prices for 5 tickers + SPY: every value in [-1,1], benchmark absent); `test_signals_no_lookahead` (changing prices after `date` leaves output identical); `test_signals_skip_short_history` (ticker with 100 days excluded, no NaN in output).
- [ ] Step 2: run `pytest tests -q`, expect failures (import errors).
- [ ] Step 3: implement. `fetch_prices` uses `yf.download(tickers, period=..., auto_adjust=True, progress=False)["Close"]`.
- [ ] Step 4: `pytest tests -q` passes.
- [ ] Step 5: commit `feat: config, price fetch, signals`.

### Task 2: Online model

**Files:** Create `advisor/model.py`; Test `tests/test_model.py`

**Interfaces — Produces:** `class OnlineLogit(n_features, lr0=0.05, l2=0.001)` with `predict_proba(X: np.ndarray) -> np.ndarray`, `update(X: np.ndarray, y: np.ndarray) -> None` (one mini-batch gradient step; lr = `lr0 / sqrt(1 + t/50)` where t counts batches; L2 shrinks weights, not bias), `weights: np.ndarray`, `bias: float`, `to_dict()/from_dict(d)`.

- [ ] Step 1: tests — fresh model predicts 0.5; `test_learns_signal` (synthetic: y = X[:,0] > 0 with noise, 300 batches → weight[0] largest and positive, accuracy > 0.7); `test_roundtrip_dict`; `test_update_ignores_nan_rows`.
- [ ] Step 2–4: fail, implement, pass.
- [ ] Step 5: commit `feat: online logistic model`.

### Task 3: Decisions

**Files:** Create `advisor/decide.py`; Test `tests/test_decide.py`

**Interfaces — Consumes:** `compute_signals` output + probabilities. **Produces:** `decide(scores: pd.DataFrame, proba: pd.Series, risk: dict, capital: float) -> tuple[pd.DataFrame, dict]` — frame indexed by ticker with `proba`, `call` ("Invest"/"Hold off"), `reason` (str: blocked by vol filter / below threshold / outside top N / passed), sorted by proba desc; dict `{"index": $, "picks": {ticker: $}}`.

Rules: vol filter excludes tickers with `vol_63` ≥ 2/3 quantile; then proba ≥ threshold; then top `max_picks`. Allocation: index share × capital to SPY, remainder split evenly; zero picks → 100% index.

- [ ] Step 1: tests — `test_vol_filter_blocks`, `test_max_picks_cap`, `test_no_picks_all_index` (allocation `{"index": capital, "picks": {}}`), `test_allocation_sums_to_capital`.
- [ ] Step 2–4: fail, implement, pass.
- [ ] Step 5: commit `feat: risk-aware decisions`.

### Task 4: Pipeline (ledger, grading, backfill, daily)

**Files:** Create `advisor/pipeline.py`; Test `tests/test_pipeline.py`

**Interfaces — Consumes:** all above. **Produces:**
- `run(prices, cfg, state_dir: Path, start=None) -> None` — single entry for both backfill and daily: loads state (model.json, predictions.csv), finds trading days in `prices` after the last predicted date (or from `start` if no state; default = 756 trading days before the last date), and for each day d in order: (1) grade ungraded predictions whose `outcome_date` ≤ d (outcome_date = H trading days after the prediction date, computed from the prices index), fill `fwd_rel_return`, `label`; (2) `model.update` with the signal rows of those newly graded predictions; append weights row to `weights_history.csv`; (3) compute signals for d, predict, `decide`, append prediction rows (`date, ticker, <signals>, vol_63, proba, call`). Saves state at the end.
- CLI: `python -m advisor.pipeline` → load config, fetch 4.5 years, `run`, then `dashboard.render`. Exits 1 on `DataError` before touching state.

Idempotency follows from "days after last predicted date": rerunning same day = no new days = no-op.

- [ ] Step 1: tests with synthetic prices (deterministic random walk, 6 tickers + SPY, 600 days) and tmp state dir: `test_backfill_creates_state`; `test_no_lookahead_grading` (every graded row's outcome_date ≤ the date at which the model update that used it happened — assert by checking weights_history row count equals number of distinct grading days and that no prediction is graded with an outcome_date beyond the last price date); `test_rerun_is_noop` (second `run` leaves files byte-identical); `test_incremental_equals_full` (run on first 550 days then on 600 equals running on 600 at once, predictions identical); `test_missing_ticker_days` (NaN-gapped ticker → no crash, no NaN proba).
- [ ] Step 2–4: fail, implement, pass.
- [ ] Step 5: commit `feat: pipeline with self-grading and backfill`.

### Task 5: Dashboard

**Files:** Create `advisor/dashboard.py`; Test `tests/test_dashboard.py`. Read the `dataviz` skill before writing chart code.

**Interfaces — Produces:** `scoreboard(preds: pd.DataFrame) -> dict` (`n_graded`, `hit_rate_invest`, `hit_rate_all`, `calibration`: list of `{bucket, n, predicted, actual}` with 0.1-wide buckets, `invest_vs_spy`: mean fwd_rel_return of Invest calls, `cumulative`: date series of equal-weight Invest-pick excess return vs SPY); `render(cfg, prices, state_dir, out_path) -> None`.

Page content, in order: today's date + headline ("2 picks today" / "No picks today — keep 100% in the index"); allocation in dollars; table of all stocks (call, confidence %, top 3 signal contributions = weight × score, 6-month sparkline); track record (hit rate, Invest-vs-SPY, cumulative excess chart, calibration table with counts); current signal weights + weights-over-time chart; plain-language "how to read this" and "not financial advice" note. Inline SVG, no external JS.

- [ ] Step 1: tests — `test_scoreboard_empty` (no graded rows → n_graded 0, no exception); `test_calibration_small_bucket` (bucket with n=1 present with n shown); `test_render_no_picks` (HTML contains "No picks today"); `test_render_writes_file`.
- [ ] Step 2–4: fail, implement, pass.
- [ ] Step 5: commit `feat: dashboard`.

### Task 6: Automation + real run

**Files:** Create `.github/workflows/daily.yml`, `README.md`, `.gitignore`.

Workflow: on `schedule: "0 22 * * 1-5"` and `workflow_dispatch`; permissions `contents: write, pages: write, id-token: write`; setup-python 3.12, `pip install -r requirements.txt`, `python -m advisor.pipeline`, commit `state/` back (skip if no diff), upload `site/` and deploy with `actions/deploy-pages`.

- [ ] Step 1: run `python -m advisor.pipeline` locally against real data; expect `state/` populated (~756 prediction days) and `site/index.html` written; open it and check it renders.
- [ ] Step 2: commit state + site + workflow; README lists owner steps (create repo, push, Settings → Pages → Source: GitHub Actions, run workflow once).
