# Self-correcting stock advisor — design

Date: 2026-12-15

## Intent

The owner is a beginner investor who wants to make money. They want a dashboard that
says, per stock, **invest or don't**, with the evidence behind each call. Everything runs
on its own every day. The system grades its own past calls and shifts weight toward the
signals that were right, so its confidence comes from a real track record. The owner
treats the output as input to their own decision, not as an order.

The owner delegated all "how" decisions. Everything below the Goals section is the
builder's call unless marked otherwise.

## Goals

- A daily automated run with zero manual steps, on GitHub Actions (owner's choice).
- A dashboard on a free URL that works on a phone, showing for each stock:
  the call (Invest / Hold off), its confidence, the signals behind it, and a price chart.
- Self-correction: every call is stored, graded when its outcome window ends, and the
  signal weights are updated from those grades.
- An honest scoreboard: the model's real hit rate, and how its picks did against simply
  buying the S&P 500 index (SPY).
- Fast start (owner's choice): on first run, replay roughly 3 years of history day by day
  so the weights and track record already exist on day one.

## Non-goals

- Day trading, intraday data, options, crypto.
- Placing trades or connecting to a brokerage.
- Paid data sources or API keys.

## Anti-goals (failure even if it "works")

- Inflated confidence. If the model's 70% calls come true about 50% of the time, the
  dashboard is lying. Confidence must be calibrated and the calibration shown.
- Look-ahead leakage. The replay must use only data available on each replayed day;
  otherwise the track record is fake.
- Hiding that the model loses to the index, when it does.

## Decisions (builder's calls, stated to the owner)

- **Horizon:** a call means "over the next 20 trading days (~1 month), this stock beats
  SPY." Monthly suits a beginner (fewer trades, less noise than daily) and still gives
  many graded outcomes to learn from. Measuring against SPY rather than "goes up"
  stops the model from looking smart just because the whole market rose.
- **Universe:** about 30 large, liquid US stocks across sectors (e.g. AAPL, MSFT, NVDA,
  AMZN, GOOGL, META, JPM, V, JNJ, UNH, XOM, PG, KO, COST, WMT, HD, ...), plus SPY as the
  benchmark. Editable in one config file.
- **Data:** daily prices from Yahoo Finance via `yfinance` (free, no key).
- **Signals (each one a "voter"):** trend (price vs 50/200-day averages), momentum
  (3/6/12-month return), short-term reversal (1-month return), relative strength vs SPY,
  volatility (lower is better), drawdown from 52-week high, RSI. Each is turned into a
  cross-sectional rank score in [-1, 1] across the universe on that day.
- **Learning:** an online logistic model over the signal scores. After each outcome is
  known, one gradient step with L2 shrinkage toward zero; a decaying learning rate. Every
  weight change is logged so the dashboard can show how the weights evolved.
  Output = probability of beating SPY. Call = **Invest** when probability ≥ 0.55,
  otherwise **Hold off**.
- **Risk profile (owner's stated situation: low risk appetite, small capital, may change
  later):** a `risk` block in the config, defaulting to `low`, so it can be changed in
  one place later. Under `low`:
  - Invest threshold raised to probability ≥ 0.58.
  - At most 3 Invest calls at a time (small capital can't spread across many stocks).
  - Stocks in the most volatile third of the universe are never called Invest.
  - Suggested split: 80% of capital in the index (SPY) as the default safe core, 20%
    split evenly across the Invest picks. If there are no picks, 100% index.
  - The owner sets `capital` in the config; the dashboard shows the split in dollars.
  `medium` loosens these to 0.55 / 5 picks / 60:40 with the volatility filter still on;
  `high` to 0.53 / 8 picks / 40:60 with no volatility filter.
- **Calibration check:** reliability table (predicted bucket vs actual hit rate) over the
  graded history, shown on the dashboard.
- **Storage:** CSV/JSON files committed back to the repo by the Action (predictions,
  outcomes, weights history). Simple, versioned, no database.
- **Dashboard:** static HTML page generated each run and served by GitHub Pages.
- **Schedule:** weekdays at 22:00 UTC (after US market close).

## Approaches considered

1. **Signal voters with self-adjusting weights (chosen).** Explainable: every call can
   be traced to which signals pushed it and how much each one is trusted. Learning is
   slow and steady, which resists overfitting to noise.
2. **Machine-learning model (e.g. gradient boosting) retrained daily.** Can fit more
   patterns, but it's a black box for a beginner and badly overfits noisy stock data.
3. **Fixed rules, no learning.** Simple, but it doesn't meet the core ask that the
   system corrects itself.

## Constraints

- The owner has no GitHub CLI installed; the owner will need to create the repo, push,
  and turn on Pages (a short guided step-by-step).
- GitHub Actions free tier: the run must stay well under a few minutes.
- yfinance can break or rate-limit; the run must fail loudly and not corrupt stored data.

## Left to the builder

- File layout, module names, test approach.
- Exact page styling, within: clear, mobile-friendly, call + confidence first.
