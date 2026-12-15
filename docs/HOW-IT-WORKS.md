# How the stock advisor works

This explains the whole project from start to finish: what happens each day, how every number
is calculated, how the model learns, and how to read the dashboard. File names in brackets
point to where each part lives in the code.

---

## 1. The question it answers

For each of 30 large US stocks, every trading day:

> **Will this stock do better than the S&P 500 index fund (SPY) over the next month?**

- "Next month" means the next **20 trading days**, about one calendar month.
- "Do better" means the stock's return minus SPY's return over those 20 days is above zero.
  Each call is graded 1 (beat the index) or 0 (didn't).

Why compare against the index instead of asking "will it go up"? In a rising market almost
every stock goes up, so a model that always says "up" would look smart without knowing anything.
Beating the index is the real test, because the index is what you could buy with zero effort.

Each stock gets a **confidence**: the model's estimated chance, from 0% to 100%, that it beats
the index. That confidence, together with your risk settings, becomes **Invest** or **Hold off**.

---

## 2. What happens every weekday

Every weekday at 22:00 UTC (after the US market has closed), GitHub runs
[.github/workflows/daily.yml](../.github/workflows/daily.yml). The job does this in order:

1. **Runs the tests** (`pytest`). If any fail, it stops and nothing changes.
2. **Downloads prices** (section 3).
3. **Catches up on every trading day since the last run.** Usually that's one day. If GitHub
   skipped a day, it processes each missed day in order. For each day:
   1. **Grade** the calls made 20 trading days earlier (section 6).
   2. **Learn** from those grades by adjusting the signal weights (section 5).
   3. **Score** every stock on that day's signals (section 4).
   4. **Predict**: turn the scores into a confidence for each stock (section 5).
   5. **Decide**: apply your risk rules to get Invest / Hold off and a money split (section 7).
4. **Saves its memory** to the `state/` folder and commits it back to the repo
   (section 8), so tomorrow's run continues from where today's left off.
5. **Builds the dashboard** page and publishes it to GitHub Pages (section 9).

The order inside each day matters. Grading and learning only use calls whose month has fully
ended. The predictions for day *d* are made with the model as it stood on day *d*, using only
prices up to day *d*. Nothing ever uses information from the future.

Running it twice on the same day changes nothing, because there is no new day to process.
The same goes for holidays.

Code: [advisor/pipeline.py](../advisor/pipeline.py), function `run`.

---

## 3. Getting the data

Code: [advisor/data.py](../advisor/data.py)

- Prices come from Yahoo Finance via the free `yfinance` library. No account or key is needed.
- It downloads **4.5 years** of daily closing prices for the 30 stocks plus SPY. The extra
  time before the replay period (section 10) is needed because some signals look back a full year.
- Prices are **adjusted** for dividends and stock splits. A 2-for-1 split doesn't look
  like a 50% crash, and dividends count as part of the return.
- **Retries:** tickers that fail to download are retried up to 3 times. It waits 10 seconds
  before the second try and 30 before the third, because Yahoo sometimes rate-limits.
- **When it gives up:** the run fails, and nothing is saved, if SPY is missing or more than 10%
  of the stocks are still missing after retries. If only one or two are missing, it warns and
  continues without them for that day.
- **Unfinished days are ignored:** if the run happens before 4:30pm New York time, today's
  row is dropped. During market hours it holds live, still-moving prices rather than closing prices.
- Days where SPY has no price (holidays, partial rows) are dropped.

---

## 4. The seven signals

Code: [advisor/signals.py](../advisor/signals.py)

On each day, every stock gets seven numbers. Each one is a common rule of thumb investors use.
"Price" means the adjusted closing price on that day. All look-backs count trading days.

| Signal (dashboard name) | Raw calculation | Idea behind it |
|---|---|---|
| **Trend** | (price ÷ 50-day average − 1) + (price ÷ 200-day average − 1) | Stocks above their averages are in an uptrend |
| **Momentum** | average of the 3-, 6- and 12-month returns | Recent winners tend to keep winning for a while |
| **Pullback** | minus the 1-month return | Last month's losers sometimes bounce back |
| **Beating the market** | 6-month return minus SPY's 6-month return | Stocks already beating the index may continue |
| **Calm price** | minus the volatility (see below) | Steadier stocks may be safer |
| **Near its high** | price ÷ highest price of the past year − 1 | Stocks near their highs show strength |
| **Oversold** | 50 − RSI(14) | RSI measures how hard a stock was recently bought or sold; low RSI means "sold off hard" |

**Volatility** (`vol_63`) is how much the price swings day to day. It's the standard deviation
of the last 63 daily log returns, scaled to a yearly figure (× √252). Besides being a
signal, it's also used by the risk filter in section 7.

**Making signals comparable (ranking).** The raw values are on very different scales: a return
of 0.05, an RSI gap of 20, and so on. So on each day, the stocks are ranked against each other
on each signal, and the ranks are stretched onto a scale from **−1 to +1**:

    score = (rank − 1) ÷ (number of stocks − 1) × 2 − 1

The stock with the highest raw value that day gets +1, the lowest −1, and the middle one about 0.
A score therefore says "compared with the other 29 stocks today", not "good in absolute terms".

**Which stocks are scored on a given day:**
- the stock must have a price on that day, and
- it must have at least 253 days of price history, so every look-back is possible.

SPY itself is never scored; it is only the yardstick.

**No peeking:** each day's signals are computed only from prices up to and including that day.
A test changes all later prices and checks that the earlier signals stay exactly the same.

---

## 5. The model and how it learns

Code: [advisor/model.py](../advisor/model.py)

### Making a prediction

The model is a **logistic regression**: one weight per signal plus a starting offset (the "bias").

    z = bias + w_trend × trend + w_momentum × momentum + … + w_oversold × oversold
    confidence = 1 ÷ (1 + e^(−z))

- A positive weight means "when this signal is high, the stock tended to beat the index".
- A negative weight means the opposite: the model learned to read the signal backwards.
- A weight near 0 means the signal didn't help.
- On the very first day every weight is 0, so every stock gets exactly 50%: "I don't know".

### How it corrects itself

Each day, the calls whose 20-trading-day month just ended are graded (section 6). The model
then takes **one small correction step** using all of those graded calls together:

    error  = confidence it gave − actual result (1 or 0)
    each weight moves against (average of error × that signal's score) + a small shrink term
    the bias moves against the average error

In plain words:
- If it was confident a stock would win and it lost, the weights of the signals that pushed it
  toward "win" go down a little.
- If it was right, they go up a little.
- The **shrink term** (L2, 0.001) gently pulls every weight back toward 0, so a signal has to
  keep proving itself to keep its weight.

**Step size (learning rate):** `0.005 ÷ √(1 + t/50)`, where *t* is the number of days it has
learned so far. Steps start small and get smaller over time, so later lessons nudge the model
rather than overturn it.

**Why such small steps?** During development the model was replayed over 3 years at different
speeds. Faster learning (0.05) made it chase whatever worked last month and become
overconfident: calls it rated 60–70% only came true 45% of the time. Slower learning kept
its confidence closest to reality. The trade-off is that it adapts slowly if something truly changes.

Every weight change is recorded in `state/weights_history.csv`, so you can see exactly how its
trust in each signal changed over time.

---

## 6. Grading old calls

Code: [advisor/pipeline.py](../advisor/pipeline.py), function `_grade`

For a call made on day *d* about a stock:

    stock return = price on (d + 20 trading days) ÷ price on d − 1
    SPY return   = same for SPY
    extra return = stock return − SPY return       (stored as fwd_rel_return)
    label        = 1 if extra return > 0, else 0

A call is graded on the first run that has a price 20 trading days after it was made.

**If a price is missing on the grading day** (Yahoo is late, or the stock failed to download),
the call is not thrown away. It stays waiting and is retried on later runs. If the price still
hasn't appeared after **10 more trading days** (for example, the company was bought out or
delisted), the call is closed with no grade and the model doesn't learn from it.

---

## 7. From confidence to Invest / Hold off

Code: [advisor/decide.py](../advisor/decide.py) and [advisor/config.py](../advisor/config.py)

Your `risk_level` in [config.yaml](../config.yaml) picks one of three presets:

| Setting | low (default) | medium | high |
|---|---|---|---|
| Minimum confidence to Invest | 58% | 55% | 53% |
| Most picks at once | 3 | 5 | 8 |
| Leave out the most volatile third of stocks | yes | yes | no |
| Share of money that always stays in the index | 80% | 60% | 40% |

Each day, the checks run in this order. The first one a stock fails becomes the "Why this call" text:

1. **Too volatile?** (low and medium only) If the stock's volatility is *above* the level where
   two thirds of stocks are calmer, it's a Hold off: "too volatile for your risk level".
2. **Confident enough?** If confidence is below the minimum, it's a Hold off:
   "confidence below 58%".
3. **In the top N?** The stocks that passed both checks are sorted by confidence. Only the top
   3 (for low) become **Invest**; the rest are "not in top 3".

**How the money is split** (`capital` in `config.yaml`, e.g. $1,000):
- With picks: 80% goes to the index fund (SPY), and the other 20% is split evenly across the
  picks. With 2 picks: $800 in SPY, $100 in each pick.
- With no picks: 100% in the index fund.

---

## 8. The model's memory (`state/` folder)

Everything the model knows is in four plain files, committed to git after every run.
Every past state is in the git history.

| File | What it holds |
|---|---|
| `predictions.csv` | One row per stock per day: date, ticker, the 7 signal scores, volatility, confidence, call, reason, and once graded, outcome date, extra return and label |
| `model.json` | The current weights, bias, learning settings and how many days it has learned |
| `weights_history.csv` | The weights after every learning day |
| `latest.json` | Today's date, the money split, and `live_since` (see section 10) |

`predictions.csv` grows by about 30 rows (~8 KB) per trading day, roughly 2 MB a year.

---

## 9. The dashboard, explained

Code: [advisor/dashboard.py](../advisor/dashboard.py). It's one self-contained HTML page with
no outside scripts. It follows your device's light/dark setting.

### Top: today's advice
- **Headline:** "N picks today", or "No picks today — keep 100% in the index".
- **How to split $X:** a bar and dollar amounts from section 7.
- A line restating your risk rules.

### Every stock, today
One row per stock, sorted by confidence:
- **Call:** ✓ Invest or – Hold off.
- **Confidence:** the model's chance it beats the index over the next month.
- **Top reasons:** the three signals that moved this stock's confidence the most. A signal's
  push is its weight × the stock's score on it. ▲ pushed toward Invest and ▼ pushed away.
  If even the biggest push is tiny (under 0.05), it says "no strong signal".
  Note: "▲ Calm price" on a jumpy stock can happen. When the model has learned a *negative*
  weight for Calm price, a low (jumpy) score times a negative weight gives a positive push.
- **Why this call:** which rule from section 7 decided it.
- **Last 6 months:** a small price chart; the dot is today.

### Track record
Every number here comes only from calls that have been graded.

| Tile | How it's calculated | How to read it |
|---|---|---|
| **Better than a coin flip?** | Skill score = 1 − (the model's log-loss ÷ the log-loss of always saying 50%). Log-loss is the standard penalty for confident wrong guesses | 0% = no better than guessing 50% every time. Shows "No" at 0% or below, "Barely" under +1%, "Yes" above |
| **Invest calls that beat the index** | Share of graded Invest calls with label 1, next to the share of *all* calls that beat the index ("a random stock") | It only means something if it's clearly higher than the random-stock figure |
| **Model's top 3 each day beat the index** | Each day, take the 3 highest-confidence stocks, *ignoring your risk rules*, and count how often they won. "Typical month" is the median, across days, of those 3 stocks' average extra return | Shows whether the model's rankings carry any edge, even when it recommends nothing. Median rather than average, so a few huge winners can't flatter it |
| **Top 3 vs index, all months so far** | Imagine your money split into 20 slices. Each slice buys that day's top 3 on a different day of the month and swaps them a month later. Each slice compounds its monthly extra returns, and the tile shows the average slice | Averaging over every start day means the number doesn't depend on a lucky or unlucky start date. It's an approximation: it compounds the extra return rather than the two separate returns |
| **Live calls (not replay)** | How many calls made after launch have been graded so far, and how often the live top 3 beat the index | The most trustworthy number, but it takes months to build up |

- **The chart** plots that 20-slice "top 3 vs index" result over time.
- **Is the confidence honest? (calibration):** graded calls are grouped by what the model said
  (40–50%, 50–60% and so on). Each group shows how many calls it has, the average confidence,
  and how often those calls actually came true. "✓ honest" appears when the two are within
  5 points and there are at least 30 calls. Groups with fewer than 30 say "too few to judge".

### What the model has learned
- **Bars:** the current weight of each signal. Blue = positive, red = negative. The scale
  always runs to at least ±0.25, so tiny weights draw as tiny bars. Any weight under 0.05 is
  labelled "too small to matter"; otherwise it says "helps" or "hurts".
- **How the weights changed over time:** one small chart per signal, built from `weights_history.csv`.

---

## 10. The 3-year replay ("fast start")

On the very first run there is no memory, so `run` starts **756 trading days (about 3 years)
back** and walks forward one day at a time. It uses exactly the same steps as a normal daily run:
grade, learn, predict, decide. On each replayed day it sees only data up to that day.
That gives the model a learning history and the dashboard a track record from day one.

- The last replayed day is saved as `live_since` in `latest.json`. Every call after that date
  was made live, one day at a time. The "Live calls" tile counts only those.
- **Caution, hindsight bias:** the replay uses *today's* list of 30 large companies. We already
  know these companies survived and grew over the past 3 years (NVDA and AVGO, for example). A
  real investor 3 years ago wouldn't have known which ones to pick. This makes replay numbers
  look better than real life would have been. Trust the live numbers more as they build up.

---

## 11. What it found so far (as of 2026-12-14)

- **Skill score: −0.03%.** Over about 22,000 graded calls, the seven signals did *not* predict
  which of these 30 large stocks would beat the index over a month. That's in line with decades of
  research: big, heavily traded stocks are very hard to beat using public price patterns.
- Because the model has no real edge, its confidence stays between about 47% and 53%. It
  **never reaches the 58% your low-risk setting requires**, so the advice has been "keep 100% in
  the index" on every day of the replay.
- The model's top 3 each day beat the index 51% of the time, essentially a coin flip, with a
  typical month of about +0.0%.

The honest reading: **for now, the index fund is the right call.** The system keeps grading
itself every day. If a real pattern appears, the weights grow, the confidence spreads out, the
skill score turns positive, and Invest calls start to appear. All of that will be visible on
the dashboard.

---

## 12. What you can change

All of these are in [config.yaml](../config.yaml), and you can edit them directly on github.com:

| Setting | Effect |
|---|---|
| `capital` | The dollar amount the dashboard splits for you. Only affects the displayed amounts |
| `risk_level` | `low`, `medium` or `high` (see section 7). Takes effect on the next run |
| `universe` | The list of stocks. **If you change it, delete the `state/` folder** so it replays history with the new list |
| `benchmark` | The yardstick index (default SPY) |

Deeper settings live in the code:

| Setting | Value | Where |
|---|---|---|
| Month length | 20 trading days | `HORIZON` in [advisor/pipeline.py](../advisor/pipeline.py) |
| Replay length | 756 trading days | `BACKFILL_DAYS` in [advisor/pipeline.py](../advisor/pipeline.py) |
| Learning speed | 0.005 | `LEARNING_RATE` in [advisor/pipeline.py](../advisor/pipeline.py) |
| Wait for missing prices | 10 trading days | `GRACE_DAYS` in [advisor/pipeline.py](../advisor/pipeline.py) |
| Risk presets | see section 7 | `RISK_PRESETS` in [advisor/config.py](../advisor/config.py) |

---

## 13. Known limitations

- **Free data:** Yahoo Finance can be late, wrong or briefly unavailable. The retries and the
  10-day grace period soften this, but don't eliminate it.
- **One month only:** the model only judges one-month moves. It says nothing about holding a
  stock for years.
- **Costs and taxes are ignored:** trading fees, spreads and taxes would reduce any real gains.
- **GitHub may pause the schedule:** it can pause scheduled jobs in repos with no activity for
  60 days. The daily commits from the job may or may not count as activity; if the dashboard
  stops updating, open the Actions tab and re-enable the workflow.
- **This is not financial advice.** It is an experiment that grades itself in public. Never
  invest money you may need soon.
