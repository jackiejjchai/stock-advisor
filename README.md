# Stock advisor

Every weekday after the US market closes, a GitHub Action:

1. downloads prices for the 30 stocks in `config.yaml` plus the S&P 500 index fund (SPY),
2. grades every call it made a month ago (did the stock beat the index?),
3. adjusts how much it trusts each of its 7 signals based on those grades,
4. makes today's calls under your risk settings, and
5. publishes the dashboard to GitHub Pages.

Its memory lives in `state/` and is committed back to the repo after each run, so every
change to the model is in the git history. The first run replays the past 3 years, using
only the data available on each replayed day, so there's a track record from day one.

**This is not financial advice.** It is an experiment that grades itself.

## One-time setup (about 5 minutes)

1. On github.com, click **New repository**. Name it (e.g. `stock-advisor`) and make it
   **Private** or Public (Pages on a private repo needs a paid plan, so use Public unless you have one).
   Don't add a README.
2. In this folder, run (replace `YOUR-NAME`):
   ```
   git remote add origin https://github.com/YOUR-NAME/stock-advisor.git
   git push -u origin main
   ```
3. On the repo page: **Settings → Pages → Build and deployment → Source: GitHub Actions**.
4. **Actions** tab → **daily-advisor** → **Run workflow**. In a couple of minutes, the
   dashboard link appears in the run summary (`https://YOUR-NAME.github.io/stock-advisor/`).

After that it runs every weekday on its own.

## Changing settings

Edit `config.yaml` (on github.com is fine) and commit:

- `capital`: the dollar amount the dashboard splits for you.
- `risk_level`: `low` (default), `medium`, or `high`.
- `universe`: the stocks to track.

If you change the stock list, delete the `state/` folder so it re-replays history with the new list.

## Running locally

```
pip install -r requirements.txt
python -m pytest tests -q
python -m advisor.pipeline      # writes state/ and site/index.html
```
