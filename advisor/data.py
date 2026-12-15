"""Download daily adjusted close prices, retrying tickers that fail."""
import sys
import time

import pandas as pd

MAX_RETRIES = 3
BACKOFF_SECONDS = [10, 30]  # wait before the 2nd and 3rd attempt (Yahoo rate-limits)
MAX_MISSING_SHARE = 0.10  # more than this many tickers still missing = treat the run as failed


class DataError(RuntimeError):
    pass


def _yf_download(tickers, **kw):
    import yfinance as yf
    return yf.download(tickers, **kw)


def _close(raw, tickers) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    return close


def drop_unfinished_day(close: pd.DataFrame, now_ny: pd.Timestamp) -> pd.DataFrame:
    """Drop today's row while the US market is still open (before 16:30 New York time):
    it holds live intraday prices, not closing prices."""
    today = now_ny.tz_localize(None).normalize()
    if now_ny.hour * 60 + now_ny.minute < 16 * 60 + 30:
        return close[close.index < today]
    return close


def fetch_prices(tickers: list[str], years: float, download=_yf_download,
                 sleep=time.sleep) -> pd.DataFrame:
    """`tickers[-1]` is the benchmark. Returns wide adjusted closes, one column per ticker."""
    end = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=int(years * 365.25))
    kw = dict(start=start.date().isoformat(), end=end.date().isoformat(),
              auto_adjust=True, progress=False, threads=False)
    frames, todo = [], list(tickers)
    for attempt in range(MAX_RETRIES):
        if attempt:
            sleep(BACKOFF_SECONDS[attempt - 1])
        try:
            close = _close(download(todo, **kw), todo)
        except Exception as e:  # network / API failure: retry the same set
            print(f"warning: download attempt failed: {e}", file=sys.stderr)
            continue
        got = [t for t in close.columns if close[t].notna().any()]
        if got:
            frames.append(close[got])
        todo = [t for t in todo if t not in got]
        if not todo:
            break

    benchmark = tickers[-1]
    if benchmark in todo:
        raise DataError(f"no data for benchmark {benchmark}")
    if len(todo) > MAX_MISSING_SHARE * len(tickers):
        raise DataError(f"too many tickers failed to download: {todo}")
    if todo:
        print(f"warning: skipping tickers with no data: {todo}", file=sys.stderr)

    close = pd.concat(frames, axis=1).sort_index()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close = drop_unfinished_day(close, pd.Timestamp.now(tz="America/New_York"))
    # drop rows where the benchmark has no price (partial / holiday rows)
    return close[close[benchmark].notna()]
