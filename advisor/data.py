"""Download daily adjusted close prices."""
import pandas as pd


class DataError(RuntimeError):
    pass


def fetch_prices(tickers: list[str], years: float) -> pd.DataFrame:
    import yfinance as yf

    period_days = int(years * 365.25)
    end = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=period_days)
    try:
        raw = yf.download(tickers, start=start.date().isoformat(), end=end.date().isoformat(),
                          auto_adjust=True, progress=False, threads=True)
    except Exception as e:  # network / API failure
        raise DataError(f"price download failed: {e}") from e
    if raw is None or raw.empty:
        raise DataError("price download returned no data")
    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    close = close.sort_index()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    benchmark = tickers[-1]
    if benchmark not in close.columns or close[benchmark].dropna().empty:
        raise DataError(f"no data for benchmark {benchmark}")
    # drop rows where the benchmark has no price (partial/holiday rows)
    close = close[close[benchmark].notna()]
    return close
