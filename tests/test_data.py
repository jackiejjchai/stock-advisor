import numpy as np
import pandas as pd
import pytest

from advisor.data import DataError, fetch_prices


def _frame(tickers, missing=()):
    idx = pd.bdate_range("2024-01-01", periods=5)
    data = {t: (np.full(5, np.nan) if t in missing else np.arange(1.0, 6.0)) for t in tickers}
    return pd.concat({"Close": pd.DataFrame(data, index=idx)}, axis=1)


def test_retries_failed_tickers():
    calls = []

    def fake(tickers, **kw):
        calls.append(list(tickers))
        return _frame(tickers, missing={"AAPL"} if len(calls) == 1 else set())

    out = fetch_prices(["AAPL", "MSFT", "SPY"], 1, download=fake)
    assert out["AAPL"].notna().all()
    assert calls[1] == ["AAPL"]


def test_too_many_missing_raises():
    fake = lambda tickers, **kw: _frame(tickers, missing={"A", "B"})  # noqa: E731
    with pytest.raises(DataError):
        fetch_prices(["A", "B", "C", "SPY"], 1, download=fake)


def test_one_permanent_failure_is_tolerated():
    fake = lambda tickers, **kw: _frame(tickers, missing={"A"})  # noqa: E731
    tickers = [f"T{i}" for i in range(9)] + ["A", "SPY"]
    out = fetch_prices(tickers, 1, download=fake)
    assert "A" not in out.columns and "T0" in out.columns
