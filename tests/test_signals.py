import numpy as np

from advisor.signals import SIGNALS, compute_signals


def test_signals_in_range(prices):
    out = compute_signals(prices, prices.index[400], "SPY")
    assert "SPY" not in out.index
    assert len(out) == 6
    vals = out[SIGNALS].to_numpy()
    assert np.isfinite(vals).all()
    assert vals.min() >= -1 and vals.max() <= 1
    assert (out[SIGNALS].min() == -1).all() and (out[SIGNALS].max() == 1).all()
    assert "vol_63" in out.columns


def test_signals_no_lookahead(prices):
    d = prices.index[400]
    a = compute_signals(prices, d, "SPY")
    altered = prices.copy()
    altered.iloc[401:] *= 3.0
    b = compute_signals(altered, d, "SPY")
    assert a.equals(b)


def test_signals_skip_short_history(prices):
    p = prices.copy()
    p.iloc[:300, p.columns.get_loc("AAA")] = np.nan  # only 100 valid days at index 399
    out = compute_signals(p, p.index[399], "SPY")
    assert "AAA" not in out.index
    assert np.isfinite(out[SIGNALS].to_numpy()).all()


def test_signals_ticker_missing_today(prices):
    p = prices.copy()
    d = p.index[400]
    p.loc[d, "BBB"] = np.nan
    out = compute_signals(p, d, "SPY")
    assert "BBB" not in out.index
