"""Per-day cross-sectional signals. Every signal uses only prices up to `date`."""
import numpy as np
import pandas as pd

SIGNALS = ["trend", "momentum", "reversal", "rel_strength", "low_vol", "drawdown", "rsi"]
MIN_HISTORY = 253


def _rsi(p: pd.Series, n: int = 14) -> float:
    d = p.diff().iloc[-(n * 5):]
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean().iloc[-1]
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean().iloc[-1]
    if dn == 0:
        return 100.0
    return 100 - 100 / (1 + up / dn)


def _rank_scale(s: pd.Series) -> pd.Series:
    n = len(s)
    if n == 1:
        return pd.Series(0.0, index=s.index)
    r = s.rank(method="average")
    return (r - 1) / (n - 1) * 2 - 1


def compute_signals(prices: pd.DataFrame, date, benchmark: str) -> pd.DataFrame:
    hist = prices.loc[:date]
    bench = hist[benchmark].dropna()
    bench_ret_126 = bench.iloc[-1] / bench.iloc[-127] - 1 if len(bench) > 126 else np.nan
    rows = {}
    for t in hist.columns:
        if t == benchmark:
            continue
        col = hist[t]
        if pd.isna(col.iloc[-1]):
            continue
        p = col.dropna()
        if len(p) < MIN_HISTORY:
            continue
        last = p.iloc[-1]
        r = lambda n: last / p.iloc[-(n + 1)] - 1  # noqa: E731
        daily = np.log(p).diff().iloc[-63:]
        vol = float(daily.std() * np.sqrt(252))
        rows[t] = {
            "trend": (last / p.iloc[-50:].mean() - 1) + (last / p.iloc[-200:].mean() - 1),
            "momentum": (r(63) + r(126) + r(252)) / 3,
            "reversal": -r(21),
            "rel_strength": r(126) - bench_ret_126,
            "low_vol": -vol,
            "drawdown": last / p.iloc[-252:].max() - 1,
            "rsi": 50 - _rsi(p),
            "vol_63": vol,
        }
    raw = pd.DataFrame.from_dict(rows, orient="index")
    if raw.empty:
        return pd.DataFrame(columns=SIGNALS + ["vol_63"])
    raw = raw.replace([np.inf, -np.inf], np.nan).dropna()
    out = raw[SIGNALS].apply(_rank_scale)
    out["vol_63"] = raw["vol_63"]
    return out.sort_index()
