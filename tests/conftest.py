import numpy as np
import pandas as pd
import pytest


def make_prices(n_days=600, tickers=("AAA", "BBB", "CCC", "DDD", "EEE", "FFF"), seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n_days)
    cols = list(tickers) + ["SPY"]
    drift = rng.normal(0.0003, 0.0002, len(cols))
    vol = rng.uniform(0.008, 0.03, len(cols))
    rets = rng.normal(drift, vol, (n_days, len(cols)))
    return pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=idx, columns=cols)


@pytest.fixture
def prices():
    return make_prices()


@pytest.fixture
def cfg():
    from advisor.config import resolve_risk
    return {"universe": ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"], "benchmark": "SPY",
            "capital": 1000.0, "risk": resolve_risk("low")}
