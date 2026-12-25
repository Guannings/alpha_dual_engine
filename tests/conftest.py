"""Shared fixtures: a synthetic market, so every test runs offline."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import alpha_engine as ae


# ---------------------------------------------------------------------------
# Synthetic market data
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def synthetic_dm():
    """A DataManager filled with 8 years of synthetic GBM prices — the whole
    downstream pipeline (features, classifier, backtest) runs for real."""
    rng = np.random.default_rng(7)
    dm = ae.DataManager(start_date="2012-01-02", config=ae.StrategyConfig())
    idx = pd.bdate_range("2012-01-02", "2019-12-31")
    tickers = dm.all_tickers + [dm.BENCHMARK_TICKER]
    drift = rng.uniform(0.0001, 0.0006, len(tickers))
    vol = rng.uniform(0.008, 0.03, len(tickers))
    shocks = rng.standard_normal((len(idx), len(tickers)))
    log_paths = np.cumsum(drift + vol * shocks, axis=0)
    dm.prices = pd.DataFrame(100 * np.exp(log_paths), index=idx, columns=tickers)
    dm.returns = dm.prices.pct_change().dropna()
    dm.vix = pd.Series(18 + 8 * np.abs(rng.standard_normal(len(idx))), index=idx)
    dm._calculate_indicators()
    dm.engineer_features()
    return dm


@pytest.fixture(scope="module")
def aligned(synthetic_dm):
    return synthetic_dm.get_aligned_data()
