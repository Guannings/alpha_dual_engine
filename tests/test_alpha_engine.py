"""Regression tests for the Alpha Dual Engine.

Fast, hermetic (no network): market data is synthesized so these run in CI
and against future library versions (the weekly latest-deps job exists to
catch the next pandas-3.0-style break early).
"""
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import alpha_engine as ae

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_FILES = ["alpha_engine.py", "rl_regime_agent.py", "rl_weight_agent.py"]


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


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------

def _mc_returns():
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(0.0005, 0.01, size=(600, 3)), columns=list("ABC"))


@pytest.mark.parametrize("n_sims", [1_000, 20_000])
def test_monte_carlo_shapes(n_sims):
    """display_paths must cap at min(10000, n_sims) — n_sims below 10k used
    to raise a broadcast ValueError."""
    mc = ae.MonteCarloSimulator(n_simulations=n_sims, projection_years=2)
    stats = mc.run(_mc_returns(), np.array([0.4, 0.3, 0.3]), list("ABC"), 100_000.0)
    assert mc.display_paths.shape == (mc.n_days + 1, min(10_000, n_sims))
    assert mc.ending_values.shape == (n_sims,)
    for key in ("mean_ending", "mean_cagr", "ci_lower", "ci_upper", "prob_loss"):
        assert np.isfinite(stats[key])
    assert stats["ci_lower"] < stats["ci_upper"]


def test_monte_carlo_paths_figure_caps_display():
    mc = ae.MonteCarloSimulator(n_simulations=1_000, projection_years=1)
    mc.run(_mc_returns(), np.array([0.4, 0.3, 0.3]), list("ABC"), 100_000.0)
    fig = mc.get_paths_figure(n_display=50_000)  # asks for more than stored
    assert fig is not None


def test_monte_carlo_bootstrap():
    rng = np.random.default_rng(1)
    equity = pd.Series(100_000 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, 800))))
    mc = ae.MonteCarloSimulator(n_simulations=2_000, projection_years=1)
    stats = mc.run_bootstrap(equity, float(equity.iloc[-1]))
    assert mc.ending_values.shape == (2_000,)
    assert np.isfinite(stats["mean_cagr"])


# ---------------------------------------------------------------------------
# Library-compat regressions
# ---------------------------------------------------------------------------

def test_no_positional_nan_to_num():
    """np.nan_to_num(x, 0) passes 0 as `copy`, which crashes on the read-only
    arrays pandas 3.0 returns. Keyword form only."""
    pattern = re.compile(r"nan_to_num\([^,)]+,\s*0\s*\)")
    for fname in SOURCE_FILES:
        with open(os.path.join(REPO, fname)) as f:
            assert not pattern.search(f.read()), f"positional nan_to_num misuse in {fname}"


def test_nan_to_num_on_readonly_array():
    """The exact failure mode from the first cloud deploy."""
    a = np.array([1.0, np.nan, 2.0])
    a.setflags(write=False)
    out = np.nan_to_num(a, nan=0.0)
    assert out[1] == 0.0


# ---------------------------------------------------------------------------
# Platform / demo-mode plumbing
# ---------------------------------------------------------------------------

def test_mlx_probe_is_consistent():
    assert isinstance(ae.RL_BACKEND_AVAILABLE, bool)
    if ae.RL_BACKEND_AVAILABLE:
        import mlx.core  # noqa: F401 — probe said yes, import must work
    else:
        assert ae.RL_BACKEND_ERROR


def test_demo_mode_constants_react_to_environment():
    assert ae.MC_SIM_MAX == (100_000 if ae.IS_HOSTED_DEMO else 1_000_000)
    code = ("import alpha_engine as ae; "
            "assert ae.IS_HOSTED_DEMO and ae.MC_SIM_DEFAULT == 50_000")
    env = dict(os.environ, HOSTNAME="streamlit")
    result = subprocess.run([sys.executable, "-c", code], env=env, cwd=REPO,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-500:]


def test_config_defaults():
    cfg = ae.StrategyConfig()
    assert 0 < cfg.ml_threshold < 1
    assert cfg.min_growth_anchor <= cfg.aggressive_ceiling
    assert cfg.rebalance_period > 0


# ---------------------------------------------------------------------------
# Full pipeline on synthetic data (the dependency-drift canary)
# ---------------------------------------------------------------------------

def test_full_pipeline_synthetic(synthetic_dm, aligned):
    (prices, returns, features, vix, sma_200, above_sma, raw_mom, rel_strength,
     vols, info_ratio, mom_score, golden_cross, log_ret_30d, rsi_14) = aligned

    assert len(prices) > 1500 and not features.empty

    config = ae.StrategyConfig()
    classifier = ae.AdaptiveRegimeClassifier(config)
    ml_probs = classifier.walk_forward_train(features, returns["SPY"])
    assert ml_probs.notna().sum() > 200

    categories = synthetic_dm.get_asset_categories()
    optimizer = ae.AlphaDominatorOptimizer(synthetic_dm.all_tickers, categories, config)
    engine = ae.BacktestEngine(config)
    results = engine.run(prices, returns, features, ml_probs, sma_200, above_sma,
                         raw_mom, rel_strength, vols, info_ratio, mom_score,
                         golden_cross, log_ret_30d, rsi_14, classifier, optimizer)
    metrics = engine.calculate_metrics(results)

    assert results["Portfolio"].iloc[-1] > 0
    assert np.isfinite(metrics["portfolio"]["sharpe"])
    assert -1 <= metrics["portfolio"]["max_drawdown"] <= 0
    weights = engine.final_weights
    assert weights is not None and abs(weights.sum() - 1.0) < 0.05


# ---------------------------------------------------------------------------
# Backtest correctness: calendar, timing, causality
# ---------------------------------------------------------------------------

def _build_dm(prices: pd.DataFrame, vix: pd.Series):
    """A DataManager around caller-supplied prices (same steps as the fixture)."""
    dm = ae.DataManager(start_date=str(prices.index[0].date()), config=ae.StrategyConfig())
    dm.prices = prices
    dm.returns = prices.pct_change().dropna()
    dm.vix = vix
    dm._calculate_indicators()
    dm.engineer_features()
    return dm


def _run_pipeline(dm, config=None, optimizer=None):
    """Classifier + optimizer + backtest, exactly as the app chains them."""
    config = config or ae.StrategyConfig()
    aligned = dm.get_aligned_data()
    (prices, returns, features, vix, sma_200, above_sma, raw_mom, rel_strength,
     vols, info_ratio, mom_score, golden_cross, log_ret_30d, rsi_14) = aligned
    classifier = ae.AdaptiveRegimeClassifier(config)
    ml_probs = classifier.walk_forward_train(features, returns["SPY"])
    if optimizer is None:
        optimizer = ae.AlphaDominatorOptimizer(dm.all_tickers, dm.get_asset_categories(), config)
    engine = ae.BacktestEngine(config)
    results = engine.run(prices, returns, features, ml_probs, sma_200, above_sma,
                         raw_mom, rel_strength, vols, info_ratio, mom_score,
                         golden_cross, log_ret_30d, rsi_14, classifier, optimizer)
    return aligned, ml_probs, engine, results


@pytest.fixture(scope="module")
def pipeline(synthetic_dm):
    return _run_pipeline(synthetic_dm)


def _calendar_frame():
    """Raw download shape: crypto closes every calendar day, ETFs on weekdays only."""
    days = pd.date_range("2021-01-01", "2021-12-31", freq="D")
    weekdays = days[days.dayofweek < 5]
    rng = np.random.default_rng(3)
    crypto = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.03, len(days)))), index=days)
    spy = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(weekdays)))), index=weekdays)
    return days, weekdays, crypto, spy


def test_trading_calendar_keeps_only_benchmark_days():
    days, weekdays, crypto, spy = _calendar_frame()
    raw = pd.DataFrame({"BTC-USD": crypto, "SPY": spy})  # SPY is NaN at weekends
    out = ae.DataManager._to_trading_calendar(raw, "SPY")

    assert out.index.equals(weekdays)
    assert not out.isna().any().any()
    # The weekend move is not lost: it sits in Monday's close-to-close return.
    monday = weekdays[weekdays.dayofweek == 0][1]
    friday = weekdays[weekdays.get_loc(monday) - 1]
    assert out["BTC-USD"].pct_change().loc[monday] == pytest.approx(
        crypto.loc[monday] / crypto.loc[friday] - 1)


def test_load_data_puts_every_asset_on_one_calendar(monkeypatch):
    """Windows and sqrt(252) assume trading days; with crypto in the download
    the raw index is calendar days (365 rows a year)."""
    days, weekdays, crypto, spy = _calendar_frame()
    dm = ae.DataManager(start_date="2021-01-01", end_date="2021-12-31", config=ae.StrategyConfig())
    rng = np.random.default_rng(5)
    close = {}
    for t in dm.all_tickers + [dm.BENCHMARK_TICKER, dm.VIX_TICKER]:
        if t in dm.CRYPTO:
            close[t] = crypto * rng.uniform(0.5, 2.0)
        else:
            close[t] = (spy * rng.uniform(0.5, 2.0)).reindex(days)
    raw = pd.concat({"Close": pd.DataFrame(close)}, axis=1)
    monkeypatch.setattr(ae.yf, "download", lambda *a, **k: raw.copy())

    dm.load_data(max_retries=1)

    assert dm.prices.index.equals(weekdays)
    assert len(dm.prices) < 270  # one year of trading days, not 365 rows


def test_load_data_rejects_a_ticker_that_came_back_empty(monkeypatch):
    days, weekdays, crypto, spy = _calendar_frame()
    dm = ae.DataManager(start_date="2021-01-01", end_date="2021-12-31", config=ae.StrategyConfig())
    close = {t: (crypto if t in dm.CRYPTO else spy.reindex(days))
             for t in dm.all_tickers + [dm.BENCHMARK_TICKER, dm.VIX_TICKER]}
    close["TAN"] = pd.Series(np.nan, index=days)  # what a failed download looks like
    raw = pd.concat({"Close": pd.DataFrame(close)}, axis=1)
    monkeypatch.setattr(ae.yf, "download", lambda *a, **k: raw.copy())
    monkeypatch.setattr(ae.time, "sleep", lambda s: None)

    with pytest.raises(RuntimeError):
        dm.load_data(max_retries=1)


def test_returns_are_earned_on_the_previous_close_holdings(synthetic_dm, pipeline):
    """No same-day look-ahead: day t's P&L comes from the weights held at the
    close of t-1, and a trade made at the close of t costs money at t and
    first earns on t+1."""
    aligned, _, engine, results = pipeline
    returns = aligned[1]
    assets = synthetic_dm.all_tickers
    holdings = np.array(engine.holdings_history)
    value = results["Portfolio"].to_numpy()
    cost_on = dict(zip([w["date"] for w in engine.weights_history], engine.transaction_costs))

    assert len(holdings) == len(results)
    assert len(cost_on) >= 3  # the run really did rebalance
    for k in range(1, len(results)):
        date = results.index[k]
        r = np.nan_to_num(returns.loc[date, assets].to_numpy(dtype=float), nan=0.0)
        expected = value[k - 1] * (1 + holdings[k - 1] @ r) - cost_on.get(date, 0.0)
        assert value[k] == pytest.approx(expected, rel=1e-9), f"accounting breaks on {date.date()}"

    # Day one: nothing is held yet, so the only change is the first trade's cost.
    first = results.index[0]
    assert value[0] == pytest.approx(engine.initial_capital - cost_on[first])
    assert results["Benchmark"].iloc[0] == pytest.approx(engine.initial_capital)


def test_holdings_drift_between_rebalances(synthetic_dm, pipeline):
    aligned, _, engine, results = pipeline
    holdings = np.array(engine.holdings_history)
    np.testing.assert_allclose(holdings.sum(axis=1), 1.0, atol=1e-9)
    trade_days = {w["date"] for w in engine.weights_history}
    quiet = [k for k in range(1, len(results)) if results.index[k] not in trade_days]
    moved = np.abs(holdings[quiet] - holdings[[k - 1 for k in quiet]]).sum(axis=1)
    assert (moved > 0).mean() > 0.99  # weights are not silently reset to target every day
    assert abs(engine.final_weights.sum() - 1.0) < 1e-9
    assert abs(engine.final_holdings.sum() - 1.0) < 1e-9


def test_past_results_do_not_depend_on_future_prices(synthetic_dm, pipeline):
    """Rewrite every price after a rebalance date; nothing on or before that
    date may change — probabilities, equity curve, regimes or holdings."""
    _, probs_a, engine_a, res_a = pipeline
    rebalance_dates = [w["date"] for w in engine_a.weights_history]
    cut = rebalance_dates[len(rebalance_dates) // 2]

    rng = np.random.default_rng(11)
    prices_b, vix_b = synthetic_dm.prices.copy(), synthetic_dm.vix.copy()
    after = prices_b.index > cut
    shocks = rng.normal(0.0, 0.03, size=(int(after.sum()), prices_b.shape[1]))
    prices_b.loc[after] = prices_b.loc[cut].to_numpy() * np.exp(np.cumsum(shocks, axis=0))
    vix_b.loc[after] = 18 + 8 * np.abs(rng.standard_normal(int(after.sum())))
    _, probs_b, engine_b, res_b = _run_pipeline(_build_dm(prices_b, vix_b))

    n = int((res_a.index <= cut).sum())
    assert n > 60 and len(res_a) - n > 60  # a real "before" and a real "after"
    pd.testing.assert_series_equal(probs_a.loc[:cut], probs_b.loc[:cut])
    pd.testing.assert_frame_equal(res_a.iloc[:n], res_b.iloc[:n])
    np.testing.assert_allclose(np.array(engine_a.holdings_history)[:n],
                               np.array(engine_b.holdings_history)[:n])
    # ...and the future really was different, so the check above is not vacuous.
    assert not np.allclose(res_a["Portfolio"].iloc[n:].to_numpy(),
                           res_b["Portfolio"].iloc[n:].to_numpy())


def test_walk_forward_training_is_purged(aligned):
    """Labels look 21 days ahead, so the last 21 training days before a test
    window are built from test-window returns and must not be trained on."""
    (_, returns, features, *_rest) = aligned
    clf_a = ae.AdaptiveRegimeClassifier(ae.StrategyConfig())
    probs_a = clf_a.walk_forward_train(features, returns["SPY"])

    assert len(clf_a.window_dates) >= 3  # need a later window that DOES see the change
    window_start = clf_a.window_dates[1]
    cut = features.index[features.index.get_loc(window_start) + 3]
    crashed = returns["SPY"].copy()
    crashed.loc[crashed.index > cut] = -0.01  # every later day falls: later labels flip to "down"
    clf_b = ae.AdaptiveRegimeClassifier(ae.StrategyConfig())
    probs_b = clf_b.walk_forward_train(features, crashed)

    pd.testing.assert_series_equal(probs_a.loc[:cut], probs_b.loc[:cut])
    assert not probs_a.equals(probs_b)  # later windows do see the change


def test_classifier_scores_are_measured_not_hard_coded(aligned):
    (_, returns, features, *_rest) = aligned
    clf = ae.AdaptiveRegimeClassifier(ae.StrategyConfig())
    clf.walk_forward_train(features, returns["SPY"])
    assert len(clf.train_scores) == len(clf.test_scores) > 0
    assert all(0.0 <= s <= 1.0 for s in clf.train_scores)
    assert len({round(s, 6) for s in clf.train_scores}) > 1  # used to be 0.65 for every window


class _FixedWeightOptimizer:
    """Always proposes equal weights, so after the first trade every proposed
    rebalance is tiny and the turnover gate turns it down."""

    def __init__(self, assets):
        self.assets = list(assets)
        self.n_assets = len(self.assets)

    def optimize(self, *args, **kwargs):
        return np.full(self.n_assets, 1.0 / self.n_assets), True, "fixed", {"effective_n": self.n_assets}


def test_turned_down_rebalances_do_not_delete_days(synthetic_dm):
    """The turnover gate used to `continue`, dropping the whole day (its
    return and its date) from the portfolio and the benchmark."""
    config = ae.StrategyConfig(min_rebalance_threshold=0.5, lazy_drift_threshold=0.0)
    aligned, ml_probs, engine, results = _run_pipeline(
        synthetic_dm, config, optimizer=_FixedWeightOptimizer(synthetic_dm.all_tickers))
    prices = aligned[0]

    assert len(engine.transaction_costs) < 10          # the gate really was turning trades down
    position = prices.index.get_indexer(results.index)
    assert (np.diff(position) == 1).all()              # every trading day is on the curve
    assert results.index[-1] == prices.index[-1]
    valid = ml_probs.dropna().index.intersection(prices.index)
    assert len(results) == len(valid) - 252            # nothing dropped after the lookback


def test_metrics_annualise_from_dates_not_row_counts():
    """A curve growing 10% a year must report 10% whatever the calendar. On a
    365-rows-a-year index, dividing the row count by 252 reported about 6.8%."""
    days = pd.date_range("2020-01-01", "2023-12-31", freq="D")
    curve = 100_000 * (1.10 ** (1 / 365.25)) ** np.arange(len(days))
    results = pd.DataFrame({"Portfolio": curve, "Benchmark": curve}, index=days)

    metrics = ae.BacktestEngine._period_metrics(results, 0.0)
    assert metrics["portfolio"]["cagr"] == pytest.approx(0.10, abs=1e-3)
    years, per_year = ae.BacktestEngine._annualisation(days)
    assert years == pytest.approx(4.0, abs=0.01)
    assert per_year == pytest.approx(365.25, abs=0.5)

    business = pd.bdate_range("2020-01-01", "2023-12-31")
    assert ae.BacktestEngine._annualisation(business)[1] == pytest.approx(261, abs=1.5)


# ---------------------------------------------------------------------------
# Artifact round-trip
# ---------------------------------------------------------------------------

def test_classifier_artifact_roundtrip(tmp_path, synthetic_dm, aligned, monkeypatch):
    (_, returns, features, *_rest) = aligned
    config = ae.StrategyConfig()
    classifier = ae.AdaptiveRegimeClassifier(config)
    ml_probs = classifier.walk_forward_train(features, returns["SPY"])

    monkeypatch.setattr(ae, "ARTIFACT_PATH", str(tmp_path / "clf.joblib"))
    ae.save_classifier_artifact(classifier, ml_probs)

    loaded = ae._load_classifier_artifact(features)
    assert loaded is not None
    clf2, probs2 = loaded
    pd.testing.assert_series_equal(
        probs2.dropna(), ml_probs.reindex(features.index).ffill().dropna())

    # Schema drift must force a retrain, not a wrong-shape crash
    renamed = features.rename(columns={features.columns[0]: "different"})
    assert ae._load_classifier_artifact(renamed) is None


def test_artifact_from_an_older_training_procedure_is_rejected(tmp_path, aligned, monkeypatch):
    """Probabilities saved before the calendar/purge fixes must never be
    reused silently — a fresh artifact without the current schema is refused."""
    (_, _returns, features, *_rest) = aligned
    path = tmp_path / "old.joblib"
    monkeypatch.setattr(ae, "ARTIFACT_PATH", str(path))
    classifier = ae.AdaptiveRegimeClassifier(ae.StrategyConfig())
    classifier.feature_names = features.columns.tolist()
    ae.joblib.dump({"generated": pd.Timestamp.utcnow().isoformat(), "classifier": classifier,
                    "ml_probs": pd.Series(0.6, index=features.index)}, path)

    assert ae._load_classifier_artifact(features) is None
