"""The RL training environments must follow the same timing as the backtest:
weights chosen at a day's close first earn the next day's return."""
import json
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mlx.core")

import alpha_engine as ae  # noqa: E402
import rl_regime_agent as rlr  # noqa: E402
import rl_weight_agent as rlw  # noqa: E402

NAMES = ("prices", "returns", "features", "vix", "sma_200", "above_sma", "raw_momentum",
         "relative_strength", "asset_volatilities", "information_ratio", "momentum_score",
         "golden_cross", "log_returns_30d", "rsi_14")


def _kwargs(synthetic_dm, aligned, returns=None):
    kw = dict(zip(NAMES, aligned))
    kw.pop("vix")
    if returns is not None:
        kw["returns"] = returns
    config = ae.StrategyConfig()
    kw["optimizer"] = ae.AlphaDominatorOptimizer(
        synthetic_dm.all_tickers, synthetic_dm.get_asset_categories(), config)
    kw["config"] = config
    kw["ml_probs"] = pd.Series(0.5, index=kw["features"].index)
    return kw


def _first_step_value(env_cls, kw, action, **env_kwargs):
    env = env_cls(**kw, **env_kwargs)
    env.reset()
    decision_day = env.valid_dates[env.rebalance_indices[0]]
    env.step(action)
    return env._portfolio_value, decision_day, env


@pytest.mark.parametrize("env_cls, action", [
    (rlw.WeightBacktestEnv, np.full(12, 1 / 12, dtype=np.float32)),
    (rlr.RegimeBacktestEnv, 0),
])
def test_env_earns_from_the_day_after_the_decision(synthetic_dm, aligned, env_cls, action):
    kw = _kwargs(synthetic_dm, aligned)
    base, day0, env = _first_step_value(env_cls, kw, action)
    dates = kw["returns"].index
    next_day = dates[dates.get_loc(day0) + 1]

    # A different return ON the decision day must not change the outcome: the
    # weights were chosen from that day's close, so they cannot have earned it.
    bumped = kw["returns"].copy()
    bumped.loc[day0] += 0.05
    same_day, _, _ = _first_step_value(env_cls, _kwargs(synthetic_dm, aligned, bumped), action)
    assert same_day == pytest.approx(base, rel=1e-12)

    # A different return the day AFTER must change it (so the check is not vacuous).
    bumped = kw["returns"].copy()
    bumped.loc[next_day] += 0.05
    after, _, _ = _first_step_value(env_cls, _kwargs(synthetic_dm, aligned, bumped), action)
    assert after > base * 1.01


@pytest.mark.parametrize("env_cls", [rlw.WeightBacktestEnv, rlr.RegimeBacktestEnv])
def test_env_rebalance_phase_and_start_date(synthetic_dm, aligned, env_cls):
    kw = _kwargs(synthetic_dm, aligned)
    env = env_cls(**kw)
    base = list(env.rebalance_indices)
    env.set_phase(5)
    assert env.rebalance_indices[0] == base[0] + 5
    assert np.all(np.diff(env.rebalance_indices) == env.rebalance_period)

    start = "2019-01-01"
    late = env_cls(**kw, start_date=start)
    assert late.valid_dates[late.rebalance_indices[0]] >= pd.Timestamp(start)
    assert late.valid_dates[late.rebalance_indices[0] - 1] < pd.Timestamp(start)

    rnd = env_cls(**kw, randomize_phase=True, seed=1)
    seen = set()
    for _ in range(12):
        rnd.reset()
        seen.add(rnd.phase)
    assert len(seen) > 3 and all(0 <= p < rnd.rebalance_period for p in seen)


def test_weight_env_uses_the_served_regime_rule(synthetic_dm, aligned):
    """Above the SMA -> RISK_ON; below it the classifier probability decides.
    (Training used to take the regime from a separate PPO model.)"""
    kw = _kwargs(synthetic_dm, aligned)
    env = rlw.WeightBacktestEnv(**kw)
    spy = ae.DataManager.BENCHMARK_TICKER
    above = env.above_sma[spy]
    up_day = above[above].index[-1]
    down_day = above[~above].index[-1]
    assert env._get_regime_action(up_day) == rlw.REGIME_TO_ACTION["RISK_ON"]
    assert env._get_regime_action(down_day) == rlw.REGIME_TO_ACTION["DEFENSIVE"]  # prob 0.5
    env.ml_probs = pd.Series(0.9, index=env.ml_probs.index)
    assert env._get_regime_action(down_day) == rlw.REGIME_TO_ACTION["RISK_REDUCED"]


def test_exploration_scale_is_a_trainable_saved_parameter():
    import mlx.utils as mlx_utils
    model = rlw.ContinuousActorCritic(obs_dim=103, n_assets=12, hidden=16)
    assert "log_std" in dict(mlx_utils.tree_flatten(model.trainable_parameters()))


def test_models_from_the_old_environment_are_refused(tmp_path):
    import mlx.core as mx
    import mlx.utils as mlx_utils
    for module, model, loader, cfg in (
        (rlw, rlw.ContinuousActorCritic(obs_dim=103, n_assets=12, hidden=128), rlw._load_weight_model,
         {"obs_dim": 103, "n_assets": 12, "hidden": 128}),
        (rlr, rlr.ActorCritic(obs_dim=25, n_actions=3, hidden=64), rlr._load_mlx_model,
         {"obs_dim": 25, "n_actions": 3, "hidden": 64}),
    ):
        path = str(tmp_path / module.__name__)
        mx.eval(model.parameters())
        mx.save_safetensors(path + ".safetensors", dict(mlx_utils.tree_flatten(model.parameters())))
        with open(path + ".json", "w") as f:
            json.dump(cfg, f)                      # no env_version: an old-style file
        with pytest.raises(FileNotFoundError):
            loader(path)
        with open(path + ".json", "w") as f:
            json.dump({**cfg, "env_version": module.ENV_VERSION}, f)
        assert loader(path) is not None


def test_trainer_periods_do_not_overlap(synthetic_dm, aligned):
    kw = _kwargs(synthetic_dm, aligned)
    for trainer_cls in (rlw.WeightRLTrainer, rlr.RLTrainer):
        trainer = trainer_cls(**kw, train_end_date="2019-12-31", fit_end_date="2017-12-31",
                              val_start_date="2018-01-01", total_timesteps=10)
        fit_env, val_env = trainer._make_env(train=True), trainer._make_env(train=False)
        assert fit_env.valid_dates[-1] <= pd.Timestamp("2017-12-31")
        assert val_env.valid_dates[val_env.rebalance_indices[0]] >= pd.Timestamp("2018-01-01")
        assert fit_env.randomize_phase and not val_env.randomize_phase


def _run_backtest(kw, classifier):
    classifier.set_backtest_context(
        above_sma=kw["above_sma"], raw_momentum=kw["raw_momentum"],
        asset_volatilities=kw["asset_volatilities"], information_ratio=kw["information_ratio"],
        golden_cross=kw["golden_cross"], features=kw["features"], optimizer=kw["optimizer"])
    engine = ae.BacktestEngine(kw["config"])
    results = engine.run(
        kw["prices"], kw["returns"], kw["features"], kw["ml_probs"], kw["sma_200"], kw["above_sma"],
        kw["raw_momentum"], kw["relative_strength"], kw["asset_volatilities"], kw["information_ratio"],
        kw["momentum_score"], kw["golden_cross"], kw["log_returns_30d"], kw["rsi_14"],
        classifier, kw["optimizer"])
    return engine, results


def test_shipped_models_are_current_and_drive_a_backtest(synthetic_dm, aligned):
    """The files in models/ must load under the current environment version
    (an outdated file is refused and the app silently falls back to the rules)
    and must run both RL modes of the app end to end."""
    for module, directory in ((rlw, rlw.WEIGHT_MODEL_DIR), (rlr, rlr.MODEL_DIR)):
        with open(os.path.join(directory, "best_model.json")) as f:
            meta = json.load(f)
        assert meta["env_version"] == module.ENV_VERSION
        # fitted on one period, checkpoint chosen on a later one
        assert meta["fit_end_date"] < meta["validation_end_date"]

    kw = _kwargs(synthetic_dm, aligned)
    hier = rlw.HierarchicalRLController(config=kw["config"])
    assert hier.weight_agent.model is not None and hier.regime_agent.model is not None
    engine, results = _run_backtest(kw, hier)
    assert len(results) > 250 and np.isfinite(results["Portfolio"]).all()
    assert len(engine.weights_history) >= 3
    for entry in engine.weights_history:
        w = np.array(list(entry["weights"].values()))
        assert entry["method"] == "hierarchical_rl"
        assert w.min() >= -1e-9 and w.sum() == pytest.approx(1.0, abs=1e-6)

    kw = _kwargs(synthetic_dm, aligned)
    regime_agent = rlr.RLRegimeClassifier(config=kw["config"])
    assert regime_agent.model is not None
    engine, results = _run_backtest(kw, regime_agent)
    assert len(results) > 250 and np.isfinite(results["Portfolio"]).all()
    assert set(results["Regime"]) <= {"RISK_ON", "RISK_REDUCED", "DEFENSIVE"}
