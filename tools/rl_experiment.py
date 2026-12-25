#!/usr/bin/env python3
"""Train and evaluate the RL agents as a repeatable experiment.

    python tools/rl_experiment.py snapshot --out runs/data.pkl
    python tools/rl_experiment.py train --agent weight --seed 0 --out runs/weight/seed_0 --snapshot runs/data.pkl
    python tools/rl_experiment.py evaluate --runs runs --snapshot runs/data.pkl --out runs/results.json

Protocol (the reason this file exists):
  * every seed trains on data up to --fit-end only;
  * the checkpoint kept as best_model is chosen on the validation window
    (--val-start .. --val-end), scored at several rebalance start days;
  * the test window (after --val-end) is touched once, by `evaluate`, through
    the same BacktestEngine the app uses — not through the training env;
  * results are reported for every seed and every rebalance start day, next
    to the rule-based strategy and to untrained (random) networks.

Decision rules, fixed before the first training run (commit history shows it):
  1. The model that ships is the seed with the highest VALIDATION Sharpe
     (mean over start days). The test window plays no part in choosing it.
  2. "The RL agent adds value" may be claimed only if, on the TEST window,
     the trained agents' mean Sharpe (over seeds and start days) is above both
     the rule-based strategy and the untrained networks, AND more than half of
     the seeds individually beat the rule-based strategy.
  3. Otherwise the result is reported as a null, with the numbers, and RL
     stays off by default.
"""
import argparse
import glob
import json
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('STREAMLIT_SERVER_HEADLESS', 'true')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FIT_END, VAL_START, VAL_END = '2021-12-31', '2022-01-01', '2023-12-31'
TICKERS = ['QQQ', 'IWM', 'SMH', 'XBI', 'TAN', 'IGV', 'TLT', 'IEF', 'SHY', 'GLD',
           'BTC-USD', 'ETH-USD', 'SPY', '^VIX']


def take_snapshot(args):
    """Save the raw download once, so every seed and the evaluation see identical data."""
    import tempfile
    import yfinance as yf
    yf.set_tz_cache_location(tempfile.mkdtemp(prefix="yf_tz_cache_"))
    for _ in range(4):
        data = yf.download(TICKERS, start='2010-01-01', end=args.end, auto_adjust=True,
                           progress=False, threads=False)
        if not [t for t in TICKERS if not data['Close'][t].notna().any()]:
            break
    else:
        raise SystemExit("could not download a complete snapshot")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    data.to_pickle(args.out)
    print(f"snapshot: {len(data)} rows, {data.index[0].date()} .. {data.index[-1].date()} -> {args.out}")


def load_market(snapshot, end):
    import alpha_engine as ae
    if snapshot:
        raw = pd.read_pickle(snapshot)
        ae.yf.download = lambda *a, **k: raw.copy()
        end = end or str((raw.index[-1] + pd.Timedelta(days=1)).date())
    cfg = ae.StrategyConfig()
    dm = ae.DataManager(start_date='2010-01-01', end_date=end, config=cfg)
    dm.load_data()
    dm.engineer_features()
    return ae, cfg, dm, dm.get_aligned_data(), dm.get_asset_categories()


def data_kwargs(aligned):
    (prices, returns, features, vix, sma_200, above_sma, raw_mom, rel_strength, vols,
     info_ratio, mom_score, golden_cross, log_ret_30d, rsi_14) = aligned
    return dict(prices=prices, returns=returns, features=features, sma_200=sma_200,
                above_sma=above_sma, raw_momentum=raw_mom, relative_strength=rel_strength,
                asset_volatilities=vols, information_ratio=info_ratio, momentum_score=mom_score,
                golden_cross=golden_cross, log_returns_30d=log_ret_30d, rsi_14=rsi_14)


def train(args):
    import mlx.core as mx
    if args.device == 'cpu':
        mx.set_default_device(mx.cpu)  # the networks are tiny; many seeds in parallel beat one on the GPU
    logging.basicConfig(level=logging.WARNING, stream=sys.stdout)
    ae, cfg, dm, aligned, categories = load_market(args.snapshot, args.end)
    kw = data_kwargs(aligned)
    features, returns = kw['features'], kw['returns']
    optimizer = ae.AlphaDominatorOptimizer(dm.all_tickers, categories, cfg)
    common = dict(optimizer=optimizer, config=cfg, train_end_date=args.val_end,
                  total_timesteps=args.timesteps, model_dir=args.out, seed=args.seed,
                  fit_end_date=args.fit_end, val_start_date=args.val_start)
    t0 = time.time()
    if args.agent == 'weight':
        from rl_weight_agent import WeightRLTrainer
        # The same walk-forward probabilities the app feeds this agent at inference.
        probs = ae.AdaptiveRegimeClassifier(cfg).walk_forward_train(features, returns['SPY'])
        trainer = WeightRLTrainer(**kw, ml_probs=probs, **common)
    else:
        from rl_regime_agent import RLTrainer
        # The regime agent is served with a constant 0.5 here, so it trains on one too.
        trainer = RLTrainer(**kw, ml_probs=pd.Series(0.5, index=features.index), **common)
    trainer.train()
    with open(os.path.join(args.out, 'train_info.json'), 'w') as f:
        json.dump({'agent': args.agent, 'seed': args.seed, 'timesteps': args.timesteps,
                   'seconds': round(time.time() - t0, 1), 'fit_end': args.fit_end,
                   'val_start': args.val_start, 'val_end': args.val_end,
                   'data_last_day': str(features.index[-1].date())}, f)
    print(f"done: {args.agent} seed {args.seed} in {time.time() - t0:.0f}s -> {args.out}", flush=True)


def _write_random_weight_model(path, seed, n_assets):
    """An untrained network, saved in the same format: the 'does training add anything' baseline."""
    import mlx.core as mx
    import mlx.utils as mlx_utils
    from rl_weight_agent import ContinuousActorCritic, ENV_VERSION
    mx.random.seed(10_000 + seed)
    model = ContinuousActorCritic(obs_dim=103, n_assets=n_assets, hidden=128)
    mx.eval(model.parameters())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mx.save_safetensors(path + '.safetensors', dict(mlx_utils.tree_flatten(model.parameters())))
    with open(path + '.json', 'w') as f:
        json.dump({'obs_dim': 103, 'n_assets': n_assets, 'hidden': 128, 'env_version': ENV_VERSION,
                   'seed': seed, 'untrained': True}, f)


def evaluate(args):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    logging.basicConfig(level=logging.ERROR, stream=sys.stdout)
    logging.getLogger().setLevel(logging.ERROR)
    ae, cfg, dm, aligned, categories = load_market(args.snapshot, args.end)
    kw = data_kwargs(aligned)
    features, returns = kw['features'], kw['returns']
    probs = ae.AdaptiveRegimeClassifier(cfg).walk_forward_train(features, returns['SPY'])
    half = pd.Series(0.5, index=features.index)
    rf = cfg.risk_free_rate
    # 'fit' and 'full' are descriptive only: they contain the years the agents
    # trained on. The decision rules above read 'validation' and 'test'.
    windows = {'fit': (features.index[0], pd.Timestamp(args.fit_end)),
               'validation': (pd.Timestamp(args.val_start), pd.Timestamp(args.val_end)),
               'test': (pd.Timestamp(args.val_end) + pd.Timedelta(days=1), features.index[-1]),
               'full': (features.index[0], features.index[-1])}
    offsets = list(range(0, cfg.rebalance_period, args.phase_step))
    # First day of the rule-based run at each start day. The regime agent runs
    # on a constant probability, so its backtest can start years earlier; every
    # policy is cut to the rule-based run's dates so windows cover the same days.
    first_day = {}

    def backtest(make_classifier, ml_probs, offset):
        optimizer = ae.AlphaDominatorOptimizer(dm.all_tickers, categories, cfg)
        classifier = make_classifier()
        if hasattr(classifier, 'set_backtest_context'):
            classifier.set_backtest_context(
                above_sma=kw['above_sma'], raw_momentum=kw['raw_momentum'],
                asset_volatilities=kw['asset_volatilities'], information_ratio=kw['information_ratio'],
                golden_cross=kw['golden_cross'], features=features, optimizer=optimizer)
        engine = ae.BacktestEngine(cfg)
        res = engine.run(kw['prices'], returns, features, ml_probs, kw['sma_200'], kw['above_sma'],
                         kw['raw_momentum'], kw['relative_strength'], kw['asset_volatilities'],
                         kw['information_ratio'], kw['momentum_score'], kw['golden_cross'],
                         kw['log_returns_30d'], kw['rsi_14'], classifier, optimizer,
                         start_offset=offset)
        res = res[res.index >= first_day.setdefault(offset, res.index[0])]
        out = {}
        for name, (lo, hi) in windows.items():
            part = res[(res.index >= lo) & (res.index <= hi)]
            if len(part) < 30:
                continue
            m = ae.BacktestEngine._period_metrics(part, rf)
            out[name] = {'sharpe': m['portfolio']['sharpe'], 'cagr': m['portfolio']['cagr'],
                         'max_dd': m['portfolio']['max_drawdown'],
                         'spy_sharpe': m['benchmark']['sharpe'], 'spy_cagr': m['benchmark']['cagr']}
        return out

    rows = []

    def run_policy(kind, name, make_classifier, ml_probs):
        for off in offsets:
            for window, m in backtest(make_classifier, ml_probs, off).items():
                rows.append({'kind': kind, 'name': name, 'offset': off, 'window': window, **m})
        print(f"  evaluated {kind}/{name}", flush=True)

    run_policy('rule', 'rule-based', lambda: ae.AdaptiveRegimeClassifier(cfg), probs)

    from rl_weight_agent import HierarchicalRLController
    from rl_regime_agent import RLRegimeClassifier
    for d in sorted(glob.glob(os.path.join(args.runs, 'weight', 'seed_*'))):
        best = os.path.join(d, args.checkpoint)
        if os.path.exists(best + '.safetensors'):
            run_policy('rl-weight', os.path.basename(d),
                       lambda best=best: HierarchicalRLController(config=cfg, weight_model_path=best), probs)
    for k in range(args.random_nets):
        best = os.path.join(args.runs, 'untrained', f'net_{k}', 'best_model')
        _write_random_weight_model(best, k, len(dm.all_tickers))
        run_policy('untrained-weight', f'net_{k}',
                   lambda best=best: HierarchicalRLController(config=cfg, weight_model_path=best), probs)
    for d in sorted(glob.glob(os.path.join(args.runs, 'regime', 'seed_*'))):
        best = os.path.join(d, args.checkpoint)
        if os.path.exists(best + '.safetensors'):
            run_policy('rl-regime', os.path.basename(d),
                       lambda best=best: RLRegimeClassifier(model_path=best, config=cfg), half)

    df = pd.DataFrame(rows)
    with open(args.out, 'w') as f:
        json.dump({'offsets': offsets, 'windows': {k: [str(a.date()), str(b.date())] for k, (a, b) in windows.items()},
                   'first_day': {str(k): str(v.date()) for k, v in first_day.items()},
                   'rows': rows}, f)
    # one number per policy and window: the mean over rebalance start days
    per = df.groupby(['kind', 'name', 'window'])[['sharpe', 'cagr', 'max_dd', 'spy_sharpe', 'spy_cagr']].mean().reset_index()
    print(f"\nrebalance start days averaged over: {offsets}")
    for window in ('fit', 'validation', 'test', 'full'):
        w = per[per.window == window]
        if w.empty:
            continue
        lo, hi = windows[window]
        lo = max(lo, first_day[offsets[0]])
        rule = w[w.kind == 'rule'].iloc[0]
        print(f"\n=== {window}: {lo.date()} .. {hi.date()}   (SPY Sharpe {rule.spy_sharpe:.2f}, CAGR {rule.spy_cagr:.1%})")
        print(f"  rule-based optimiser      Sharpe {rule.sharpe:5.2f}  CAGR {rule.cagr:6.1%}  maxDD {rule.max_dd:6.1%}")
        for kind, label in (('rl-weight', 'trained weight agent   '), ('untrained-weight', 'untrained weight nets  '),
                            ('rl-regime', 'trained regime agent   ')):
            k = w[w.kind == kind]
            if k.empty:
                continue
            beat = int((k.sharpe > rule.sharpe).sum())
            print(f"  {label} n={len(k):2d} Sharpe mean {k.sharpe.mean():5.2f} [min {k.sharpe.min():5.2f}, max {k.sharpe.max():5.2f}]"
                  f"  CAGR mean {k.cagr.mean():6.1%}  maxDD mean {k.max_dd.mean():6.1%}  beat the rule: {beat}/{len(k)}")
    for kind in ('rl-weight', 'rl-regime'):
        v = per[(per.kind == kind) & (per.window == 'validation')]
        if v.empty:
            continue
        chosen = v.sort_values('sharpe', ascending=False).iloc[0]['name']
        t = per[(per.kind == kind) & (per.name == chosen) & (per.window == 'test')]
        if not t.empty:
            print(f"\n{kind}: the seed with the best VALIDATION Sharpe is {chosen}; its TEST Sharpe is "
                  f"{t.iloc[0].sharpe:.2f}, CAGR {t.iloc[0].cagr:.1%}, maxDD {t.iloc[0].max_dd:.1%}")
    print(f"\nall rows written to {args.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('snapshot'); s.add_argument('--out', required=True); s.add_argument('--end', default=None)
    t = sub.add_parser('train')
    t.add_argument('--agent', choices=['weight', 'regime'], required=True)
    t.add_argument('--seed', type=int, default=0); t.add_argument('--timesteps', type=int, default=200_000)
    t.add_argument('--out', required=True); t.add_argument('--device', choices=['cpu', 'gpu'], default='cpu')
    e = sub.add_parser('evaluate')
    e.add_argument('--runs', required=True); e.add_argument('--out', required=True)
    e.add_argument('--phase-step', type=int, default=8); e.add_argument('--random-nets', type=int, default=5)
    e.add_argument('--checkpoint', default='best_model',
                   help="which saved model of each seed to score. The decision rules use best_model; "
                        "final_model or checkpoint_90k are for looking at what more training does")
    for q in (t, e):
        q.add_argument('--snapshot', default=None); q.add_argument('--end', default=None)
        q.add_argument('--fit-end', default=FIT_END); q.add_argument('--val-start', default=VAL_START)
        q.add_argument('--val-end', default=VAL_END)
    args = p.parse_args()
    {'snapshot': take_snapshot, 'train': train, 'evaluate': evaluate}[args.cmd](args)


if __name__ == '__main__':
    main()
