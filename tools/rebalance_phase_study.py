#!/usr/bin/env python3
"""How much does the backtest depend on the day the rebalance cycle starts?

    python tools/rebalance_phase_study.py                      # live data
    python tools/rebalance_phase_study.py --snapshot runs/data.pkl

The strategy rebalances every `rebalance_period` trading days. Starting that
cycle a few days earlier or later is the same strategy, yet the result moves
a lot, so one run is one draw. This prints every start day and the spread.
"""
import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('STREAMLIT_SERVER_HEADLESS', 'true')

import numpy as np  # noqa: E402

from rl_experiment import data_kwargs, load_market  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--snapshot', default=None, help='pickle written by `rl_experiment.py snapshot`')
    p.add_argument('--end', default=None)
    p.add_argument('--step', type=int, default=8, help='spacing between start days tried')
    args = p.parse_args()
    logging.basicConfig(level=logging.ERROR)

    ae, cfg, dm, aligned, categories = load_market(args.snapshot, args.end)
    logging.getLogger().setLevel(logging.ERROR)
    kw = data_kwargs(aligned)
    features, returns = kw['features'], kw['returns']
    classifier = ae.AdaptiveRegimeClassifier(cfg)
    probs = classifier.walk_forward_train(features, returns['SPY'])

    rows = []
    for offset in range(0, cfg.rebalance_period, args.step):
        optimizer = ae.AlphaDominatorOptimizer(dm.all_tickers, categories, cfg)
        engine = ae.BacktestEngine(cfg)
        res = engine.run(kw['prices'], returns, features, probs, kw['sma_200'], kw['above_sma'],
                         kw['raw_momentum'], kw['relative_strength'], kw['asset_volatilities'],
                         kw['information_ratio'], kw['momentum_score'], kw['golden_cross'],
                         kw['log_returns_30d'], kw['rsi_14'], classifier, optimizer,
                         start_offset=offset)
        m = ae.BacktestEngine._period_metrics(res, cfg.risk_free_rate)
        rows.append((offset, res.index[0].date(), m['portfolio'], m['benchmark'], len(engine.transaction_costs)))

    print(f"data through {features.index[-1].date()}; rebalance every {cfg.rebalance_period} trading days\n")
    print("| Start shift | First day | CAGR | Vol | Sharpe | Max DD | Trades |")
    print("|---:|---|---:|---:|---:|---:|---:|")
    for off, first, pf, _, trades in rows:
        print(f"| {off} | {first} | {pf['cagr']:.1%} | {pf['volatility']:.1%} | {pf['sharpe']:.2f} | {pf['max_drawdown']:.1%} | {trades} |")
    for key, label, fmt in (('sharpe', 'Sharpe', '{:.2f}'), ('cagr', 'CAGR', '{:.1%}'), ('max_drawdown', 'Max DD', '{:.1%}')):
        v = np.array([r[2][key] for r in rows]); b = np.array([r[3][key] for r in rows])
        print(f"\n{label}: mean {fmt.format(v.mean())}, median {fmt.format(np.median(v))}, "
              f"range {fmt.format(v.min())} to {fmt.format(v.max())}  |  SPY: {fmt.format(b.mean())}")


if __name__ == '__main__':
    main()
