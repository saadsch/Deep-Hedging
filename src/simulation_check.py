"""
simulation_check.py
-------------------
Controlled experiment, no licensed data: train and test in the SAME
Black-Scholes world (r = 3 %, q = 1.5 %, sigma = 20 %) for both sides of the put.
If the network beats the delta hedge here but not on real paths, the problem is
the gap between training paths and reality, not the network or its training.

Run from the project root (about 2-4 minutes):  python -u src/simulation_check.py
Written with Claude (Anthropic); see the declaration of tools in the paper.
"""
import numpy as np
import pandas as pd

import backtest_real as bt
import both_sides as bs

R, Q, VOL, N_PATHS = 0.03, 0.015, 0.20, 10_000


def gbm(seed):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((N_PATHS, bt.N))
    x = np.cumsum((R - Q - 0.5 * VOL**2) * bt.DT + VOL * np.sqrt(bt.DT) * z, axis=1)
    S = 100 * np.exp(np.concatenate([np.zeros((N_PATHS, 1)), x], axis=1))
    const = lambda c: np.full((N_PATHS, bt.N), c)
    return S, const(R), const(Q), const(VOL)


def main():
    train, test, rows = gbm(1), gbm(2), []
    for name, side in bs.SIDES.items():
        P, T = bs.prepare(train, side), bs.prepare(test, side)
        rows.append(dict(side=name, strategy="BS delta", seed="-", **bs.stats(bs.pnl(T, T["hedge"])[0])))
        for seed in bs.SEEDS:
            p = bs.pnl(T, bs.train(P, seed).forward(T["X"]))[0]
            rows.append(dict(side=name, strategy="network", seed=seed, **bs.stats(p)))
    tab = pd.DataFrame(rows)
    tab.to_csv("results/simulation_check.csv", index=False)
    print(tab.groupby(["side", "strategy"], sort=False)[["mean", "std", "VaR5", "CVaR5", "worst"]]
          .mean().round(2).to_string())


if __name__ == "__main__":
    main()
