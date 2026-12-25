"""
short_benchmark.py
------------------
Is the network smart, or does it just short more?

The network is on average about 0.13 share per put shorter than Black-Scholes.
Simple rival without any learning: Black-Scholes delta minus a CONSTANT c.
If a constant short matches the network's CVaR at the same average P&L, the
network adds little. If not, it has learned WHEN to be shorter.

The grid of c is fixed in advance and fully reported. No training: a few seconds.
Needs results/option_hedge.csv (from option_hedge.py) for the network rows.

Run from the project root:  python src/short_benchmark.py

Written with Claude (Anthropic); see the declaration of tools in the paper.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import backtest_real as bt
import option_hedge as oh
from backtest_bootstrap import brcs_in

C_GRID = [0.0, 0.05, 0.10, 0.13, 0.15, 0.20, 0.25, 0.30]   # extra short, shares per put
COLS = ["mean", "std", "VaR5", "CVaR5", "worst"]


def main():
    df = bt.load_inputs()
    end = df.index[-1] + pd.Timedelta(days=1)
    tests = [oh.prepare(brcs_in(df, oh.SPLIT, end)[1:]),
             oh.prepare(brcs_in(df, df.index[0], oh.SPLIT)[1:])]
    net = pd.read_csv("results/option_hedge.csv")
    net = net[net["strategy"] == "deep"].groupby("h")[COLS].mean()

    rows = []
    for h in (0.0, 0.5):
        for c in C_GRID:
            p = np.concatenate([oh.pnl_of(t, h, oh.with_option(t, h)[2] - c) for t in tests])
            rows.append(dict(h=h, strategy=f"BS - {c:.2f}", **bt.stats(p)))
        rows.append(dict(h=h, strategy="network (3 seeds)", **net.loc[h]))
    tab = pd.DataFrame(rows)
    print("\nP&L per BRC on 1,000 (higher is better, except std)\n")
    print(tab.round(2).to_string(index=False))
    Path("results").mkdir(exist_ok=True)
    tab.to_csv("results/short_benchmark.csv", index=False)
    print("\nsaved results/short_benchmark.csv")


if __name__ == "__main__":
    main()
