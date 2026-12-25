"""
both_sides.py
-------------
Hedge BOTH sides of the down-and-in put (DIP) embedded in a BRC.

  investor = bond + coupon - DIP   -> the BRC holder is SHORT the put
  bank (issuer)                    -> is LONG the put: it pays the premium
                                      (through the coupon) and receives the payoff

The earlier scripts (delta_hedge.py ... short_benchmark.py) all hedge the SHORT
side. This script runs the same out-of-sample test for the bank as well.
side = -1 with the ATM vol must reproduce the earlier numbers (built-in check:
network, seed 0, CVaR5 = -133.87).

Strategies, fixed in advance and all reported:
  no hedge | BS delta | BS delta with a no-trade band | BS delta + constant tilt |
  network trained on raw history | network trained on de-meaned history
Network objective: CVaR 5 % - 1 x mean, 3 seeds, 2 folds split in July 2012.
Two premia: ATM vol, and the vol at the barrier strike (skew).

Run from the project root (about 10-15 minutes):
  python -u src/both_sides.py | tee results/both_sides_log.txt

Written with Claude (Anthropic); see the declaration of tools in the paper.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

import backtest_real as bt
import deep_hedge
import enhance_objective as eo
from backtest_bootstrap import brcs_in

COST = 5 / 10_000
LAMBDA, SEEDS = 1.0, [0, 1, 2]
BAND = 0.05                                 # trade only if delta moved by more than this
TILTS = [-0.15, -0.10, -0.05, 0.05, 0.10, 0.15]
SPLIT = pd.Timestamp("2012-07-01")
SIDES = {"bank (long put)": 1, "investor (short put)": -1}


def prepare(paths, side):
    """Signed position: premium received, payoff owed, hedge ratio, features."""
    S, r, q, s = paths
    S0, knocked, delta, n_puts, premium, payoff = bt.bs_inputs(S, r, q, s)
    hedge = -side * delta                   # short side holds delta, long side -delta
    return dict(S=S, r=r, q=q, n=n_puts, hedge=hedge, premium=-side * premium,
                payoff=-side * payoff, knocked=knocked[:, -1],
                X=bt.features(S, S0, knocked, hedge))


def pnl(P, theta, idx=slice(None)):
    return bt.pnl_and_grad(P["n"][idx, None] * theta, P["S"][idx], P["r"][idx], P["q"][idx],
                           P["premium"][idx], P["payoff"][idx], COST)


def banded(target):
    pos, out = target[:, 0].copy(), np.empty_like(target)
    for i in range(target.shape[1]):
        move = np.abs(target[:, i] - pos) > BAND
        pos = np.where(move, target[:, i], pos)
        out[:, i] = pos
    return out


def train(P, seed):
    """Mean-CVaR training, identical to enhance_objective.train for side = -1."""
    net, w, wm, wv = deep_hedge.MLP(4, bt.HIDDEN, seed), 0.0, 0.0, 0.0
    rng, B = np.random.default_rng(seed), bt.BATCH
    for it in range(1, bt.N_ITER + 1):
        b = rng.choice(len(P["S"]), B, replace=False)
        p, g, _ = pnl(P, net.forward(P["X"][b]), b)
        tail = (-p > w).astype(float)
        d = tail / (bt.ALPHA * B) + LAMBDA / B
        net.adam_step(net.backward(-d[:, None] * g * P["n"][b, None]), bt.LR)
        gw = 1 - tail.mean() / bt.ALPHA
        wm, wv = 0.9 * wm + 0.1 * gw, 0.999 * wv + 0.001 * gw**2
        w -= 0.5 * (wm / (1 - 0.9**it)) / (np.sqrt(wv / (1 - 0.999**it)) + 1e-8)
    return net


def stats(p):
    v = np.percentile(p, 2.5)
    return {**bt.stats(p), "ES97.5": p[p <= v].mean()}


def main():
    t0, rows, per = time.time(), [], None
    for vol in ("sigma_atm", "sigma_70"):
        bt.VOL_COL = vol
        df = bt.load_inputs()
        end = df.index[-1] + pd.Timedelta(days=1)
        folds = [(df[df.index < SPLIT], brcs_in(df, SPLIT, end)),
                 (df[df.index >= SPLIT], brcs_in(df, df.index[0], SPLIT))]
        if per is None:
            per = pd.DataFrame({"issue": np.concatenate([b[0] for _, b in folds])})
        for name, side in SIDES.items():
            T = [prepare(b[1:], side) for _, b in folds]
            per["knocked_in"] = np.concatenate([t["knocked"] for t in T])

            def add(strategy, seed, thetas):
                res = [pnl(t, th) for t, th in zip(T, thetas)]
                p = np.concatenate([x[0] for x in res])
                rows.append(dict(vol=vol, side=name, strategy=strategy, seed=seed, **stats(p),
                                 costs=np.concatenate([x[2] for x in res]).mean()))
                per[f"{vol}|{name}|{strategy}|{seed}"] = p

            add("no hedge", "-", [0 * t["hedge"] for t in T])
            add("BS delta", "-", [t["hedge"] for t in T])
            add("BS band", "-", [banded(t["hedge"]) for t in T])
            for c in TILTS:
                add(f"BS {c:+.2f}", "-", [t["hedge"] + c for t in T])
            for seed in SEEDS:
                for label, demean in (("network raw", False), ("network de-meaned", True)):
                    nets = [train(prepare(eo.bootstrap_paths(h, bt.N_TRAIN, seed, demean), side),
                                  seed) for h, _ in folds]
                    add(label, seed, [n.forward(t["X"]) for n, t in zip(nets, T)])
            print(f"{vol}, {name}: done ({(time.time() - t0) / 60:.1f} min)")

    tab = pd.DataFrame(rows)
    cols = ["mean", "std", "VaR5", "CVaR5", "ES97.5", "worst", "costs"]
    g = tab.groupby(["vol", "side", "strategy"], sort=False)
    avg = g[cols].mean()
    avg["CVaR5 min"], avg["CVaR5 max"] = g["CVaR5"].min(), g["CVaR5"].max()
    print(f"\n{len(per)} real BRCs, P&L per 1,000, 5 bp, networks averaged over seeds\n")
    for key, block in avg.groupby(level=[0, 1], sort=False):
        print(f"--- premium at {key[0]}, {key[1]}")
        print(block.droplevel([0, 1]).round(2).to_string(), "\n")
    Path("results").mkdir(exist_ok=True)
    tab.to_csv("results/both_sides.csv", index=False)
    per.to_csv("results/both_sides_per_brc.csv", index=False)
    print("saved results/both_sides.csv and results/both_sides_per_brc.csv")


if __name__ == "__main__":
    main()
