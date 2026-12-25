"""
option_hedge.py
---------------
Extension: semi-static option overlay + deep hedge.

Investor's side (short put). At issue the hedger buys h vanilla puts per embedded down-and-in put (same
maturity, strike 100 %), pays the Black-Scholes price at that day's ATM implied
vol plus OPT_COST of it, and HOLDS them to maturity. The index hedge is then
rebalanced daily on the combined position (delta of the DIP minus h deltas of
the put), either with Black-Scholes or with the neural network.

Why buy-and-hold: training paths are glued from random 21-day blocks, so implied
vol jumps at every join. A network trading the option daily would learn to
exploit those artificial jumps. A held option is only priced at issue and paid
at maturity, so it is never marked at a join.

h is NOT optimised. The whole grid H_GRID is fixed in advance and fully reported.
h = 0 is the current model (lambda = 1, de-meaned bootstrap) and must reproduce
the numbers of enhance_objective.py: a built-in check.

Run from the project root:
  python -u src/option_hedge.py | tee results/option_hedge_log.txt

Written with Claude (Anthropic); see the declaration of tools in the paper.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

import backtest_real as bt
import deep_hedge
from backtest_bootstrap import brcs_in
from tune_validated import bootstrap_paths

H_GRID = [0.0, 0.25, 0.5]     # puts bought per embedded down-and-in put
OPT_COST = 0.01               # 1 % of the option price, paid once at issue
COST = 5 / 10_000             # 5 bp on the index
LAMBDA, BLOCK, SEEDS = 1.0, 21, [0, 1, 2]
SPLIT = pd.Timestamp("2012-07-01")


def prepare(paths):
    """Down-and-in put inputs + price, delta and payoff of the vanilla put."""
    S, r, q, s = paths
    S0, knocked, delta, n_puts, premium, payoff = bt.bs_inputs(S, r, q, s)
    K = bt.STRIKE * S0[:, None]
    tau = (bt.N - np.arange(bt.N)) * bt.DT
    sT = s * np.sqrt(tau)
    d1 = (np.log(S[:, :-1] / K) + (r - q + 0.5 * s**2) * tau) / sT
    put_delta = -np.exp(-q * tau) * norm.cdf(-d1)
    put_price = (K[:, 0] * np.exp(-r[:, 0]) * norm.cdf(-(d1 - sT)[:, 0])
                 - S0 * np.exp(-q[:, 0]) * norm.cdf(-d1[:, 0]))      # at issue, T = 1
    return dict(S=S, r=r, q=q, S0=S0, knocked=knocked, delta=delta, n_puts=n_puts,
                premium=premium, payoff=payoff, put_delta=put_delta,
                put_price=n_puts * put_price,
                put_payoff=n_puts * np.maximum(K[:, 0] - S[:, -1], 0))


def with_option(P, h):
    """Net liability once h puts are held: premium, payoff, delta, features."""
    premium = P["premium"] - h * P["put_price"] * (1 + OPT_COST)
    payoff = P["payoff"] - h * P["put_payoff"]
    delta = P["delta"] - h * P["put_delta"]
    return premium, payoff, delta, bt.features(P["S"], P["S0"], P["knocked"], delta)


def pnl_of(P, h, theta):
    premium, payoff, _, _ = with_option(P, h)
    return bt.pnl_and_grad(P["n_puts"][:, None] * theta, P["S"], P["r"], P["q"],
                           premium, payoff, COST)[0]


def train(P, h, seed):
    """Same mean-CVaR training as enhance_objective.train, on the net liability."""
    premium, payoff, _, X = with_option(P, h)
    S, r, q, n = P["S"], P["r"], P["q"], P["n_puts"]
    net, w, wm, wv = deep_hedge.MLP(X.shape[-1], bt.HIDDEN, seed), 0.0, 0.0, 0.0
    rng, B = np.random.default_rng(seed), bt.BATCH
    for it in range(1, bt.N_ITER + 1):
        b = rng.choice(len(S), B, replace=False)
        theta = net.forward(X[b])
        pnl, g, _ = bt.pnl_and_grad(n[b, None] * theta, S[b], r[b], q[b],
                                    premium[b], payoff[b], COST)
        tail = (-pnl > w).astype(float)
        d_loss = tail / (bt.ALPHA * B) + LAMBDA / B
        net.adam_step(net.backward(-d_loss[:, None] * g * n[b, None]), bt.LR)
        gw = 1 - tail.mean() / bt.ALPHA
        wm, wv = 0.9 * wm + 0.1 * gw, 0.999 * wv + 0.001 * gw**2
        w -= 0.5 * (wm / (1 - 0.9**it)) / (np.sqrt(wv / (1 - 0.999**it)) + 1e-8)
    return net


def main():
    t0 = time.time()
    df = bt.load_inputs()
    end = df.index[-1] + pd.Timedelta(days=1)
    folds = [("A", df[df.index < SPLIT], brcs_in(df, SPLIT, end)),
             ("B", df[df.index >= SPLIT], brcs_in(df, df.index[0], SPLIT))]
    tests = {name: prepare(b[1:]) for name, _, b in folds}
    issue = np.concatenate([b[0] for _, _, b in folds])
    per = pd.DataFrame({"issue": issue})
    rows = []
    print(f"{len(issue)} test BRCs, average DIP premium "
          f"{np.concatenate([t['premium'] for t in tests.values()]).mean():.1f}, average put price "
          f"{np.concatenate([t['put_price'] for t in tests.values()]).mean():.1f} per 1,000")

    for h in H_GRID:
        p = np.concatenate([pnl_of(t, h, with_option(t, h)[2]) for t in tests.values()])
        rows.append(dict(strategy="BS delta", h=h, seed="-", **bt.stats(p)))
        per[f"BS h={h:g}"] = p
    for seed in SEEDS:
        out, tilt = {h: [] for h in H_GRID}, []
        for name, hist, _ in folds:
            sim = prepare(bootstrap_paths(hist, bt.N_TRAIN, seed, BLOCK))
            for h in H_GRID:
                theta = train(sim, h, seed).forward(with_option(tests[name], h)[3])
                out[h].append(pnl_of(tests[name], h, theta))
                if h == 0:
                    tilt.append((theta - tests[name]["delta"]).mean(1))
        for h in H_GRID:
            p = np.concatenate(out[h])
            rows.append(dict(strategy="deep", h=h, seed=seed, **bt.stats(p)))
            per[f"deep h={h:g} seed{seed}"] = p
        print(f"  seed {seed} done ({(time.time() - t0) / 60:.1f} min); h=0 average share "
              f"position vs BS: {np.concatenate(tilt).mean():+.4f} per put")

    tab = pd.DataFrame(rows)
    print("\nP&L per BRC on 1,000 (higher is better, except std)\n")
    print(tab.round(2).to_string(index=False))
    cols = ["mean", "std", "VaR5", "CVaR5", "worst"]
    print("\nAverage over seeds:")
    print(tab.groupby(["strategy", "h"])[cols].mean().round(2).to_string())
    Path("results").mkdir(exist_ok=True)
    tab.to_csv("results/option_hedge.csv", index=False)
    per.to_csv("results/option_hedge_per_brc.csv", index=False)
    print("\nsaved results/option_hedge.csv and results/option_hedge_per_brc.csv")


if __name__ == "__main__":
    main()
