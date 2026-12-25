"""
analyse_results.py
------------------
Two questions about the saved results of both_sides.py (no training, no market
data needed, a few seconds):

1. Are the differences to the Black-Scholes delta hedge larger than chance?
   Products overlap (a new one-year BRC every month), so single products are not
   independent. We resample blocks of 12 consecutive issue months (moving block
   bootstrap) and recompute the difference in CVaR 5 % and in the mean.
2. What does the network do differently? "BS + c" minus "BS" is the P&L of
   holding c more index shares per put. Regressing (network - BS) on it gives the
   constant index tilt that best mimics the network, and the R2 says how much of
   the network's behaviour such a constant tilt explains.

Run from the project root:  python src/analyse_results.py
Written with Claude (Anthropic); see the declaration of tools in the paper.
"""
import numpy as np
import pandas as pd

BLOCK, N_BOOT, SEED = 12, 5000, 0
STRATEGIES = ["BS band", "BS +0.10", "BS -0.10", "network raw", "network de-meaned"]


def cvar(p):
    """Same definition as backtest_real.stats: mean of outcomes at or below VaR 5 %."""
    v = np.percentile(p, 5, axis=0)
    return np.where(p <= v, p, np.nan)


def cvar5(p):
    return np.nanmean(cvar(p), axis=0)


def main():
    d = pd.read_csv("results/both_sides_per_brc.csv", parse_dates=["issue"]).sort_values("issue")
    n, rng = len(d), np.random.default_rng(SEED)
    starts = rng.integers(0, n - BLOCK + 1, (int(np.ceil(n / BLOCK)), N_BOOT))
    idx = (starts[:, None, :] + np.arange(BLOCK)[None, :, None]).reshape(-1, N_BOOT)[:n]
    rows = []
    for vol in ("sigma_atm", "sigma_70"):
        for side in ("bank (long put)", "investor (short put)"):
            pre = f"{vol}|{side}|"
            bs = d[pre + "BS delta|-"].to_numpy()
            index_pnl = d[pre + "BS +0.05|-"].to_numpy() - bs       # 0.05 extra shares per put
            for strat in STRATEGIES:
                cols = [c for c in d.columns if c.startswith(pre + strat + "|")]
                P = d[cols].to_numpy()                               # one column per seed
                dc = np.mean([cvar5(P[:, k]) for k in range(P.shape[1])]) - cvar5(bs)
                boot = np.mean([cvar5(P[:, k][idx]) for k in range(P.shape[1])], 0) - cvar5(bs[idx])
                diff = P.mean(1) - bs
                slope, icpt = np.polyfit(index_pnl, diff, 1)
                r2 = np.corrcoef(index_pnl, diff)[0, 1] ** 2
                bm = diff[idx].mean(0)
                rows.append(dict(vol=vol, side=side, strategy=strat, d_mean=diff.mean(),
                                 mean_lo=np.percentile(bm, 2.5), mean_hi=np.percentile(bm, 97.5),
                                 d_cvar=dc, cvar_lo=np.percentile(boot, 2.5),
                                 cvar_hi=np.percentile(boot, 97.5), tilt=0.05 * slope, r2=r2))
    out = pd.DataFrame(rows)
    out.to_csv("results/differences_vs_bs.csv", index=False)
    print("Difference to BS delta (positive = better), 95 % block-bootstrap intervals\n")
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
