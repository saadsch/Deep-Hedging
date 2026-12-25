"""Checks that need no licensed data. Run from the project root: python tests/test_core.py
Written with Claude (Anthropic); see the declaration of tools in the paper."""
import sys
sys.path.insert(0, "src")
import numpy as np
import backtest_real as bt
import both_sides as bs
from brc_pricing import daily_barrier, down_and_in_put, mc_down_and_in_put


def paths(n=300):
    z = np.random.default_rng(0).standard_normal((n, bt.N))
    S = 100 * np.exp(np.concatenate([np.zeros((n, 1)), np.cumsum(-0.02 / 252 + 0.3 / 252**0.5 * z, 1)], 1))
    c = lambda x: np.full((n, bt.N), x)
    return S, c(0.03), c(0.015), c(0.3)


def test_closed_form_matches_monte_carlo():
    price = down_and_in_put(100, 100, daily_barrier(70, 0.2), 1, 0.03, 0.015, 0.2)
    mc, se = mc_down_and_in_put(100, 100, 70, 1, 0.03, 0.015, 0.2)
    assert abs(price - mc) < 3 * se


def test_bank_and_investor_are_mirror_images_without_costs():
    cost, bs.COST = bs.COST, 0.0
    L, S = bs.prepare(paths(), 1), bs.prepare(paths(), -1)
    assert np.allclose(bs.pnl(L, L["hedge"])[0], -bs.pnl(S, S["hedge"])[0])
    bs.COST = cost


def test_unhedged_bank_gains_in_a_crash():
    L = bs.prepare(paths(), 1)
    big = -L["payoff"] > 300
    assert big.any() and (bs.pnl(L, 0 * L["hedge"])[0][big] > 0).all()


def test_pnl_gradient():
    P = bs.prepare(paths(20), 1)
    th = np.random.default_rng(1).uniform(-0.8, 0.8, P["hedge"].shape)
    p, g, _ = bs.pnl(P, th)
    e = np.zeros_like(th); e[4, 100] = 1e-6
    assert abs((bs.pnl(P, th + e)[0][4] - p[4]) / 1e-6 - P["n"][4] * g[4, 100]) < 1e-3


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok ", name)
