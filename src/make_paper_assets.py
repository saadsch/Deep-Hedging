"""
make_paper_assets.py
--------------------
Builds every result table (paper/tables/*.tex) and result figure (figures/*.png) of
the paper from the CSV files in results/. The par-coupon figure comes from
real_inputs.py because it needs the licensed data.

Run from the project root:  python src/make_paper_assets.py
Written with Claude (Anthropic); see the declaration of tools in the paper.
"""
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TAB, FIG = Path("paper/tables"), Path("figures")
BANK, INV = "bank (long put)", "investor (short put)"
NAMES = {"no hedge": "No hedge", "BS delta": "BS delta", "BS band": "BS delta, no-trade band",
         "network raw": "Network, raw history", "network de-meaned": "Network, de-meaned"}
PERIODS = {"2008": ("2007-10-01", "2009-03-31"), "Covid": ("2019-04-01", "2020-03-31"),
           "2022": ("2021-10-01", "2022-10-31")}
INK, GRID = "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"


def num(x, d=1):
    return f"${x:.{d}f}$"


def write(name, spec, header, blocks):
    """blocks: list of (panel title or None, list of rows)."""
    ncol = header.count("&") + 1
    out = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", header + r" \\"]
    for title, rows in blocks:
        out.append("\\midrule")
        if title:
            out.append(f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{{title}}}}} \\\\")
        out += [" & ".join(r) + r" \\" for r in rows]
    out += ["\\bottomrule", "\\end{tabular}"]
    (TAB / f"{name}.tex").write_text("\n".join(out) + "\n")


def tables():
    d = pd.read_csv("results/both_sides.csv")
    cols = ["mean", "std", "VaR5", "CVaR5", "ES97.5", "worst", "costs"]
    head = r"Strategy & Mean & Std & VaR$_{5\%}$ & CVaR$_{5\%}$ & ES$_{2.5\%}$ & Worst & Costs"
    for vol, name in (("sigma_atm", "main_atm"), ("sigma_70", "main_skew")):
        g = d[d.vol == vol].groupby(["side", "strategy"])[cols].mean()
        write(name, "lrrrrrrr", head, [
            (t, [[NAMES[s]] + [num(v) for v in g.loc[(side, s)]] for s in NAMES])
            for side, t in ((BANK, "Bank (long the put)"), (INV, "Investor (short the put)"))])

    x = pd.read_csv("results/differences_vs_bs.csv")
    blocks = []
    for vol, vn in (("sigma_atm", "at-the-money premium"), ("sigma_70", "barrier-volatility premium")):
        for side, sn in ((BANK, "Bank"), (INV, "Investor")):
            y = x[(x.vol == vol) & (x.side == side)].set_index("strategy")
            blocks.append((f"{sn}, {vn}", [
                [NAMES[s], num(y.d_mean[s]), f"$[{y.mean_lo[s]:.1f},\\ {y.mean_hi[s]:.1f}]$",
                 num(y.d_cvar[s]), f"$[{y.cvar_lo[s]:.1f},\\ {y.cvar_hi[s]:.1f}]$",
                 num(y.tilt[s], 2), num(y.r2[s], 2)]
                for s in ("BS band", "network raw", "network de-meaned")]))
    write("differences", "lrrrrrr",
          r"Strategy & $\Delta$Mean & 95\% interval & $\Delta$CVaR$_{5\%}$ & 95\% interval & Tilt & $R^2$",
          blocks)

    s = pd.read_csv("results/simulation_check.csv").groupby(["side", "strategy"])[
        ["mean", "std", "VaR5", "CVaR5", "worst"]].mean()
    write("simulation", "lrrrrr", r"Strategy & Mean & Std & VaR$_{5\%}$ & CVaR$_{5\%}$ & Worst", [
        (t, [[n] + [num(v) for v in s.loc[(side, k)]] for k, n in
             (("BS delta", "BS delta"), ("network", "Network"))])
        for side, t in ((BANK, "Bank (long the put)"), (INV, "Investor (short the put)"))])

    p = pd.read_csv("results/both_sides_per_brc.csv", parse_dates=["issue"])
    masks = {k: p.issue.between(a, b) for k, (a, b) in PERIODS.items()}
    masks["Other"] = ~(masks["2008"] | masks["Covid"] | masks["2022"])
    rows = []
    for side, t in ((BANK, "Bank (long the put)"), (INV, "Investor (short the put)")):
        r = []
        for k in ("BS delta", "network de-meaned"):
            v = p[[c for c in p if c.startswith(f"sigma_atm|{side}|{k}|")]].mean(axis=1)
            r.append([NAMES[k]] + [num(v[m].mean()) for m in masks.values()])
        rows.append((t, r))
    write("periods", "lrrrr", "Strategy & " + " & ".join(
        f"{k} ({int(m.sum())})" for k, m in masks.items()), rows)

    b = pd.read_csv("results/short_benchmark.csv").set_index(["h", "strategy"])
    o = pd.read_csv("results/option_hedge.csv")
    o = o[o.strategy == "deep"].groupby("h")[["mean", "std", "VaR5", "CVaR5", "worst"]].mean()
    c5 = ["mean", "std", "VaR5", "CVaR5", "worst"]
    line = lambda n, r: [n] + [num(v) for v in r]
    write("investor_extra", "lrrrrr", r"Strategy & Mean & Std & VaR$_{5\%}$ & CVaR$_{5\%}$ & Worst", [
        ("Index only", [line("BS delta", b.loc[(0.0, "BS - 0.00"), c5]),
                        line("BS delta $-0.05$", b.loc[(0.0, "BS - 0.05"), c5]),
                        line("BS delta $-0.13$", b.loc[(0.0, "BS - 0.13"), c5]),
                        line("Network", o.loc[0.0])]),
        ("Plus 0.25 vanilla put per embedded put", [line("Network", o.loc[0.25])]),
        ("Plus 0.50 vanilla put per embedded put",
         [line("BS delta", b.loc[(0.5, "BS - 0.00"), c5]),
          line("BS delta $-0.10$", b.loc[(0.5, "BS - 0.10"), c5]), line("Network", o.loc[0.5])])])


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def figures():
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK})
    p = pd.read_csv("results/both_sides_per_brc.csv", parse_dates=["issue"]).sort_values("issue")
    fig, axes = plt.subplots(2, 1, figsize=(5.1, 3.7), sharex=True, constrained_layout=True)
    for ax, side, t in zip(axes, (BANK, INV), ("Bank (long the put)", "Investor (short the put)")):
        style(ax)
        ax.axhline(0, color=INK, lw=0.8)
        for k, c in (("BS delta", BLUE), ("network de-meaned", ORANGE)):
            v = p[[x for x in p if x.startswith(f"sigma_atm|{side}|{k}|")]].mean(axis=1)
            line = pd.Series(v.to_numpy(), index=p.issue)
            # products straddling the July 2012 cut are not tested: leave a visible gap
            line[pd.Timestamp("2011-12-31")] = np.nan
            line = line.sort_index()
            ax.plot(line.index, line, color=c, lw=1.0, label=NAMES[k])
        ax.set_title(t, loc="left", fontsize=9)
        ax.set_ylabel("P&L per 1,000")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.42, 1.0))
    axes[1].set_xlabel("issue date of the product")
    fig.savefig(FIG / "pnl_by_issue.png", dpi=300)
    plt.close(fig)

    # headline: CVaR of the delta hedge and of the network, simulated and real
    sim = pd.read_csv("results/simulation_check.csv").groupby(["side", "strategy"]).CVaR5.mean()
    real = pd.read_csv("results/both_sides.csv")
    real = real[real.vol == "sigma_atm"].groupby(["side", "strategy"]).CVaR5.mean()
    fig, axes = plt.subplots(1, 2, figsize=(5.1, 2.1), constrained_layout=True)
    for ax, t, v in ((axes[0], "Simulated market", {k: (sim[k, "BS delta"], sim[k, "network"]) for k in (BANK, INV)}),
                     (axes[1], "Real prices, 1999-2025",
                      {k: (real[k, "BS delta"], real[k, "network de-meaned"]) for k in (BANK, INV)})):
        style(ax)
        for i, k in enumerate((BANK, INV)):
            for off, val, c, n in ((-0.19, v[k][0], BLUE, "BS delta"), (0.19, v[k][1], ORANGE, "Network")):
                ax.bar(i + off, -val, width=0.35, color=c, label=n if i == 0 else None)
                ax.text(i + off, -val, f"{-val:.0f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks([0, 1], ["Bank", "Investor"])
        ax.margins(y=0.15)
        ax.set_title(t, loc="left", fontsize=9)
    axes[0].set_ylabel("loss per 1,000")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=2,
               loc="outside upper center")
    fig.savefig(FIG / "headline.png", dpi=300)
    plt.close(fig)

    d = pd.read_csv("results/differences_vs_bs.csv")
    fig, ax = plt.subplots(figsize=(5.1, 2.2), constrained_layout=True)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    labels = []
    for i, (side, vol) in enumerate([(BANK, "sigma_atm"), (BANK, "sigma_70"), (INV, "sigma_atm"), (INV, "sigma_70")]):
        for k, c, off in (("network raw", BLUE, 0.16), ("network de-meaned", ORANGE, -0.16)):
            r = d[(d.side == side) & (d.vol == vol) & (d.strategy == k)].iloc[0]
            ax.errorbar(r.d_cvar, 3 - i + off, xerr=[[r.d_cvar - r.cvar_lo], [r.cvar_hi - r.d_cvar]],
                        color=c, marker="o", ms=5, capsize=3, lw=1.5, label=NAMES[k] if i == 0 else None)
        labels.append(("Bank" if side == BANK else "Investor") +
                      (", ATM premium" if vol == "sigma_atm" else ", barrier-vol premium"))
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(4)[::-1], labels)
    ax.set_xlabel(r"change in CVaR$_{5\%}$ against BS delta (right of zero = network better)")
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8, ncol=2, loc="outside upper center")
    fig.savefig(FIG / "cvar_differences.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True)
    tables()
    figures()
    (Path("paper") / "figures").mkdir(exist_ok=True)          # copies for LaTeX
    for f in ("headline.png", "brc_par_coupon.png", "pnl_by_issue.png", "cvar_differences.png"):
        shutil.copy(FIG / f, Path("paper") / "figures" / f)
    print("written:", *sorted(x.name for x in TAB.glob("*.tex")), "and 3 figures")
