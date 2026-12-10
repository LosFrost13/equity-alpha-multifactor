"""Figures for the README and research report."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .factors import FAMILIES
from .plotting import INK2, NEG, POS, SERIES, caption, plt, style


def fig_signal_tstats(rep: pd.DataFrame, path, note):
    style()
    fam_color = {f: SERIES[i] for i, f in enumerate(FAMILIES)}
    r = rep.sort_values("t_stat")
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.barh(r.index, r["t_stat"], color=[fam_color[f] for f in r["family"]], height=0.7)
    for v in (-2, 2):
        ax.axvline(v, color=INK2, lw=0.8, ls="--")
    ax.set_xlabel("t-statistic of monthly rank IC (21-day horizon)")
    ax.set_title("Signal significance, development period")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in fam_color.values()]
    ax.legend(handles, list(fam_color), loc="lower right")
    ax.grid(axis="y", visible=False)
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)


def fig_quintiles(qr: pd.DataFrame, path, title, note):
    style()
    m = qr.mean() * 100
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar([f"Q{i}" for i in m.index], m.values, color=SERIES[0], width=0.6)
    ax.axhline(0, color=INK2, lw=0.8)
    for i, v in enumerate(m.values):
        ax.text(i, v + (0.03 if v >= 0 else -0.08), f"{v:.2f}", ha="center", fontsize=8, color=INK2)
    ax.set_ylabel("Mean next-21-day return (%)")
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)


def fig_ic_decay(rep: pd.DataFrame, horizons, path, top, note):
    style()
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for i, s in enumerate(top):
        y = [rep.loc[s, f"ic_h{h}"] for h in horizons]
        ax.plot(range(len(horizons)), y, marker="o", ms=5, color=SERIES[i], label=s)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(horizons)), [f"{h}d" for h in horizons])
    ax.set_xlabel("Forward-return horizon")
    ax.set_ylabel("Mean rank IC")
    ax.set_title("Information coefficient by horizon (signal decay)")
    ax.legend(ncol=2, fontsize=8)
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)


def fig_nav(navs: dict, path, note):
    style()
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for i, (name, s) in enumerate(navs.items()):
        ax.plot(s.index, s / s.iloc[0] * 100, color=SERIES[i], lw=1.8 if i == 0 else 1.3, label=name)
    ax.set_ylabel("NAV (start = 100)")
    ax.set_title("Walk-forward NAV, net of all costs")
    ax.legend(fontsize=8)
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)


def fig_exposures(exp: pd.Series, path, note):
    style()
    e = exp.sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(e.index, e.values, color=[POS if v >= 0 else NEG for v in e.values], height=0.6)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("Average NAV-weighted exposure (z-score units)")
    ax.set_title("Portfolio style exposures after optimisation")
    ax.grid(axis="y", visible=False)
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)


def fig_attribution(att_sum: pd.Series, path, note):
    style()
    a = att_sum / 1e6
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh(a.index[::-1], a.values[::-1], color=[POS if v >= 0 else NEG for v in a.values[::-1]], height=0.6)
    ax.axvline(0, color=INK2, lw=0.8)
    for i, v in enumerate(a.values[::-1]):
        ax.text(v + (0.4 if v >= 0 else -0.4), i, f"{v:+.1f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8, color=INK2)
    lo, hi = min(a.min(), 0), max(a.max(), 0)
    ax.set_xlim(lo - 0.15 * (hi - lo), hi + 0.12 * (hi - lo))
    ax.set_xlabel("Cumulative P&L ($ millions)")
    ax.set_title("Return attribution, primary strategy")
    ax.grid(axis="y", visible=False)
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)


def fig_risk_forecast(reb: pd.DataFrame, daily: pd.DataFrame, path, note):
    style()
    r = daily["ret"]
    real = r.rolling(21).std().shift(-20) * np.sqrt(252)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(reb["date"], reb["ex_ante_vol_annual"] * 100, color=SERIES[0], label="Forecast (risk model)")
    ax.plot(real.index, real * 100, color=SERIES[1], lw=1.2, label="Realised, next 21 days")
    ax.set_ylabel("Annualised volatility (%)")
    ax.set_title("Forecast vs realised portfolio risk")
    ax.legend(fontsize=8)
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)


def fig_cost_sensitivity(cs: pd.DataFrame, path, note):
    style()
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot(cs["cost_multiplier"], cs["sharpe"], marker="o", ms=6, color=SERIES[0])
    for x, y in zip(cs["cost_multiplier"], cs["sharpe"]):
        ax.text(x, y + 0.05, f"{y:.2f}", ha="center", fontsize=8, color=INK2)
    ax.set_xlabel("Transaction cost multiplier (1 = base model)")
    ax.set_ylabel("Net Sharpe ratio")
    ax.set_title("Cost sensitivity of the primary strategy")
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)
