"""End-to-end run: data -> research -> models -> risk -> optimiser ->
execution -> walk-forward backtest -> attribution -> reconciliation -> reports.

    python scripts/run_all.py                    # synthetic ground-truth market
    python scripts/run_all.py --source yahoo     # real US prices (needs internet)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eqalpha import reporting as R  # noqa: E402
from eqalpha.attribution import pnl_attribution, risk_report, style_exposures  # noqa: E402
from eqalpha.backtest import Backtester, performance  # noqa: E402
from eqalpha.config import FIG_DIR, REPORTS_DIR, Config, DataConfig, ModelConfig  # noqa: E402
from eqalpha.factors import FAMILY_OF  # noqa: E402
from eqalpha.models import evaluate_predictions, make_panel, walk_forward  # noqa: E402
from eqalpha.pipeline import build_dataset  # noqa: E402
from eqalpha.reconcile import constraint_audit, reconcile  # noqa: E402
from eqalpha.research import factor_correlation, ic_series, quantile_returns, signal_report  # noqa: E402
from eqalpha.risk_model import build_risk_model, covariance_bias_test  # noqa: E402


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.1f}s] {msg}", flush=True)


def split_perf(res, holdout):
    out = {"full_oos": performance(res.daily, res.rebalances, res.initial_nav)}
    for label, m in [("development_oos", res.daily.index < holdout),
                     ("locked_holdout", res.daily.index >= holdout)]:
        d = res.daily[m]
        out[label] = performance(d, None, d["nav"].iloc[0] / (1 + d["ret"].iloc[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="real", choices=["real", "synthetic", "yahoo"])
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    if args.source == "real":
        cfg = Config(data=replace(DataConfig(), source="real", start="2016-12-01", end="2026-12-10",
                                  universe_size=500, min_adv_usd=10e6),
                     model=replace(ModelConfig(), first_test_year=2020, holdout_start="2025-01-01"))
    else:
        cfg = Config(data=replace(DataConfig(), source=args.source))
    REP = REPORTS_DIR / "synthetic" if args.source == "synthetic" else REPORTS_DIR
    FIG = REP / "figures"
    FIG.mkdir(parents=True, exist_ok=True)
    tag = {"synthetic": "Synthetic ground-truth market (see README).",
           "real": "Real data: Yahoo Finance prices + SEC filings; today's large caps (survivorship bias).",
           "yahoo": "Yahoo Finance prices only; current constituents (survivorship bias)."}[args.source]
    holdout = pd.Timestamp(cfg.model.holdout_start)

    log(f"building point-in-time dataset ({args.source})")
    ds = build_dataset(cfg, refresh=args.refresh)
    dev = ds.rebal_dates[ds.rebal_dates < holdout]

    # ------------------------------------------------------------ research
    log(f"alpha research on {len(ds.signals)} signals, development period only")
    sig_dev = {k: v.loc[dev] for k, v in ds.signals.items()}
    fwd_dev = {h: f.loc[dev] for h, f in ds.fwd.items()}
    mkt_m = ds.mkt.reindex(ds.prices.index)
    mkt_fwd = np.expm1(np.log1p(mkt_m).rolling(21).sum().shift(-21)).reindex(dev)
    mkt_vol = mkt_m.rolling(63).std().reindex(dev)
    rep = signal_report(sig_dev, fwd_dev, cfg.research.horizon, mkt_fwd, mkt_vol,
                        ds.adv_usd, cost_bps_per_turn=float(ds.spread_bps.median().median() / 2 + 10),
                        macro=ds.macro)
    if ds.truth is not None:
        for latent in ["value", "quality", "drift", "growth"]:
            t = ds.truth[latent].loc[dev].where(ds.universe.loc[dev])
            rep[f"corr_true_{latent}"] = [ic_series(sig_dev[s], t).mean() for s in rep.index]
    rep.round(5).to_csv(REP / "signal_report.csv")
    factor_correlation(sig_dev).round(3).to_csv(REP / "factor_correlation.csv")
    R.fig_signal_tstats(rep, FIG / "signal_tstats.png", tag + " Dashed lines: |t| = 2.")
    top = rep[rep["t_stat"] > 2].sort_values("t_stat", ascending=False).index[:6].tolist()
    R.fig_ic_decay(rep, cfg.research.decay_horizons, FIG / "ic_decay.png", top, tag)

    # ------------------------------------------------------------ models
    log("walk-forward model training (ew, ridge, enet, lgbm) with purging")
    panel = make_panel(ds.signals, ds.target, ds.universe.loc[ds.rebal_dates])
    preds, refit_log = walk_forward(panel, ds.prices.index, cfg.model, cfg.research.horizon)
    model_ic = evaluate_predictions(preds, ds.target, cfg.model.holdout_start)
    model_ic.round(4).to_csv(REP / "model_ic.csv", index=False)
    dev_ic = model_ic[model_ic.period == "development_oos"].set_index("model")["ic_mean"]
    primary = dev_ic.idxmax()          # chosen on development OOS only
    log(f"primary model (best development-OOS IC): {primary}")
    rl = pd.DataFrame([{k: (json.dumps({a: round(float(b), 5) for a, b in v.items()}) if isinstance(v, dict)
                            else ",".join(v) if isinstance(v, list) else v) for k, v in r.items()}
                       for r in refit_log])
    rl.to_csv(REP / "refit_log.csv", index=False)
    qr = quantile_returns(preds[primary], ds.fwd[cfg.research.horizon])
    qr.to_csv(REP / "primary_quintile_returns.csv")
    R.fig_quintiles(qr, FIG / "quintile_returns.png",
                    f"Out-of-sample quintile returns, {primary} forecast",
                    tag + f" High-minus-low: {(qr.iloc[:, -1] - qr.iloc[:, 0]).mean() * 100:.2f} pp/month, before costs.")
    roll_ic = ic_series(preds[primary], ds.target).rolling(12, min_periods=6).mean()
    roll_ic.rename("rolling_12m_ic").to_csv(REP / "monitoring_rolling_ic.csv")

    # ------------------------------------------------------------ risk model
    log("estimating multifactor risk model")
    ud = ds.universe.reindex(ds.prices.index).ffill().fillna(False).astype(bool) & ds.prices.notna()
    rm = build_risk_model(ds.returns, ds.prices, ds.volume, ds.mcap, ds.mkt, ds.sectors,
                          signals_bm=ds.value_daily, universe_daily=ud)
    cb = covariance_bias_test(rm, ds.returns, ds.universe, dev[dev >= f"{cfg.model.first_test_year - 1}-01-01"])
    cb.round(4).to_csv(REP / "covariance_bias_test.csv", index=False)

    # ------------------------------------------------------------ backtests
    bt = Backtester(ds, rm, cfg)
    start = pd.Timestamp(f"{cfg.model.first_test_year}-01-01")
    runs = {}
    log("backtest: optimised primary (immediate execution)")
    runs["optimised"] = bt.run(bt.optimized_target(preds[primary]), start, name="optimised")
    log("backtest: optimised primary (5-day participation execution)")
    runs["optimised_participation"] = bt.run(bt.optimized_target(preds[primary]), start,
                                             name="optimised_participation", execution="participation")
    log("backtest: benchmarks")
    runs["ew_factor_quintile_ls"] = bt.run(bt.quantile_target(preds["ew"]), start, name="ew_factor_quintile_ls")
    runs["unconstrained_quintile_ls"] = bt.run(bt.quantile_target(preds[primary]), start,
                                               name="unconstrained_quintile_ls")
    perf = {k: split_perf(v, holdout) for k, v in runs.items()}
    log("cost sensitivity runs")
    cs_rows = []
    for m in [0.0, 0.5, 1.0, 2.0, 3.0]:
        res = runs["optimised"] if m == 1.0 else bt.run(bt.optimized_target(preds[primary], cost_mult=m),
                                                        start, cost_mult=m, name=f"cost_x{m}")
        p = performance(res.daily, res.rebalances, res.initial_nav)
        cs_rows.append({"cost_multiplier": m, **p})
    cs = pd.DataFrame(cs_rows)
    cs.round(4).to_csv(REP / "cost_sensitivity.csv", index=False)

    # ------------------------------------------------------------ attribution / audit
    log("attribution, risk report, reconciliation, constraint audit")
    main_res = runs["optimised"]
    att = pnl_attribution(main_res, ds, rm)
    att.to_csv(REP / "attribution_daily.csv")
    rr = risk_report(main_res, ds, rm)
    rr.to_csv(REP / "risk_report_daily.csv")
    se = style_exposures(main_res, ds, rm)
    se.to_csv(REP / "style_exposures.csv")
    recon = {k: reconcile(v, ds, cfg) for k, v in runs.items()}
    audit = constraint_audit(main_res, ds, bt, cfg)
    audit.to_csv(REP / "constraint_audit.csv", index=False)
    main_res.trades.to_csv(REP / "trade_ledger_primary.csv.gz", index=False)
    main_res.rebalances.to_csv(REP / "rebalances_primary.csv", index=False)
    pd.DataFrame({k: v.daily["nav"] for k, v in runs.items()}).to_csv(REP / "nav_daily.csv")

    # ------------------------------------------------------------ figures + summary
    R.fig_nav({"Optimised (primary)": runs["optimised"].daily["nav"],
               "Optimised, 5-day participation": runs["optimised_participation"].daily["nav"],
               "Equal-weight factor quintile L/S": runs["ew_factor_quintile_ls"].daily["nav"],
               "Unconstrained model quintile L/S": runs["unconstrained_quintile_ls"].daily["nav"]},
              FIG / "nav.png", tag + f" Locked holdout starts {cfg.model.holdout_start}.")
    R.fig_exposures(se.mean(), FIG / "style_exposures.png", tag)
    comp = att[["market", "industry"] + [c for c in att if c.startswith("style_")]
               + ["specific", "financing", "borrow", "trading_costs"]].sum()
    R.fig_attribution(comp, FIG / "attribution.png", tag + " Components sum exactly to NAV change.")
    R.fig_risk_forecast(main_res.rebalances, main_res.daily, FIG / "risk_forecast.png", tag)
    R.fig_cost_sensitivity(cs, FIG / "cost_sensitivity.png", tag)

    summary = {
        "source": args.source, "primary_model": primary,
        "n_signals": len(ds.signals), "n_rebalances": int(len(main_res.rebalances)),
        "performance": perf, "model_ic": model_ic.to_dict(orient="records"),
        "covariance_bias": cb.to_dict(orient="records"), "reconciliation": recon,
        "constraint_audit_pass_rate": float(audit["ok"].mean()),
        "attribution_max_unexplained_usd": float(att["unexplained"].abs().max()),
        "attribution_totals_usd": comp.round(0).to_dict(),
        "signals_passing_t2": rep.index[rep["t_stat"] > 2].tolist(),
    }
    with open(REP / "results.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else str(o))
    log("done -> reports/")
    p = perf["optimised"]
    for k in ["full_oos", "development_oos", "locked_holdout"]:
        print(f"  {k:16s} Sharpe {p[k]['sharpe']:.2f}  CAGR {p[k]['cagr']:.2%}  MaxDD {p[k]['max_drawdown']:.2%}")


if __name__ == "__main__":
    main()
