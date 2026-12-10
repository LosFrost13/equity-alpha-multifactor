# Multifactor Market-Neutral Equity Fund

A scaled-down systematic equity long/short fund, built as a reproducible research platform rather than a single signal notebook. It covers point-in-time data, a 34-signal factor library, IC research, ML return forecasts with purged walk-forward validation, a Barra-style risk model, a transaction-cost-aware CVXPY optimizer, an execution simulator, a daily backtest with a reconciled trade ledger, and risk and return attribution.

The workflow follows the publicly described process of systematic equity managers such as AQR. Every algorithm, dataset and limit here is an educational implementation, not a proprietary specification.

![NAV](reports/figures/nav.png)

## Headline results (walk-forward, net of all costs)

$100m NAV, monthly rebalance, 2019–2024. Model choice was made on the 2019–2022 development period only. **2023–2024 is a locked holdout** that no design decision looked at.

| Strategy | Period | Net Sharpe | CAGR | Vol | Max DD |
|---|---|---|---|---|---|
| **Optimised (primary, Ridge forecast)** | 2019–2024 | **1.62** | 11.8% | 5.8% | −5.7% |
| Optimised (primary) | Dev OOS 2019–22 | 1.60 | 11.5% | 5.6% | −5.7% |
| Optimised (primary) | Locked holdout 2023–24 | 1.64 | 12.3% | 6.0% | −4.9% |
| Optimised, 5-day participation execution | 2019–2024 | 1.69 | 12.1% | 5.7% | −6.2% |
| Benchmark: equal-weight factor quintile L/S | 2019–2024 | 0.96 | 7.7% | 5.8% | −6.2% |
| Benchmark: unconstrained model quintile L/S | 2019–2024 | 1.22 | 11.6% | 7.6% | −12.4% |

CAGR includes about 2% a year of interest on cash. Sharpe is measured on returns in excess of that rate.

> **Read this before the numbers.** The default run uses a **synthetic market with a known data-generating process** (explained below), because point-in-time fundamentals, historical index membership and borrow data are paid datasets. The synthetic market has real alpha planted in it on purpose, so these Sharpe ratios test whether *the pipeline* works. They are not a claim about live markets. Run `python scripts/run_all.py --source yahoo` to run the price/volume part of the pipeline on real US stocks.

### What the numbers show
* **Optimization adds value over naive factor portfolios.** On the same forecasts, the constrained optimizer beats the unconstrained quintile book on Sharpe (1.62 vs 1.22) with half the drawdown and about 40% of the trading costs. The gain comes from risk control (beta, industry and style limits) and cost-aware trading.
* **The pipeline recovers the planted ground truth.** Every signal that passes |t| > 2 loads on a true driver: value, quality or persistent drift (momentum). See the `corr_true_*` columns in `reports/signal_report.csv`. `sales_growth` tracks the zero-alpha "growth" decoy (correlation 0.75) and stays below the bar. `eps_growth` scrapes past it only because EPS changes also carry quality and value information. Industry momentum and asset growth come out significantly *negative*, which is the expected multiple-testing false positive among 34 signals. The economic-sign rule in the EW model rejects them.
* **Execution matters.** Splitting orders over 5 days cuts trading costs from $9.7m to $6.6m (−32%) with little extra timing risk.
* **Cost sensitivity is non-monotonic.** Doubling costs *raised* Sharpe (1.74 vs 1.62), because a higher cost penalty makes the optimizer trade less and the base cost aversion is under-tuned. Tripling costs cuts Sharpe to 1.38. That is a finding to investigate, not something to hide (see `reports/cost_sensitivity.csv`).

## Architecture

```mermaid
flowchart LR
    A[Point-in-time data<br/>prices, 10-K/10-Q,<br/>universe, delistings] --> B[Factor library<br/>34 signals, 6 families]
    B --> C[IC research<br/>ICIR, decay, quintiles,<br/>regimes, capacity]
    B --> D[Return forecast<br/>EW / Ridge / ENet / LightGBM<br/>purged walk-forward]
    A --> E[Risk model<br/>r = Bf + e<br/>Σ = BFBᵀ + D]
    D --> F[CVXPY optimiser<br/>wᵀμ − λ/2 wᵀΣw − C(Δw)]
    E --> F
    F --> G[Execution simulator<br/>spread, sqrt-impact,<br/>borrow, financing]
    G --> H[Ledger, NAV,<br/>attribution, VaR/ES,<br/>reconciliation]
```

## How the brief maps to the code

| Brief section | Implementation | Evidence |
|---|---|---|
| 01 Data pipeline | `data/synthetic.py`, `data/yahoo.py`, `data/pit.py`: fundamentals keyed on **publication date**, delisted names with delisting returns, monthly top-300 universe built from past data only | `tests/test_no_lookahead.py` |
| 02 Factor library | `factors.py`: 34 signals (value, momentum, quality, growth, risk/liquidity, technical). Winsorize → z-score → sector-neutralize | `reports/factor_correlation.csv` |
| 03 Alpha research | `research.py`: Pearson and Spearman IC, ICIR, t-stat, quintiles, decay at 1/5/10/21/63d, regime IC, rank autocorrelation, capacity, Fama-MacBeth incremental t-stat, net-of-cost spread | `reports/signal_report.csv`, figures |
| 04 Forecasting | `models.py`: EW vs Ridge vs Elastic Net vs LightGBM on next-21d sector-relative return. Yearly refits, **purging of overlapping labels**, validation-only hyperparameters, locked holdout | `reports/model_ic.csv`, `reports/refit_log.csv` |
| 05 Risk model | `risk_model.py`: market + 11 industries + 6 styles, WLS factor returns, EWMA F, shrunk specific risk. Bias test vs sample and Ledoit-Wolf | `reports/covariance_bias_test.csv` |
| 06 Optimiser | `optimizer.py`: gross ≤ 200%, net ≈ 0, \|w\| ≤ 2%, β ∈ [−0.05, 0.05], industry ±2%, risk budget, ADV participation, non-shortable names, borrow cost, spread and 3/2-power impact | `reports/constraint_audit.csv` |
| 07 Execution | `execution.py`, `backtest.py`: ΔQ = target − current shares, commission, half-spread, sqrt impact, borrow fees, cash financing. Immediate vs 5-day participation | `reports/trade_ledger_primary.csv.gz` |
| 08 Walk-forward | `backtest.py`: signal at close *t*, trade at close *t+1*. Daily ledger of positions, cash, fills, costs, NAV. EW-factor and unconstrained benchmarks | `reports/nav_daily.csv` |
| 09 Risk & attribution | `attribution.py`: gross/net, realised beta, VaR/ES 95/99, drawdown, days-to-liquidate. P&L split into market / industry / style / specific / costs / financing | `reports/attribution_daily.csv`, `reports/risk_report_daily.csv` |

## Acceptance criteria

| Criterion | Result |
|---|---|
| No look-ahead leakage | Scrambling all future prices leaves every signal at *t* unchanged. Fundamentals are invisible before their filing date. Training labels are purged before each test block (unit-tested) |
| Independently reconciled ledger | `reconcile.py` rebuilds positions, cash and NAV from the trade ledger with separate code: **max NAV difference 2×10⁻⁷ USD** over 13,561 trades and 17 delistings |
| Constraints verified at each rebalance | Checked on the *executed* book. 70/71 pass. The exception (Jul-2021) is a short position whose merger delisting landed on the execution day, forcing a buy-in. It is flagged automatically in the audit |
| Out-of-sample net return, Sharpe, max DD, turnover, cost sensitivity | Table above, `reports/results.json`, `reports/cost_sensitivity.csv`. Average one-way monthly turnover is 40% |
| Attribution closes | Daily components sum to the NAV change (max residual < 10⁻⁷ USD) |

![Attribution](reports/figures/attribution.png)

| | |
|---|---|
| ![Signals](reports/figures/signal_tstats.png) | ![Quintiles](reports/figures/quintile_returns.png) |
| ![Decay](reports/figures/ic_decay.png) | ![Exposures](reports/figures/style_exposures.png) |
| ![Risk](reports/figures/risk_forecast.png) | ![Costs](reports/figures/cost_sensitivity.png) |

## The synthetic ground-truth market

`data/synthetic.py` simulates 400 stocks over 2016–2024. The market has:

* Market, 11 sector and 3 style factors, with high-volatility regimes.
* IPOs during the sample and delistings: 31 mergers at a +15–35% premium and 24 failures at −30% to −60%.
* Quarterly fundamentals published 25–45 days after quarter end (10-Q) or 55–80 days (10-K).
* Size-dependent spreads and volume, plus hard-to-borrow and non-shortable names.
* Expected returns driven by four latent characteristics:

| Latent driver | Alpha loading (per 1σ, annual) | Observable through |
|---|---|---|
| value | 2% | earnings yield, book-to-market, FCF yield |
| quality | 2% | ROE, ROA, margins, accruals |
| persistent drift | 12% (half-life 1.5y) | momentum, but only noisily (corr ≈ 0.2) |
| growth | **0%** | sales and EPS growth: a deliberate decoy |

A transient price component adds short-term reversal. The resulting single-signal ICs (0.01–0.035) match published equity-anomaly magnitudes. Because the truth is known, the research stage can be graded: did it find the real drivers and reject the decoys?

## Running it

```bash
pip install -r requirements.txt
python scripts/run_all.py              # ~3-7 min; writes reports/ and figures
pytest -q                              # 13 tests: leakage, constraints, ledger, attribution
streamlit run dashboard/app.py         # interactive dashboard
python scripts/run_all.py --source yahoo --refresh   # real US large caps (internet needed)
```

All parameters (limits, costs, horizons, holdout date) live in `src/eqalpha/config.py`.

## Repository layout

```
src/eqalpha/
  config.py          every limit and cost parameter in one place
  data/              synthetic.py · yahoo.py · pit.py (point-in-time joins, universe)
  factors.py         34-signal library + cross-sectional preprocessing
  research.py        IC/ICIR/decay/quintiles/regimes/capacity/Fama-MacBeth
  models.py          purged walk-forward EW/Ridge/ENet/LightGBM
  risk_model.py      factor risk model + covariance bias test
  optimizer.py       CVXPY cost-aware constrained optimiser
  execution.py       order sizing, cost model, participation schedule
  backtest.py        daily simulator, ledger, performance
  attribution.py     P&L attribution, VaR/ES, liquidity
  reconcile.py       independent ledger reconciliation + constraint audit
scripts/run_all.py   end-to-end run
dashboard/app.py     Streamlit dashboard
tests/               pytest suite
docs/                data dictionary, walkthrough
reports/             generated results (committed so they can be read without running)
```

## Limitations (stated plainly)

* Synthetic results show the pipeline is correct. They do not show that the alpha exists in real markets. Real-data mode lacks point-in-time fundamentals and suffers survivorship bias because it uses today's large-cap list. Production use would need CRSP/Compustat or EDGAR XBRL plus a licensed membership file.
* Execution is simulated at daily closes. Intraday VWAP needs intraday data. The participation schedule approximates it with equal daily slices.
* No analyst-revision data, so earnings surprise (SUE) stands in for sentiment.
* Clarabel reports `optimal_inaccurate` on the 3/2-power impact cone. Objective values agree with a tight solve to about 10⁻⁶, and every solution is re-checked against the constraints.

## Tech stack
Python · pandas · NumPy · SciPy · scikit-learn · LightGBM · CVXPY (Clarabel) · statsmodels · Matplotlib · Plotly · Streamlit · pytest
