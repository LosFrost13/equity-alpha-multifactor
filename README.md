# Multifactor Market-Neutral Equity Fund

A scaled-down systematic equity long/short fund, built as a reproducible research platform rather than a single signal notebook. It covers point-in-time data, a 34-signal factor library, IC research, ML return forecasts with purged walk-forward validation, a Barra-style risk model, a transaction-cost-aware CVXPY optimizer, an execution simulator, a daily backtest with a reconciled trade ledger, and risk and return attribution.

It runs on **real data**, following the brief:
* **Universe:** the 600 largest US-listed companies that file with the SEC (foreign filers, SPACs and funds excluded). Each month the fund holds the **top 500 by market cap** that pass a liquidity filter.
* **Prices:** 10 years of daily prices from Yahoo Finance, Dec 2016 – Dec 2026.
* **Fundamentals:** taken from **SEC EDGAR filings as first reported, each used only from its filing date**.
* **Macro data:** FRED series. The 3-month T-bill sets the cash and financing rate each day, and the yield curve (10y−2y) and credit spread (Baa−10y) define macro regimes for the signal tests.

![NAV](reports/figures/nav.png)

## Headline results on real data (walk-forward, net of all costs)

$100m NAV, monthly rebalance, out-of-sample from Jan 2020. Every model and design choice was made on 2020–2024. **2025–2026 is a locked holdout** that nothing was tuned on.

| Strategy | Period | Net Sharpe | CAGR | Vol | Max DD |
|---|---|---|---|---|---|
| **Optimised (primary, equal-weight factor forecast)** | 2020–2026 | **0.26** | 5.3% | 11.5% | −22.1% |
| Optimised (primary) | Development 2020–24 | 0.30 | 5.5% | 11.9% | −14.1% |
| Optimised (primary) | **Locked holdout 2025–26** | **0.13** | 4.8% | 10.3% | −15.6% |
| Optimised, 5-day participation execution | 2020–2026 | 0.47 | 7.7% | 11.0% | −18.4% |
| Optimised, 5-day participation execution | Locked holdout 2025–26 | 0.32 | 6.8% | 10.1% | −12.8% |
| Benchmark: equal-weight factor quintile L/S* | 2020–2026 | 0.09 | 3.3% | 12.0% | −15.9% |

\*Because the chosen forecast is the equal-weight factor score, the "unconstrained model quintile" benchmark is the same portfolio here. CAGR includes interest on cash at the T-bill rate (about 0% in 2020–21, 4–5% from 2023). Sharpe is measured on returns in excess of that rate.

### What the real data says
* **No single signal is reliably significant in US large caps over 2020–2024.** None of the 34 clears |t| > 2. The strongest are small size (t = 1.7), gross profitability (1.6) and ROE (1.4). Value and low-leverage signals point the wrong way (book-to-market t = −1.3). See `reports/signal_report.csv`.
* **Machine learning did not help.** On development data Ridge and Elastic Net had *negative* out-of-sample ICs (−0.014), and LightGBM −0.005. The simple equal-weight score (IC +0.006) was chosen on development data only, as the brief requires.
* **The portfolio machinery adds the value.** Using the same weak score, the optimiser lifts the Sharpe from 0.09 (naive quintile portfolio) to 0.25, and to 0.47 with 5-day participation trading. Trading costs fall from $22.5m to $16.4m, and to $11.0m with participation. Stock-specific returns contributed +$38m. Momentum exposure cost −$12m.
* **Macro regimes matter a little.** The average signal IC was +0.006 when the yield curve was inverted and about zero otherwise. It was +0.003 when credit spreads were tight and slightly negative when they were wide (`ic_curve_*` and `ic_credit_*` columns).
* **The risk model works on real stocks.** Its covariance bias statistic is 0.99 (1.00 is perfect). A 252-day sample covariance scores 0.96 and Ledoit-Wolf shrinkage 0.95.
* **Honest bottom line:** a positive but small and statistically weak edge, which held up in the holdout (0.13; 0.32 with participation). It shows the full institutional workflow on free data, and that the controls behave correctly when the alpha is thin, which is the normal case.

The same platform run on a **simulated market with known planted signals** recovers them and earns a Sharpe of 1.62 ([pipeline validation](#pipeline-validation-on-a-simulated-market)).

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
| 01 Data pipeline | `data/real.py` + `data/sec.py`: Yahoo prices plus SEC XBRL fundamentals **as first reported, keyed on filing date**; quarterly values derived from year-to-date filings; per-share figures split-adjusted. `data/synthetic.py`: simulated market with delistings for validation. `data/pit.py`: point-in-time joins and a monthly universe built from past data only | `tests/test_no_lookahead.py` |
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
| Independently reconciled ledger | `reconcile.py` rebuilds positions, cash and NAV from the trade ledger with separate code: **max NAV difference 1.5×10⁻⁷ USD** over 17,935 real-data trades (and every benchmark) |
| Constraints verified at each rebalance | Checked on the *executed* book: **83/83 real-data rebalances pass**. In the simulated run, the one exception is a merger delisting on an execution day, which the audit flags automatically |
| Out-of-sample net return, Sharpe, max DD, turnover, cost sensitivity | Table above, `reports/results.json`, `reports/cost_sensitivity.csv`. Average one-way monthly turnover is 58% |
| Attribution closes | Daily components sum to the NAV change (max residual < 10⁻⁷ USD) |

![Attribution](reports/figures/attribution.png)

| | |
|---|---|
| ![Signals](reports/figures/signal_tstats.png) | ![Quintiles](reports/figures/quintile_returns.png) |
| ![Decay](reports/figures/ic_decay.png) | ![Exposures](reports/figures/style_exposures.png) |
| ![Risk](reports/figures/risk_forecast.png) | ![Costs](reports/figures/cost_sensitivity.png) |

## Pipeline validation on a simulated market

Real data cannot tell you whether a disappointing result is a lack of alpha or a bug. So the same code also runs on a **simulated market with a known answer** (`data/synthetic.py`):

* 400 stocks over 2016–2024, with market, sector and style factors and volatility regimes.
* IPOs and delistings: mergers at a premium and failures at −30% to −60%.
* Fundamentals published 25–80 days after quarter end, size-dependent costs, and hard-to-borrow names.
* Planted alpha in latent value (2% a year per 1σ), quality (2%) and a persistent drift that momentum picks up noisily. "Growth" is a decoy with **zero** alpha.

| Simulated run, 2019–2024 | Net Sharpe | Max DD |
|---|---|---|
| Optimised (primary, Ridge) | 1.62 (locked holdout 2023–24: 1.64) | −5.7% |
| Unconstrained model quintile L/S | 1.22 | −12.4% |
| Equal-weight factor quintile L/S | 0.96 | −6.2% |

The research stage passes the test:
* **The real drivers are found.** Every positive signal with |t| > 2 loads on a planted driver (value, quality or drift). See the `corr_true_*` columns in `reports/synthetic/signal_report.csv`.
* **The decoy is rejected.** `sales_growth` tracks the zero-alpha growth latent (correlation 0.75) and stays below the bar. `eps_growth` scrapes past only because EPS changes also carry quality and value information. Asset growth comes out significantly negative, the expected multiple-testing false positive among 34 signals, and the economic-sign rule rejects it.
* **The optimiser adds value.** It beats both naive quintile portfolios, as it does on real data.

Outputs are in [`reports/synthetic/`](reports/synthetic/) (`python scripts/run_all.py --source synthetic`).

## Running it

```bash
pip install -r requirements.txt
SEC_USER_AGENT="Your Name you@email.com" python scripts/fetch_real_data.py   # prices + SEC filings -> data/real/
python scripts/run_all.py              # real data, ~5 min; writes reports/ and figures
python scripts/run_all.py --source synthetic   # simulated validation run -> reports/synthetic/
pytest -q                              # 13 tests: leakage, constraints, ledger, attribution
streamlit run dashboard/app.py         # interactive dashboard
```

All parameters (limits, costs, horizons, holdout date) live in `src/eqalpha/config.py`.

## Repository layout

```
src/eqalpha/
  config.py          every limit and cost parameter in one place
  data/              real.py · sec.py (EDGAR XBRL) · synthetic.py · pit.py (point-in-time joins, universe)
  factors.py         34-signal library + cross-sectional preprocessing
  research.py        IC/ICIR/decay/quintiles/regimes/capacity/Fama-MacBeth
  models.py          purged walk-forward EW/Ridge/ENet/LightGBM
  risk_model.py      factor risk model + covariance bias test
  optimizer.py       CVXPY cost-aware constrained optimiser
  execution.py       order sizing, cost model, participation schedule
  backtest.py        daily simulator, ledger, performance
  attribution.py     P&L attribution, VaR/ES, liquidity
  reconcile.py       independent ledger reconciliation + constraint audit
scripts/run_all.py   end-to-end run · fetch_real_data.py  data download
dashboard/app.py     Streamlit dashboard
tests/               pytest suite
docs/                data dictionary, walkthrough
reports/             generated results (committed so they can be read without running)
```

## Limitations (stated plainly)

* **Survivorship bias.** The universe is today's large caps. Companies that were delisted, acquired or fell out of the large-cap group before 2026 are missing, which flatters results. A production study would use CRSP plus a historical index-membership file.
* **Fundamentals coverage.** Some companies changed SEC filer IDs or listed recently, so their history is short (582 of the 600 have enough data). Sectors come from SEC SIC codes, which are coarser than GICS. EBITDA uses operating income (EBIT), because D&A is not tagged uniformly. Banks lack gross-profit and revenue concepts, so those signals are neutral for them.
* **Costs.** Borrow fees use a flat general-collateral rate because stock-loan data is not public.
* Execution is simulated at daily closes. Intraday VWAP needs intraday data. The participation schedule approximates it with equal daily slices.
* No analyst-revision data, so earnings surprise (SUE) stands in for sentiment.
* Clarabel reports `optimal_inaccurate` on the 3/2-power impact cone. Objective values agree with a tight solve to about 10⁻⁶, and every solution is re-checked against the constraints.

## Tech stack
Python · pandas · NumPy · SciPy · scikit-learn · LightGBM · CVXPY (Clarabel) · statsmodels · Matplotlib · Plotly · Streamlit · pytest
