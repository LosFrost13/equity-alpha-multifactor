# Multifactor Market-Neutral Equity Fund

A scaled-down systematic equity long/short fund, built as a reproducible research platform rather than a single signal notebook. It covers point-in-time data, a 34-signal factor library, IC research, ML return forecasts with purged walk-forward validation, a Barra-style risk model, a transaction-cost-aware CVXPY optimizer, an execution simulator, a daily backtest with a reconciled trade ledger, and risk and return attribution.

It runs on **real data**: daily prices for 185 large US stocks from Yahoo Finance (2010 – Dec 2026), and company fundamentals taken from **SEC EDGAR filings as first reported, each used only from its filing date**.

![NAV](reports/figures/nav.png)

## Headline results on real data (walk-forward, net of all costs)

$100m NAV, top-150 stocks by market cap, monthly rebalance, 2014 – Dec 2026. Every model and design choice was made on 2014–2024. **2025–2026 is a locked holdout** that nothing was tuned on.

| Strategy | Period | Net Sharpe | CAGR | Vol | Max DD |
|---|---|---|---|---|---|
| **Optimised (primary, Elastic Net forecast)** | 2014–2026 | **0.14** | 2.7% | 5.7% | −19.3% |
| Optimised (primary) | Development 2014–24 | 0.34 | 3.7% | 5.3% | −8.8% |
| Optimised (primary) | **Locked holdout 2025–26** | **−0.66** | −3.2% | 7.5% | −18.9% |
| Optimised, 5-day participation execution | 2014–2026 | 0.23 | 3.2% | 5.6% | −19.2% |
| Benchmark: equal-weight factor quintile L/S | 2014–2026 | −0.14 | 0.5% | 8.0% | −38.4% |
| Benchmark: unconstrained model quintile L/S | 2014–2026 | −0.06 | 0.6% | 11.9% | −27.2% |

CAGR includes about 2% a year of interest on cash. Sharpe is measured on returns in excess of that rate.

### What the real data says
* **Classic factors were weak or wrong-way in US large caps over 2014–2024.** Only one of 34 signals clears |t| > 2: small size, i.e. smaller large caps did better. Every value signal had a *negative* IC (earnings yield −0.019, book-to-market −0.017). That is the well-documented "value winter" of the growth-led decade. Momentum and most quality signals were close to zero. See `reports/signal_report.csv`.
* **Machine learning could not manufacture alpha that was not there.** The forecast models' out-of-sample ICs were 0.003–0.013 in development (t ≈ 1). In the 2025–26 holdout they turned negative (Elastic Net −0.08). LightGBM was no better than a linear model.
* **The risk and portfolio machinery is what kept the fund alive.** With the same weak forecasts, the optimiser's risk controls and cost-aware trading took the Sharpe from −0.06 (unconstrained) to +0.14, and cut the drawdown from −27% to −19%. Trading costs fell from $37m to $13m. Spreading orders over 5 days saved another $4m.
* **The risk model works on real stocks.** The covariance bias statistic is 0.98 (1.00 is perfect), better than a 252-day sample covariance (0.97) and Ledoit-Wolf shrinkage (0.96).
* **Honest bottom line:** on free data this is not a strategy to run money on. It shows the full institutional workflow, and that the controls behave correctly when the alpha is weak, which is the normal case.

The same platform run on a **simulated market with known planted signals** recovers them and earns a Sharpe of 1.62 ([pipeline validation](#pipeline-validation-on-a-simulated-market)). The machinery works; real large-cap alpha over this period was simply scarce.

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
| Independently reconciled ledger | `reconcile.py` rebuilds positions, cash and NAV from the trade ledger with separate code: **max NAV difference 6×10⁻⁸ USD** over 21,642 real-data trades |
| Constraints verified at each rebalance | Checked on the *executed* book: **155/155 real-data rebalances pass**. In the simulated run, the one exception is a merger delisting on an execution day, which the audit flags automatically |
| Out-of-sample net return, Sharpe, max DD, turnover, cost sensitivity | Table above, `reports/results.json`, `reports/cost_sensitivity.csv`. Average one-way monthly turnover is 34% |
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

* **Survivorship bias.** The universe is today's large caps. Companies that were delisted, acquired or fell out of the large-cap group before 2026 are missing, which flatters results (and five of the original tickers had no Yahoo history at all). A production study would use CRSP plus a historical index-membership file.
* **Fundamentals coverage.** SEC XBRL starts around 2009–2011, and a few companies changed filer IDs, so their history is short. EBITDA uses operating income (EBIT), because D&A is not tagged uniformly. Banks lack gross-profit and revenue concepts, so those signals are neutral for them.
* **Costs.** Borrow fees use a flat general-collateral rate because stock-loan data is not public.
* **Small sample.** A 150-stock universe gives less breadth than a real fund's 1,000–3,000 names.
* Execution is simulated at daily closes. Intraday VWAP needs intraday data. The participation schedule approximates it with equal daily slices.
* No analyst-revision data, so earnings surprise (SUE) stands in for sentiment.
* Clarabel reports `optimal_inaccurate` on the 3/2-power impact cone. Objective values agree with a tight solve to about 10⁻⁶, and every solution is re-checked against the constraints.

## Tech stack
Python · pandas · NumPy · SciPy · scikit-learn · LightGBM · CVXPY (Clarabel) · statsmodels · Matplotlib · Plotly · Streamlit · pytest
