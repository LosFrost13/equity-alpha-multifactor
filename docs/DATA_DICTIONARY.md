# Data dictionary

## Raw inputs (`data/raw/*.pkl`, produced by `eqalpha.data.load_data`)

| Table | Shape / key | Field | Description |
|---|---|---|---|
| `prices` | date × ticker | close | Total-return close price (USD). NaN before listing and from the delisting date on |
| `volume` | date × ticker | shares | Daily share volume |
| `meta` | ticker | sector | One of 11 GICS-style sectors |
| | | shares_out | Shares outstanding: from SEC cover pages (dei), split-adjusted and known from the filing date (real); constant (synthetic) |
| | | list_date / delist_date | First trading day / delisting day (NaT = still listed) |
| | | delist_type, delist_return | `merger` (+15–35%) or `failure` (−30 to −60%); return booked on the delisting day |
| | | borrow_fee, shortable | Annual stock-loan fee; False = cannot be shorted |
| `fundamentals` | (ticker, period_end) | form | `10-Q` or `10-K` |
| | | report_date | **Publication date. The only date used for point-in-time joins** |
| | | eps, bvps, sales_ps, ebitda_ps, gross_profit_ps, cfo_ps, capex_ps, assets_ps, net_debt_ps | Per-share quarterly values |
| `truth` (synthetic only) | date × ticker | value, quality, growth, drift | Latent drivers, used only to grade the research stage, never as model inputs |

## Derived point-in-time fields (`data/pit.py`)

| Field | Definition |
|---|---|
| eps_ttm, sales_ttm, ebitda_ttm, gp_ttm, cfo_ttm | Sum of the last 4 quarters, known from the latest report date |
| fcf_ttm | cfo_ttm − 4-quarter capex |
| sales_growth | sales_ttm / sales_ttm 4 quarters earlier − 1 |
| eps_growth | (EPS − EPS same quarter last year) / \|BVPS\| |
| sue | (EPS − EPS same quarter last year) / std of that change over 8 quarters |
| roe_std | 8-quarter std of TTM ROE |
| asset_growth | assets_ps / assets_ps 4 quarters earlier − 1 |
| universe | Month-end top 300 by market cap among names with price ≥ $5, 63-day ADV ≥ $5m and ≥ 252 days of history |
| returns | Daily simple returns, with the delisting return on the delisting day |
| fwd_h | Compound return from close *t* to close *t+h*. Cash after delisting |
| target | 21-day forward return minus its sector mean (model label) |

## Signals (`factors.py`), all oriented so that higher = long

| Family | Signals |
|---|---|
| Value | earnings_yield, book_to_market, ebitda_ev, fcf_yield, sales_yield |
| Momentum | mom_12_1, mom_6_1, mom_3m, high_52w, industry_mom |
| Quality | roe, roa, gross_profitability, low_accruals, ebitda_margin, low_leverage, roe_stability |
| Growth | sales_growth, eps_growth, low_asset_growth, earnings_surprise |
| Risk / liquidity | low_beta, low_vol, low_idio_vol, low_turnover, amihud_illiq, low_max_ret, small_size |
| Technical | reversal_5d, reversal_21d, ma_dev_50, ma_dev_200, rsi_oversold, volume_trend |

Preprocessing per rebalance date, within the universe: winsorize at 1%/99% → z-score → subtract the sector mean (except `industry_mom`) → re-z-score → missing = 0.

## Output files (`reports/`)

| File | Content |
|---|---|
| results.json | Headline metrics, reconciliation, audit pass rate |
| signal_report.csv | Per-signal IC statistics, decay, regimes, capacity, incremental t, ground-truth correlations |
| model_ic.csv / refit_log.csv | Out-of-sample IC per model and period / every yearly refit (window, hyperparameters, selected signals, coefficients) |
| nav_daily.csv | Daily NAV for every strategy variant |
| trade_ledger_primary.csv.gz | Every fill: date, ticker, shares, price, notional, commission, spread, impact, kind |
| rebalances_primary.csv | Optimizer status and ex-ante constraint values per rebalance |
| constraint_audit.csv | Constraints re-measured on the executed book |
| attribution_daily.csv | Daily P&L components |
| risk_report_daily.csv | Leverage, beta, VaR, ES, drawdown, liquidity |
| covariance_bias_test.csv | Sample vs Ledoit-Wolf vs factor-model risk forecasts |
| cost_sensitivity.csv | Performance at 0×, 0.5×, 1×, 2× and 3× transaction costs |
