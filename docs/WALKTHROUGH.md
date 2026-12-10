# Walkthrough: explaining this project in an interview

**One-line pitch.** "I built a scaled-down version of how a quant equity fund like AQR runs money. Data comes in, signals are researched and validated, a model forecasts returns, a risk model and an optimizer turn the forecasts into a market-neutral portfolio, trades are simulated with realistic costs, and every dollar of P&L is reconciled and attributed."

## The story, step by step

1. **Data without cheating.** The biggest backtest error is using information you would not have had. Prices come from Yahoo Finance and fundamentals straight from SEC EDGAR filings. Each figure is the value *as first reported*, used only from the day it was *filed*. Later restatements are ignored. Quarterly numbers are rebuilt from the year-to-date figures companies report, and per-share values are split-adjusted. The universe each month is chosen from past data only. A unit test scrambles all future prices and confirms that no signal changes. One bias I could not remove for free: the stock list is today's large caps, so companies that failed or were acquired are missing (survivorship bias). That flatters results.

2. **Signal research.** 34 candidate signals in six families. For each one, the main question is whether it ranks next month's winners above losers. The measure is the information coefficient (IC): the rank correlation between signal and future return. A good equity signal has an IC of 0.02–0.05. IC is checked for persistence (ICIR, t-stat), decay over horizons, behaviour in up and down markets, turnover, capacity, and whether the signal adds anything once all the others are known (Fama-MacBeth incremental t).

3. **What the real data showed, and how I know it isn't a bug.** On US large caps over 2014–2024 almost nothing works. Only small size clears t > 2, and value signals had *negative* ICs (the "value winter"). So I also run the same code on a simulated market where I *know* the truth: value, quality and a momentum-like drift earn returns, and "growth" is a decoy. There the pipeline finds the real drivers, rejects the decoy and earns a Sharpe of 1.6. The machinery works; real large-cap alpha in this period was scarce.

4. **Forecasting.** Four models predict next month's sector-relative return: equal-weight of significant signals, Ridge, Elastic Net and LightGBM. Training is chronological with *purging*. Each label covers 21 days, so a training sample whose 21 days overlap the test period is dropped. On real data Elastic Net had the best development IC (0.013, 2014–2024). 2025–2026 was left untouched as a final exam, and there the IC turned negative (−0.08).

5. **Risk model.** Stock returns are explained by market, industry and style factors (beta, momentum, size, value, volatility, liquidity) plus a stock-specific part: Σ = BFBᵀ + D. This is far more stable than a raw 150×150 covariance matrix. A bias test checks that predicted risk matches realised risk: 0.98 on real data, against 1.00 for a perfect forecast.

6. **Optimizer.** Maximize expected return − risk penalty − trading costs, subject to the fund's limits: 200% gross, net ≈ 0, 2% per name, beta within ±0.05, industries within ±2%, and trades capped at 10% of a stock's average daily volume. Trading cost includes the square-root market-impact law: cost grows with the square root of trade size relative to volume. The optimizer runs to slightly tighter internal limits so that price moves before execution don't push the real book over the hard limits.

7. **Execution and the ledger.** Signals are computed at the close, and trades happen at the next day's close (no same-bar cheating). Every fill records commission, half-spread and impact. Shorts pay borrow fees and cash earns interest. A separate reconciliation program rebuilds NAV from the trade ledger alone and agrees to a fraction of a cent.

8. **Attribution.** Each day's P&L splits exactly into market, industry, style, stock-specific, financing, borrow and trading costs. On real data the stock-specific part was a modest +$7m. Momentum (+$6m), value (+$12m) and liquidity (+$18m) helped, size cost −$20m, and trading costs were −$13m. Without real alpha, cash interest is most of what is left.

## Likely interview questions
* *Why is your real-data Sharpe so low (0.14), and negative in the holdout?* Classic factors were weak or reversed in US large caps over this period, and 150 stocks is little breadth. I report it honestly rather than tuning until the backtest looks good, which is what a locked holdout is for. The risk controls still helped: the unconstrained version lost money with a −27% drawdown.
* *How do you know the low Sharpe isn't a bug?* The same code earns 1.6 on a simulated market with planted alpha, the ledger reconciles to the cent, every rebalance passes the constraint audit, and the attribution closes exactly.
* *How do you know there's no look-ahead?* Publication-date joins, next-day execution, purged validation, a locked holdout, and tests that scramble future data.
* *What would you do with more time or data?* Survivorship-free data (CRSP plus index-membership history), a wider universe, analyst revisions, intraday VWAP execution, turnover-aware cost-aversion tuning (cost sensitivity showed the optimizer under-penalizes costs), and Newey-West adjustments in the risk model.
