# Walkthrough: explaining this project in an interview

**One-line pitch.** "I built a scaled-down version of how a quant equity fund like AQR runs money. Data comes in, signals are researched and validated, a model forecasts returns, a risk model and an optimizer turn the forecasts into a market-neutral portfolio, trades are simulated with realistic costs, and every dollar of P&L is reconciled and attributed."

## The story, step by step

1. **Data without cheating.** The biggest backtest error is using information you would not have had. Earnings are only used from the day they were *filed* (10-Q 25–45 days after quarter end, 10-K later). The universe each month is chosen from past data only. Companies that went bust or were acquired stay in the data, with their final return. Dropping them would make the past look better than it was (survivorship bias). A unit test scrambles all future prices and confirms that no signal changes.

2. **Signal research.** 34 candidate signals in six families. For each one, the main question is whether it ranks next month's winners above losers. The measure is the information coefficient (IC): the rank correlation between signal and future return. A good equity signal has an IC of 0.02–0.05. IC is checked for persistence (ICIR, t-stat), decay over horizons, behaviour in up and down markets, turnover, capacity, and whether the signal adds anything once all the others are known (Fama-MacBeth incremental t).

3. **Why synthetic data?** Point-in-time fundamentals cost money, so I built a market where I *know* the truth: value, quality and a momentum-like drift earn returns, and "growth" is a decoy that earns nothing. That turns the research stage into an exam. It found the real drivers and correctly flagged signals that looked significant by chance among 34 tests (industry momentum, asset growth).

4. **Forecasting.** Four models predict next month's sector-relative return: equal-weight of significant signals, Ridge, Elastic Net and LightGBM. Training is chronological with *purging*. Each label covers 21 days, so a training sample whose 21 days overlap the test period is dropped. Ridge won on 2019–2022, and 2023–2024 was left untouched as a final exam.

5. **Risk model.** Stock returns are explained by market, industry and style factors (beta, momentum, size, value, volatility, liquidity) plus a stock-specific part: Σ = BFBᵀ + D. This is far more stable than a raw 300×300 covariance matrix. A bias test checks that predicted risk matches realised risk (bias statistic ≈ 1.0).

6. **Optimizer.** Maximize expected return − risk penalty − trading costs, subject to the fund's limits: 200% gross, net ≈ 0, 2% per name, beta within ±0.05, industries within ±2%, and trades capped at 10% of a stock's average daily volume. Trading cost includes the square-root market-impact law: cost grows with the square root of trade size relative to volume. The optimizer runs to slightly tighter internal limits so that price moves before execution don't push the real book over the hard limits.

7. **Execution and the ledger.** Signals are computed at the close, and trades happen at the next day's close (no same-bar cheating). Every fill records commission, half-spread and impact. Shorts pay borrow fees and cash earns interest. A separate reconciliation program rebuilds NAV from the trade ledger alone and agrees to a fraction of a cent.

8. **Attribution.** Each day's P&L splits exactly into market, industry, style, stock-specific, financing, borrow and trading costs. For this strategy most of the profit is stock-specific plus momentum and value exposure, which is what you want from a stock-selection fund.

## Likely interview questions
* *Why is your Sharpe so high?* The synthetic market has alpha planted in it, so the backtest checks the machinery rather than claiming real-world alpha. Real anomalies have weaker, decaying ICs, and live Sharpe ratios of 0.5–1.0 are typical.
* *How do you know there's no look-ahead?* Publication-date joins, next-day execution, purged validation, a locked holdout, and tests that scramble future data.
* *What would you do with more time or data?* Real point-in-time data (Compustat/CRSP), analyst revisions, intraday VWAP execution, turnover-aware cost-aversion tuning (cost sensitivity showed the optimizer under-penalizes costs), and Newey-West adjustments in the risk model.
