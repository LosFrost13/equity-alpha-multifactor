"""Central configuration for the equity alpha research platform.

Every numerical limit lives here so that a reviewer can audit the whole
fund specification in one place. Values follow the illustrative
configuration in the project brief (QFI Project 01).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"


@dataclass(frozen=True)
class DataConfig:
    source: str = "synthetic"          # "synthetic" or "yahoo"
    start: str = "2016-01-01"
    end: str = "2024-12-31"
    n_stocks: int = 400                # names ever listed (synthetic)
    universe_size: int = 300           # top-N by market cap at each month end
    min_price: float = 5.0
    min_adv_usd: float = 5e6
    seed: int = 7


@dataclass(frozen=True)
class ResearchConfig:
    horizon: int = 21                  # forward return horizon (trading days)
    decay_horizons: tuple = (1, 5, 10, 21, 63)
    winsor_pct: float = 0.01
    n_quantiles: int = 5


@dataclass(frozen=True)
class ModelConfig:
    first_test_year: int = 2019        # walk-forward begins (3y of history first)
    holdout_start: str = "2023-01-01"  # locked final test period
    validation_months: int = 12
    embargo_days: int = 21             # purge window = label horizon
    min_train_months: int = 24


@dataclass(frozen=True)
class PortfolioConfig:
    initial_nav: float = 100_000_000.0
    max_gross: float = 2.00
    max_abs_net: float = 0.02          # "approximately zero"
    max_weight: float = 0.02
    beta_bounds: tuple = (-0.05, 0.05)
    max_industry_net: float = 0.02
    target_vol_annual: float = 0.08
    risk_aversion: float = 1.0
    adv_participation: float = 0.10    # max trade per rebalance as share of ADV
    rebalance: str = "M"               # monthly
    # The optimiser targets tighter *internal* limits so that the executed
    # book stays inside the hard limits above after rounding, one day of
    # price drift and partial liquidity.
    internal_buffer: float = 0.75      # applied to net, beta and industry limits
    internal_gross: float = 1.95
    internal_weight: float = 0.019


@dataclass(frozen=True)
class CostConfig:
    commission_per_share: float = 0.0035
    impact_coef: float = 0.5           # sqrt-impact: eta * sigma_d * sqrt(Q/ADV)
    gc_borrow_fee: float = 0.0025      # general collateral, annual
    cash_rate: float = 0.02            # annual rate on cash balance
    short_rebate_haircut: float = 0.0025
    vwap_days: int = 5                 # participation schedule length


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    research: ResearchConfig = field(default_factory=ResearchConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    costs: CostConfig = field(default_factory=CostConfig)


SECTORS = [
    "Communication", "ConsumerDisc", "ConsumerStaples", "Energy", "Financials",
    "HealthCare", "Industrials", "InfoTech", "Materials", "RealEstate", "Utilities",
]
