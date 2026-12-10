import sys
import warnings
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from eqalpha.config import Config, DataConfig  # noqa: E402
from eqalpha.data.synthetic import generate_market  # noqa: E402
from eqalpha.pipeline import assemble  # noqa: E402


@pytest.fixture(scope="session")
def small_cfg():
    return Config(data=replace(DataConfig(), n_stocks=120, universe_size=90,
                               start="2016-01-01", end="2019-12-31", seed=11))


@pytest.fixture(scope="session")
def small_raw(small_cfg):
    return generate_market(small_cfg.data)


@pytest.fixture(scope="session")
def small_ds(small_raw, small_cfg):
    return assemble(small_raw, small_cfg)


@pytest.fixture(scope="session")
def small_rm(small_ds):
    from eqalpha.risk_model import build_risk_model
    ds = small_ds
    ud = ds.universe.reindex(ds.prices.index).ffill().fillna(False).astype(bool) & ds.prices.notna()
    return build_risk_model(ds.returns, ds.prices, ds.volume, ds.mcap, ds.mkt, ds.sectors,
                            signals_bm=ds.value_daily, universe_daily=ud)
