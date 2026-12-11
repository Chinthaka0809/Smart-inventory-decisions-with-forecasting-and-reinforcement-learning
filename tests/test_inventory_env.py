"""
Automated tests for the inventory simulator (src/inventory_env.py).

They use small made-up data, so they run in seconds and need no Kaggle download.
GitHub Actions runs them automatically on every push.
Run them yourself with:  python -m pytest
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_env import InventoryEnv  # noqa: E402


@pytest.fixture
def data():
    """30 days of steady demand: 10 units a day at $2.00."""
    n = 30
    return pd.DataFrame({
        "date": pd.date_range("2016-01-01", periods=n),
        "units": [10] * n,
        "sell_price": [2.0] * n,
        "forecast": [10.0] * n,
        "mean_7": [10.0] * n,
        "std_7": [1.0] * n,
        "wday": [i % 7 for i in range(n)],
    })


def make_env(data, **kwargs):
    settings = dict(episode_days=10, random_start=False, spoil_rate=0.0)
    settings.update(kwargs)
    env = InventoryEnv(data, **settings)
    env.reset(seed=0)
    return env


def test_reset_gives_valid_observation(data):
    env = InventoryEnv(data, episode_days=10, random_start=False)
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    assert env.observation_space.contains(obs)


def test_episode_ends_after_episode_days(data):
    env = make_env(data, episode_days=10)
    steps, done = 0, False
    while not done:
        _, _, terminated, truncated, _ = env.step(env.qty_to_action(10))
        done = terminated or truncated
        steps += 1
    assert steps == 10


def test_sales_never_exceed_demand_or_stock(data):
    env = make_env(data)
    for _ in range(10):
        env.step(env.qty_to_action(10))
    log = pd.DataFrame(env.log)
    assert (log["sold"] <= log["demand"]).all()
    assert (log["sold"] + log["lost"] == log["demand"]).all()
    assert (log["stock_end"] >= 0).all()


def test_ordering_nothing_leads_to_lost_sales(data):
    env = make_env(data)
    for _ in range(10):
        env.step(0)  # action 0 = order nothing
    assert sum(row["lost"] for row in env.log) > 0


def test_orders_are_limited_by_cash(data):
    env = make_env(data)
    env.cash = 0.0  # broke: cannot pay for anything new
    env.step(env.action_space.n - 1)  # try to place the biggest order
    last = env.log[-1]
    assert last["order"] <= last["wanted"]
    assert last["cash"] >= 0


def test_spoilage_removes_leftover_stock(data):
    env = make_env(data, spoil_rate=0.5)
    env.stock = 100
    env.step(0)
    assert env.log[-1]["spoiled"] > 0


def test_qty_to_action_picks_nearest_level(data):
    env = make_env(data)
    for qty in [0, 7, 10, 23]:
        chosen = env.order_qty[env.qty_to_action(qty)]
        assert abs(chosen - qty) == np.abs(env.order_qty - qty).min()


def test_summary_has_sensible_values(data):
    env = make_env(data)
    for _ in range(10):
        env.step(env.qty_to_action(10))
    s = env.summary()
    assert 0 <= s["fill_rate_%"] <= 100
    assert s["stockout_days"] >= 0
    assert set(s) >= {"total_profit", "fill_rate_%", "stockout_days", "spoiled_units", "cash_crisis_days"}
