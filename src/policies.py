"""
The simple ordering rules from notebook 04, kept here so other notebooks can reuse them.

Each rule looks at the shop (env) and returns an action: the index of an allowed order size.
"""
import numpy as np


def position(env):
    """Units on the shelf + units already on the way."""
    return env.stock + sum(env.pipeline)


def rule_copy_yesterday(env, setting=None):
    """A. Order what customers bought yesterday."""
    row = env.data.iloc[env.t]
    return env.qty_to_action(row["lag_1"])


def rule_fixed_target(env, k=1.2):
    """B. Fill the position up to k times the average need over the lead time."""
    target = k * env.mean_demand * (env.L + 1)
    return env.qty_to_action(max(0, target - position(env)))


def rule_forecast_target(env, z=1.0):
    """C. Fill up to forecast x (lead time + 1) plus z standard deviations of safety stock."""
    row = env.data.iloc[env.t]
    need = row["forecast"] * (env.L + 1)
    safety = z * row["std_7"] * np.sqrt(env.L + 1)
    return env.qty_to_action(max(0, need + safety - position(env)))


RULES = {
    "A. Copy yesterday": rule_copy_yesterday,
    "B. Fixed target": rule_fixed_target,
    "C. Forecast target": rule_forecast_target,
}


def run_policy(env, choose_action):
    """Run one full episode. choose_action(env, obs) -> action."""
    obs, _ = env.reset(seed=0)
    done = False
    while not done:
        obs, _, terminated, truncated, _ = env.step(choose_action(env, obs))
        done = terminated or truncated
    return env
