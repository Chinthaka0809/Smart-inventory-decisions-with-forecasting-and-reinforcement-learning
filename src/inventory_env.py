"""
A simple inventory simulator for ONE product in ONE store.

Every day:
  1. Orders placed LEAD_TIME days ago arrive.
  2. Customers buy (real M5 demand). If stock runs out, the extra demand is lost.
  3. Some stock left on the shelf spoils (food goes off) and we pay a small holding cost
     for every unit that stays.
  4. We decide how much to order (the action). We pay for it now, it arrives later.
     We cannot spend more cash than we have.

Reward = today's profit = revenue - purchase cost - holding cost - stockout penalty.

It follows the Gymnasium interface, so RL libraries (Stable-Baselines3) can use it in Week 4.
"""
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces


class InventoryEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, data: pd.DataFrame, episode_days=90, lead_time=2,
                 margin=0.30, holding_rate=0.002, stockout_penalty_rate=0.10, spoil_rate=0.05,
                 start_cash_days=7, order_levels=np.linspace(0, 3, 13),
                 random_start=True, seed=None):
        """
        data: one row per day, columns: units (real demand), sell_price, forecast, mean_7, std_7, wday
        episode_days: how many days one run of the shop lasts
        lead_time: days between ordering and receiving stock
        margin: profit share of the selling price (unit cost = price * (1 - margin))
        holding_rate: cost per unit per day of keeping stock, as a share of price
        stockout_penalty_rate: extra cost per unit of lost sale (unhappy customers), share of price
        spoil_rate: share of the stock left on the shelf that spoils each night (already paid for, so it is lost money)
        start_cash_days: starting cash = this many days of average purchase cost
        order_levels: allowed order sizes, as multiples of average daily demand
        random_start: True = each episode starts on a random day (for training)
        """
        super().__init__()
        self.data = data.reset_index(drop=True)
        self.T, self.L = episode_days, lead_time
        self.margin, self.h_rate, self.p_rate, self.spoil_rate = margin, holding_rate, stockout_penalty_rate, spoil_rate
        self.random_start = random_start
        self.mean_demand = float(self.data["units"].mean())
        self.order_qty = np.round(order_levels * self.mean_demand).astype(int)
        avg_cost = float(self.data["sell_price"].mean()) * (1 - margin)
        self.start_cash = start_cash_days * self.mean_demand * avg_cost
        self.crisis_level = 2 * self.mean_demand * avg_cost   # "cash crisis" below 2 days of purchases

        self.action_space = spaces.Discrete(len(self.order_qty))
        # observation: stock, pipeline (L values), forecast, mean_7, std_7, cash, weekday sin, weekday cos
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(7 + self.L,), dtype=np.float32)
        self.rng = np.random.default_rng(seed)

    # ---------- helpers ----------
    def qty_to_action(self, qty):
        """Nearest allowed order level for a wanted quantity (used by the simple rules)."""
        return int(np.abs(self.order_qty - qty).argmin())

    def _obs(self):
        r = self.data.iloc[min(self.t, len(self.data) - 1)]
        m = self.mean_demand
        angle = 2 * np.pi * r["wday"] / 7
        return np.array([self.stock / m, *(np.array(self.pipeline) / m),
                         r["forecast"] / m, r["mean_7"] / m, r["std_7"] / m,
                         self.cash / self.start_cash, np.sin(angle), np.cos(angle)], dtype=np.float32)

    # ---------- Gymnasium API ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        last_start = len(self.data) - self.T
        self.start = int(self.rng.integers(0, last_start + 1)) if self.random_start else 0
        self.t = self.start
        self.stock = int(round(self.mean_demand * (self.L + 1)))
        self.pipeline = [int(round(self.mean_demand))] * self.L   # orders on the way
        self.cash = self.start_cash
        self.log = []
        return self._obs(), {}

    def step(self, action):
        r = self.data.iloc[self.t]
        price = float(r["sell_price"])
        cost = price * (1 - self.margin)

        # 1. delivery arrives
        self.stock += self.pipeline.pop(0)

        # 2. customers buy
        demand = int(r["units"])
        sold = min(self.stock, demand)
        lost = demand - sold
        self.stock -= sold

        # 3. some leftover stock spoils, the rest costs a little to keep
        spoiled = int(round(self.stock * self.spoil_rate))
        self.stock -= spoiled
        revenue = sold * price
        holding = self.stock * price * self.h_rate
        penalty = lost * price * self.p_rate

        # 4. place today's order (limited by cash)
        wanted = int(self.order_qty[action])
        cash_after_sales = self.cash + revenue - holding
        affordable = int(max(cash_after_sales, 0) // cost)
        order = min(wanted, affordable)
        purchase = order * cost
        self.pipeline.append(order)
        self.cash = cash_after_sales - purchase

        reward = revenue - purchase - holding - penalty
        self.log.append(dict(date=r.get("date"), demand=demand, sold=sold, lost=lost, spoiled=spoiled,
                             stock_end=self.stock, order=order, wanted=wanted,
                             cash=self.cash, profit=reward,
                             revenue=revenue, purchase=purchase, holding=holding, penalty=penalty))

        self.t += 1
        done = self.t >= self.start + self.T
        # the shop does not close at the end of the period: report it as "time is up"
        # (truncated), so RL agents keep valuing the stock they leave for the future
        return self._obs(), float(reward), False, done, {}

    # ---------- results ----------
    def summary(self):
        lg = pd.DataFrame(self.log)
        # value the stock left at the end (on shelf + on the way) at cost, so ordering
        # a lot at the end is not punished unfairly and ordering nothing is not rewarded
        end_cost = float(self.data.iloc[self.t - 1]["sell_price"]) * (1 - self.margin)
        leftover_value = (self.stock + sum(self.pipeline)) * end_cost
        return {
            "total_profit": lg["profit"].sum() + leftover_value,
            "fill_rate_%": 100 * lg["sold"].sum() / max(lg["demand"].sum(), 1),
            "stockout_days": int((lg["lost"] > 0).sum()),
            "spoiled_units": int(lg["spoiled"].sum()),
            "avg_stock_units": lg["stock_end"].mean(),
            "cash_crisis_days": int((lg["cash"] < self.crisis_level).sum()),
        }
