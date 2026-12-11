# Retail Demand Forecasting and Inventory Decisions with Reinforcement Learning

[![CI](https://github.com/Chinthaka0809/Smart-inventory-decisions-with-forecasting-and-reinforcement-learning/actions/workflows/ci.yml/badge.svg)](https://github.com/Chinthaka0809/Smart-inventory-decisions-with-forecasting-and-reinforcement-learning/actions/workflows/ci.yml)

An end-to-end data science project on **Walmart M5 sales data**: exploratory analysis, demand forecasting with LightGBM, a Power BI dashboard, and an inventory simulator for testing ordering strategies, including reinforcement learning with a **state-dependent discount factor γ(s)**.

> **Status:** Weeks 1–4 complete (EDA, forecasting, dashboard, simulator, first RL agent). Next: testing the state-dependent γ(s) idea under cash pressure.

---

## Business problem

A shop must decide **how much stock to order every day**.

- Order too little → empty shelves and lost sales.
- Order too much → stock spoils and cash is tied up.

This project asks: *can better forecasts and smarter ordering policies make a shop more profitable?*

---

## Key results so far

### Demand forecasting (one-day-ahead, last 90 days held out as test)

| Model | MAE (units/day) | RMSE (units/day) | MAE vs best baseline |
|---|---|---|---|
| **LightGBM** | **22.42** | **26.79** | **−23.1%** |
| Baseline: same day last week | 29.16 | 37.35 | — (best baseline) |
| Baseline: 7-day average | 30.14 | 38.59 | +3.4% |

- LightGBM cut the average forecast error by **23%** and the large-error measure (RMSE) by **28%** compared with the best simple baseline.
- **Most useful features:** yesterday's sales (~54% of gain), 7-day average (~12%), 7-day volatility (~10%) and **price** (~9%), so price changes clearly affect demand.
- Event and SNAP flags added little, likely because recent sales already capture their effect.

### Exploratory analysis

- Total sales **grew steadily from 2011 to 2016**.
- Sales drop to almost zero on **Christmas**, when stores are closed.
- **Foods** is the largest category; **CA_3** is the busiest store.
- **Saturday and Sunday** are the busiest days; mid-week is the quietest.

### Inventory policies: rules vs reinforcement learning (90 test days)

| Policy | Profit | vs best rule | Fill rate | Stockout days | Spoiled units |
|---|---|---|---|---|---|
| **C. Forecast target** (rule) | **$4,732** | **0.0%** | 97.1% | 11 | **542** |
| B. Fixed target (rule) | $4,726 | −0.1% | 98.2% | 4 | 609 |
| **PPO agent** (mean of 3 seeds) | $4,649 ± $60 | −1.8% | **98.3%** | **4.3** | 681 |
| A. Copy yesterday (rule) | $4,510 | −4.7% | 96.3% | 5 | 685 |

- The **forecast-based rule** gave the best profit and the least waste: 11% less stock and 11% less spoilage than the fixed-target rule.
- The **PPO agent** (Stable-Baselines3, γ = 0.99, 200k training days per seed) reached **98% of the best rule's profit**. It learned a different strategy: **fewer stockouts** (4.3 vs 11 days) but **more spoilage**.
- The 3 seeds learned different strategies (one over-ordered with a 100% fill rate), which is why results are reported as mean ± spread.
- **Insight:** well-tuned, forecast-based rules are hard to beat when conditions are stable (cash was never a constraint). RL's advantage should appear when the situation changes, which is what the next stage tests.

---

## Power BI dashboard

![Sales overview](images/dashboard_page1.png)
![Forecasting results](images/dashboard_page2.png)
![Inventory simulator](images/dashboard_page3.png)

Three pages: a **sales overview** (trend, categories, stores, weekday pattern, year filter), **forecasting results** (actual vs forecast, model comparison, feature importance, a DAX measure for the improvement %) and the **inventory simulator** (profit by policy, cumulative profit, and demand vs stock for a selected policy).

---

## Inventory simulator

A Gymnasium environment (`src/inventory_env.py`) that replays **real M5 demand** for one product:

![Simulator daily loop](images/simulator_daily_loop.png)

1. Orders arrive after a **2-day lead time**.
2. Customers buy; if the shelf is empty, the sale is **lost**.
3. **5% of leftover stock spoils** each night, and holding stock has a small cost.
4. The policy decides how much to order, **limited by available cash**.

**Daily reward = revenue − purchase cost − holding cost − lost-sale penalty.**

Three rule-based policies (`src/policies.py`) are tuned on training days and tested on the last 90 days, as the benchmark for the RL agents:

| Policy | Idea |
|---|---|
| Copy yesterday | Order what sold yesterday |
| Fixed target | Top stock up to a fixed level |
| Forecast target | Order to cover the LightGBM forecast plus safety stock |

The **PPO agent** sees the shop state (stock, orders on the way, forecast, recent sales, cash, weekday), chooses one of 13 order sizes, and is rewarded with the day's profit. It trains on random 90-day periods from the training years and is tested on the same 90 days as the rules.

---

## Research idea: state-dependent discounting γ(s)

In reinforcement learning, the discount factor γ sets how much the agent values future rewards. Usually it is fixed (e.g. 0.99).

This project tests a **business-aware γ(s)**: when cash is low, the agent should focus on short-term survival (**low γ**); when the business is healthy, it can plan further ahead (**high γ**).

**Hypothesis:** an agent with γ(s) earns more profit and has fewer cash-crisis days than agents with a fixed γ.

---

## Project structure

```
├── notebooks/
│   ├── 01_eda.ipynb               exploratory data analysis
│   ├── 02_forecasting.ipynb       baselines + LightGBM forecasting
│   ├── 03_powerbi_export.ipynb    tidy tables for Power BI
│   ├── 04_simulator.ipynb         inventory simulator + rule-based policies
│   ├── 04b_powerbi_simulator_export.ipynb   simulator tables for Power BI
│   └── 05_rl_agent.ipynb          PPO agent (3 seeds) vs the rules
├── src/
│   ├── inventory_env.py           Gymnasium inventory environment
│   └── policies.py                rule-based ordering policies
├── tests/
│   └── test_inventory_env.py      automated tests for the simulator (pytest)
├── .github/workflows/ci.yml       CI: runs tests + builds Docker image on every push
├── Dockerfile                     run the project in a container
├── images/                        dashboard screenshots
├── reports/                       weekly progress reports
├── inventory_dashboard.pbix       Power BI dashboard
└── requirements.txt
```

---

## How to run

1. **Get the data:** create a Kaggle account, accept the rules of the [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) competition, then:
   ```bash
   python -m pip install -r requirements.txt
   python -m kaggle competitions download -c m5-forecasting-accuracy -p data/raw
   ```
   Unzip the files into `data/raw/`. (The data is not included in this repository, per Kaggle's rules.)
2. **Run the notebooks in order:** `01` → `02` → `03` → `04` → `05` → `04b` (04b exports the simulator and RL results for Power BI). Trained agents are saved in `models/` (not in the repository; re-create them with notebook 05).
3. **Dashboard:** open `inventory_dashboard.pbix` in Power BI Desktop (it reads the CSV files from `data/powerbi/`).

### Run with Docker

```bash
docker build -t inventory-rl .
docker run -p 8888:8888 -v "${PWD}/data:/app/data" inventory-rl
```
Open the `http://127.0.0.1:8888/...` link printed in the terminal. The `-v` option connects your local `data/` folder to the container.

### Tests and CI

```bash
python -m pytest -v
```
The tests check the simulator's rules (sales never exceed stock, orders are limited by cash, spoilage, episode length) using small made-up data. **GitHub Actions** runs them and builds the Docker image automatically on every push.

---

## Tech stack

Python · pandas · NumPy · Matplotlib · seaborn · LightGBM · scikit-learn · Gymnasium · Stable-Baselines3 (PPO) · Power BI (DAX) · Jupyter · pytest · Docker · GitHub Actions (CI) · Git

---

## Next steps

- [x] Train an RL agent (PPO with Stable-Baselines3) on the simulator
- [ ] Add cash-pressure scenarios (low starting cash, sudden expenses)
- [ ] Compare fixed γ (0.90, 0.99) with state-dependent γ(s)
- [ ] Streamlit demo app

---

## Data source

Walmart sales data from the [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) competition on Kaggle.
