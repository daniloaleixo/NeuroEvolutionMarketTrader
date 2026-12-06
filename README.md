<div align="center">

# 🧬 NeuroEvolution Market Trader

### Trading EUR/USD with neural networks that were *evolved*, not trained.

A genetic algorithm breeds a population of 256 neural networks for 100 generations.<br/>
Its inputs are price action, technical indicators and the signal of a pretrained CNN buy/sell classifier.

<br/>

![Python](https://img.shields.io/badge/Python-3.7-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-1.15-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-2.2.4-D00000?style=for-the-badge&logo=keras&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-API-000000?style=for-the-badge&logo=flask&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Status](https://img.shields.io/badge/status-research-8A2BE2?style=for-the-badge)
[![License: MIT](https://img.shields.io/badge/license-MIT-22C55E?style=for-the-badge)](LICENSE)
[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20me%20a%20coffee-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=black)](https://buymeacoffee.com/daniloaleixo)

<br/>

**[How it works](#-how-it-works)** ·
**[Results](#-results)** ·
**[Quickstart](#-quickstart)** ·
**[API](#-prediction-api)** ·
**[Docs](#-deep-dives)** ·
**[The journey](#-the-journey)**

</div>

---

## ✨ At a glance

<table>
<tr>
<td align="center"><h2>+14.17%</h2>mean backtest return<br/><sub>2016 · 2017 · 2018</sub></td>
<td align="center"><h2>+12.26 pts</h2>mean margin over<br/>buy &amp; hold</td>
<td align="center"><h2>~80%</h2>winning trades</td>
<td align="center"><h2>&lt; 3.6%</h2>max drawdown<br/>in every test year</td>
</tr>
</table>

> [!WARNING]
> These are **historical backtests run with zero commission and zero spread** (`"commission": 0` in the config). With 3,000 to 8,000 trades a year, real trading costs would change these numbers a lot. This is a research project and **not financial advice**.

---

## 🧠 How it works

Most trading bots are trained by backpropagation. This one uses **neuroevolution**: the network weights are searched by a genetic algorithm, and every candidate network is scored on how much money it makes in a simulated market.

```mermaid
flowchart LR
    A[("📈 EUR/USD<br/>OHLC candles")] --> B["📐 Technical analysis<br/>RSI · MACD hist<br/>intervals 3/5/9/14"]
    A --> C["🔍 Pretrained CNN<br/>buy / sell / hold classifier<br/>15×15 window"]
    A --> D["〰️ Detrended<br/>Open · High · Low · Close"]
    B --> E(("state<br/>vector"))
    C --> E
    D --> E
    E --> F["🧬 Evolved MLP<br/>16 → 32 → 64 → 32 → 16"]
    F --> G{{"💤 Hold · 🟢 Buy · 🔴 Sell"}}
```

### The evolution loop

```mermaid
flowchart LR
    P["🐣 Population<br/>256 networks"] --> E["🏦 Evaluate<br/>trade 10 episodes<br/>in the market env"]
    E --> S["🏆 Select<br/>top 30% survive"]
    S --> C["💞 Crossover<br/>80% two parents<br/>10% one parent"]
    C --> M["🎲 Mutate<br/>σ² = 0.005"]
    M --> P
```

Each network trades in a Gym-style market environment. The fitness function (`SimpleProfit`) rewards profit over a 10-step window and gives a −100 penalty for losing all the cash. After 100 generations, the best genome is saved to `saved_models/DeepNeuro_Gen_best_100.pkl`.

---

## 📊 Results

**Agent v3.0141** · OHLC + CNN classifier (B/S, w10, 15×15) + RSI & MACD · trained on EUR/USD 30M candles from 2004 to 2015

| Test year | Candles | Agent return | Buy &amp; hold | Win rate | Max drawdown | Trades |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **2016** | 15M | 🟢 **+24.87%** | −3.14% | 81.4% | 2.58% | 7,860 |
| **2017** | 30M | 🟢 **+8.60%** | +13.86% | 80.5% | 3.55% | 3,160 |
| **2018** | 30M | 🟢 **+9.05%** | −5.01% | 79.0% | 2.72% | 3,318 |

The agent made money in all three test years. It beat buy &amp; hold when the market fell (2016 and 2018) and **lagged it in the 2017 uptrend**.

### Training: fitness across 100 generations

<table>
<tr>
<td align="center"><img src="images/fitness-max.png" alt="Max fitness per generation"/><br/><sub><b>Max</b> fitness per generation</sub></td>
<td align="center"><img src="images/fitness-mean.png" alt="Mean fitness per generation"/><br/><sub><b>Mean</b> fitness per generation</sub></td>
</tr>
</table>

### Backtesting on data the agent never saw

<table>
<tr>
<td align="center"><img src="images/backtest-2016-15m.png" alt="Backtest 2016, 15-minute candles"/><br/><sub><b>2016</b> · 15M candles</sub></td>
<td align="center"><img src="images/backtest-2017-30m.png" alt="Backtest 2017, 30-minute candles"/><br/><sub><b>2017</b> · 30M candles</sub></td>
<td align="center"><img src="images/backtest-2018-30m.png" alt="Backtest 2018, 30-minute candles"/><br/><sub><b>2018</b> · 30M candles</sub></td>
</tr>
</table>

<details>
<summary><b>📋 Full run info for v3.0141 (hyperparameters and raw metrics)</b></summary>

#### Hyperparameters

| Parameter | Value |
|---|---|
| layers | 16, 32, 64, 32, 16 |
| population_size | 256 |
| generations | 100 |
| episodes | 10 |
| mutation_variance | 0.005 |
| survival_ratio | 0.3 |
| both_parent_percentage | 0.8 |
| one_parent_percentage | 0.1 |
| reward_function | SimpleProfit |
| initial_cash | 5.0 |
| profit_window_size | 10 |
| lost_all_cash_penalty | −1e2 |
| large_holdings_penalty / inaction_penalty | 0 / 0 |

#### Training after 100 generations

| Metric | Value |
|---|---|
| Max reward | 2.508929 |
| Mean reward | 0.963821 |
| Std reward | 1.400484 |
| Best profit (env 10k–50k) | 37.23 |
| Mean profit of the best genome (env 10k–50k) | 14.35 |

#### Backtest metrics

| Metric | 2016 · 15M | 2017 · 30M | 2018 · 30M |
|---|---:|---:|---:|
| Return [%] | 24.87 | 8.60 | 9.05 |
| Buy &amp; hold return [%] | −3.14 | 13.86 | −5.01 |
| Max drawdown [%] | 2.58 | 3.55 | 2.72 |
| Avg drawdown [%] | 0.64 | 0.75 | 0.12 |
| Trades | 7,860 | 3,160 | 3,318 |
| Win rate [%] | 81.40 | 80.54 | 78.99 |
| Best trade [%] | 0.124 | 0.024 | 0.025 |
| Worst trade [%] | −0.083 | −0.044 | −0.039 |
| SQN | 4.67 | 2.20 | 2.31 |

Sharpe and Sortino are left out: the backtest run reported Sharpe 0.0 with negative Sortino values, which doesn't fit the returns above, so those analyzer outputs are not reliable.

</details>

---

## 🚀 Quickstart

The stack is pinned to its 2020 versions (TensorFlow 1.15, Keras 2.2.4, TA-Lib 0.4), so **Docker is the recommended way to run it**. To run it without Docker, use Python 3.7, install the [TA-Lib C library](https://ta-lib.org), then run `pip install -r requirements.txt`.

**1. Research notebooks (JupyterLab)**

```bash
docker build -t my-notebook -f docker/Dockerfile .
docker run --rm -p 8888:8888 -p 6006:6006 \
  -e JUPYTER_ENABLE_LAB=yes -v "$PWD":/home/jovyan/work my-notebook
```

| Notebook | What it does |
|---|---|
| `CNN_buy_sell_classifier.ipynb` | Trains the CNN buy/sell/hold classifier |
| `Stock_trading_v3.0141.ipynb` | Evolves the trading agent with the GA |
| `Backtesting_rl_model_v3.0141.ipynb` | Backtests the best genome with Backtrader |

**2. Watch the evolution in TensorBoard (optional)**

```bash
docker exec -it <container_id> /bin/bash
tensorboard --logdir work/GA/tensorboard_Market_v3.0141/
```

**3. Serve the trained agent**

```bash
./run_server.sh   # builds docker/server/Dockerfile and serves on :5000
```

---

## 🔌 Prediction API

Send at least **347 candles** and get the agent's next action back:

```bash
curl -X POST http://localhost:5000/action/EURUSD \
  -H "Content-Type: application/json" \
  -d '{"Open": [...], "High": [...], "Low": [...], "Close": [...]}'
```

```json
{ "action": "1" }
```

`0` = hold · `1` = buy · `2` = sell. Only `EURUSD` is supported. See [docs/deployment.md](docs/deployment.md) for the details.

---

## 🗂️ Project layout

```text
NeuroEvolutionMarketTrader/
├── GA/                  🧬 Genetic algorithm: population, crossover, mutation, parallel evaluation
├── core/                🏦 Market environments (v0–v2), reward functions, technical analysis, agent
├── cnn_prediction/      🔍 CNN buy/sell classifier: data loaders and models
├── backtesting/         📉 Backtrader strategy and helpers
├── saved_models/        💾 Best evolved genome (.pkl) and CNN weights (.h5)
├── data/duka/           📈 Dukascopy EUR/USD and USD/JPY candles, 2004–2018
├── docker/              🐳 Notebook image and API server image
├── docs/                📚 In-depth documentation
├── app.py               🔌 Flask prediction API
└── config-*.json        ⚙️ Experiment configuration
```

---

## 📚 Deep dives

The [`docs/`](docs) folder explains every part of the system in depth:

| | Topic | |
|:---:|---|---|
| 👋 | [Introduction](docs/introduction.md) | The story, the strategy and an honest assessment. **Start here** |
| 🧬 | [Genetic algorithm](docs/genetic-algorithm.md) | Selection, crossover, mutation and fitness |
| 🏦 | [Market environment](docs/market-environment.md) | How trades, positions and cash are simulated |
| 🎯 | [Reward functions](docs/reward-functions.md) | `SimpleProfit`, `PercentChange`, `RiskAdjustedReturns` |
| 📐 | [Technical analysis](docs/technical-analysis.md) | RSI, MACD and the multi-interval features |
| 🔍 | [CNN classifier](docs/cnn-classifier.md) | The buy/sell/hold model feeding the agent |
| 🏋️ | [Training pipeline](docs/training-pipeline.md) | From raw candles to an evolved genome |
| 📉 | [Backtesting](docs/backtesting.md) | How the results above were produced |
| ⚙️ | [Configuration](docs/configuration.md) | Every key in the JSON config |
| 🐳 | [Flask API &amp; deployment](docs/deployment.md) | Serving the agent |

---

## 🛤️ The journey

Getting to this agent took many experiments with deep learning architectures and technical analysis parameters.

```mermaid
timeline
    title From game-playing RL to evolved traders
    Foundations : Build a realistic market environment first
    Deep RL     : A3C and DQN agents, borrowed from Atari research
    Signals     : CNN classifier learns buy / sell / hold patterns
    Evolution   : Neuroevolution replaces gradient descent
    v3.0141     : OHLC + RSI/MACD + CNN signal → best agent so far
```

---

## 🗺️ Roadmap

- [x] Prediction API
- [ ] Training API
- [ ] WebSocket streaming in the API
- [ ] Front end to visualize training live
- [ ] Backtests that include spread and commission

---

<div align="center">

### ☕ Support the project

This project is free and open source, and it will stay that way.<br/>
If it taught you something or saved you some time, a coffee keeps the experiments going.

<a href="https://buymeacoffee.com/daniloaleixo" target="_blank"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee" height="50"/></a>

<sub>Released under the <a href="LICENSE">MIT License</a></sub><br/>
<sub>Built with 🧬 evolution and ☕ by <a href="https://github.com/daniloaleixo">@daniloaleixo</a></sub>

</div>
