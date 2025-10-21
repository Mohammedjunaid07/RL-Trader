# 🤖 RL-Trader: A Deep Reinforcement Learning Trading Bot

## Overview

**RL-Trader** is an interactive, web-based platform for developing and experimenting with Deep Reinforcement Learning (DRL) agents for algorithmic stock trading. Built with Python and leveraging **Streamlit** for its user interface, the application uses a custom **Deep Q-Network (DQN)** agent to learn optimal trading strategies (BUY, SELL, HOLD) based on market data and **news sentiment analysis**.

The goal is to train an agent that can maximize risk-adjusted returns by effectively interpreting a multi-feature state space, including price momentum, volatility, and market sentiment.

## ✨ Features

* **Custom DQN Agent:** A specialized, multi-layer neural network (Deep Q-Network) agent implemented with `numpy` for training the trading bot.
* **Custom Trading Environment:** A gym-like `TradingEnvironment` that simulates market dynamics, handling balance, shares, and calculating enhanced, risk-adjusted rewards.
* **Real-time Data Integration:** Fetches historical stock data for **S&P 500** and **Indian (NSE) stocks** using the `yfinance` library.
* **News Sentiment Analysis:** Integrates news sentiment using `TextBlob` and keyword matching to provide the agent with a crucial predictive feature.
* **Interactive Streamlit Dashboard:** Provides a user-friendly interface for configuration, training visualization, market analysis, and real-time trading recommendations.
* **Performance Metrics:** Automatically calculates and displays key portfolio performance metrics like Total Return, Sharpe Ratio, and Maximum Drawdown.

## 🛠️ Technology Stack

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| Frontend & Web App | `streamlit` | Interactive UI and deployment. |
| Reinforcement Learning | Custom DQN (`numpy`) | Core trading logic and decision-making. |
| Data Handling | `pandas`, `numpy` | Data manipulation, environment simulation, and agent math. |
| Market Data | `yfinance`, `requests` | Fetching historical stock prices and real-time news data. |
| Visualization | `plotly` | Interactive charts for market data and training progress. |
| Sentiment Analysis | `textblob` | Processing news headlines to generate sentiment scores. |
| Model Persistence | `pickle` | Saving and loading trained RL agents. |

## 🚀 Getting Started

### Prerequisites

You need Python $3.11$ or later installed.

### Installation

1.  **Clone the repository:**
    ```bash
    git clone [YOUR_REPO_LINK]
    cd RL-Trader
    ```

2.  **Create and activate a virtual environment** (recommended):
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install dependencies:**
    The dependencies are managed using `uv` (as indicated by `uv.lock` and `pyproject.toml`).
    ```bash
    pip install -r requirements.txt # (If you don't have uv installed, assuming a requirements.txt was generated)
    # OR if using uv:
    # pip install uv
    # uv sync 
    ```
    *Note: The project relies on packages like `lxml`, `numpy`, and `scipy`, which are successfully resolved by the dependency lock file.*

4.  **Set Environment Variables (Optional but Recommended)**
    For robust news fetching, set your API keys (e.g., in a `.env` file or by exporting them):
    ```bash
    export NEWS_API_KEY="YOUR_NEWS_API_KEY"
    export ALPHA_VANTAGE_API_KEY="YOUR_ALPHA_VANTAGE_KEY"
    ```
    If keys are not set, the app will use `yfinance` as a fallback or generate sample news sentiment.

### Running the Application

Start the Streamlit application from the root directory:

```bash
streamlit run app.py
