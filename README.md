# India Investment Streamlit App (NSE)

A local Streamlit dashboard that implements PEGY fundamentals + ML alpha + portfolio backtest for NSE stocks.

## Quickstart (Windows)
```bat
python -m venv investenv
investenv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## How it works
- **Fundamentals (PEGY):** P/E / (Net Income CAGR + Dividend Yield)
- **Features:** RSI, MACD, SMAs, ATR, momentum, volatility
- **Model:** HistGradientBoosting (walk-forward CV); weekly probabilities
- **Portfolio:** PyPortfolioOpt (max Sharpe, 30% cap), weekly rebalance
- **Costs:** slider for transaction cost (bps per turnover)

> Use `.NS` tickers (e.g., `TCS.NS`). Start with ~10 tickers for speed.
