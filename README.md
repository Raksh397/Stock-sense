# 📈 StockSense — AI Stock Price Predictor

An interactive web app that analyzes live stock market data and predicts future closing prices using machine learning.

**🔗 Live Demo:** _add your Streamlit Cloud link here after deploying_

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## ✨ Features

- **🏠 Market Dashboard** — live prices for 10 popular stocks with gainers/losers summary and daily-change chart
- **🔮 AI Predictor**
  - Trains **3 models** per run (Linear Regression, Ridge, Random Forest) and auto-selects the best by test R²
  - **Multi-day forecast** (1–14 days) with iterative prediction
  - Professional charting: candlesticks, **Bollinger Bands**, volume, **RSI**
  - Predicted-vs-actual chart on unseen test data + downloadable CSV forecast
- **⚖️ Compare Stocks** — normalized growth comparison of up to 4 tickers
- Modern dark UI with custom theming

## 🧠 How the ML works

1. Fetch up to 5 years of daily OHLCV data from Yahoo Finance (`yfinance`)
2. Engineer features: previous 5 days' closes (lags), 7/30-day moving averages, RSI, MACD
3. **Chronological 80/20 split** — the model is always tested on data from the *future* relative to training (no shuffling, no leakage)
4. Train all 3 models, evaluate with R² and RMSE, keep the best
5. Forecast iteratively: each predicted close is fed back in to predict the next day

> 💡 Interesting result: Linear Regression consistently beats Random Forest here (R² ≈ 0.95 vs ≈ 0.44), because tree models cannot extrapolate beyond the price range seen in training.

## 🚀 Run locally

```bash
git clone https://github.com/<your-username>/stock-price-predictor.git
cd stock-price-predictor
pip install -r requirements.txt
streamlit run app.py
```

## 🛠️ Tech Stack

| Layer | Tool |
|---|---|
| Data | yfinance (Yahoo Finance) |
| ML | scikit-learn |
| Charts | Plotly |
| UI / Hosting | Streamlit / Streamlit Community Cloud |

## ⚠️ Disclaimer

Educational project. The model extrapolates recent price behavior and cannot foresee news or market events. **Not financial advice.**
