"""
model.py — Data, indicators, and ML logic
------------------------------------------
- Fetch historical stock data (yfinance)
- Technical indicators: RSI, MACD, Bollinger Bands
- Feature engineering: lags, moving averages, indicators
- Trains 3 models (Linear Regression, Ridge, Random Forest),
  auto-selects the best by R² on the chronological test split
- Multi-day iterative forecast
"""

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

DASHBOARD_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
    "TSLA", "META", "NFLX", "AMD", "INTC",
]


# ----------------------------------------------------------
# Data fetching
# ----------------------------------------------------------
def fetch_history(ticker: str, period: str = "2y") -> pd.DataFrame:
    df = yf.Ticker(ticker).history(period=period)
    if df.empty:
        raise ValueError(f"No data found for ticker '{ticker}'")
    return df


def get_company_info(ticker: str) -> dict:
    """Company snapshot: name, sector, market cap, 52w range."""
    try:
        info = yf.Ticker(ticker).info
        return {
            "name": info.get("longName", ticker),
            "sector": info.get("sector", "—"),
            "market_cap": info.get("marketCap"),
            "high_52w": info.get("fiftyTwoWeekHigh"),
            "low_52w": info.get("fiftyTwoWeekLow"),
        }
    except Exception:
        return {"name": ticker, "sector": "—", "market_cap": None,
                "high_52w": None, "low_52w": None}


def get_dashboard_data(tickers=DASHBOARD_TICKERS) -> pd.DataFrame:
    """Latest price + daily change % for each dashboard ticker."""
    rows = []
    for t in tickers:
        try:
            hist = yf.Ticker(t).history(period="5d")
            if len(hist) < 2:
                continue
            prev, latest = hist["Close"].iloc[-2], hist["Close"].iloc[-1]
            rows.append({
                "Ticker": t,
                "Price": round(latest, 2),
                "Change %": round((latest - prev) / prev * 100, 2),
                "Volume": int(hist["Volume"].iloc[-1]),
            })
        except Exception:
            continue
    return pd.DataFrame(rows)


# ----------------------------------------------------------
# Technical indicators
# ----------------------------------------------------------
def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Relative Strength Index: momentum, 0-100. >70 overbought, <30 oversold."""
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_macd(close: pd.Series):
    """MACD line & signal line (trend momentum)."""
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    return macd, signal


def compute_bollinger(close: pd.Series, window: int = 20):
    """Bollinger Bands: MA ± 2 std devs (volatility envelope)."""
    ma = close.rolling(window).mean()
    std = close.rolling(window).std()
    return ma + 2 * std, ma, ma - 2 * std


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Attach RSI / MACD / Bollinger columns to an OHLCV frame."""
    out = df.copy()
    out["RSI"] = compute_rsi(out["Close"])
    out["MACD"], out["MACD_signal"] = compute_macd(out["Close"])
    out["BB_upper"], out["BB_mid"], out["BB_lower"] = compute_bollinger(out["Close"])
    return out


# ----------------------------------------------------------
# Feature engineering
# ----------------------------------------------------------
N_LAGS = 5


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Lags + moving averages + RSI/MACD as model inputs; target = next close."""
    data = pd.DataFrame(index=df.index)
    data["close"] = df["Close"]
    for lag in range(1, N_LAGS + 1):
        data[f"lag_{lag}"] = df["Close"].shift(lag)
    data["ma_7"] = df["Close"].rolling(7).mean()
    data["ma_30"] = df["Close"].rolling(30).mean()
    data["rsi"] = compute_rsi(df["Close"])
    macd, signal = compute_macd(df["Close"])
    data["macd"] = macd
    data["macd_signal"] = signal
    data["target"] = df["Close"].shift(-1)
    return data.dropna()


FEATURE_COLS = (
    [f"lag_{i}" for i in range(1, N_LAGS + 1)]
    + ["ma_7", "ma_30", "rsi", "macd", "macd_signal", "close"]
)


# ----------------------------------------------------------
# Training + prediction
# ----------------------------------------------------------
def _candidate_models():
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=8, random_state=42, n_jobs=-1
        ),
    }


def train_and_predict(ticker: str, period: str = "2y",
                      forecast_days: int = 7) -> dict:
    """
    Fetch -> features -> chronological split -> train 3 models ->
    pick best by test R² -> iterative multi-day forecast.
    """
    df = fetch_history(ticker, period)
    df_ind = add_indicators(df)
    data = make_features(df)

    X, y = data[FEATURE_COLS], data["target"]
    split = int(len(data) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    # Train all candidates, keep scores for the comparison table
    scores, fitted = [], {}
    for name, mdl in _candidate_models().items():
        mdl.fit(X_train, y_train)
        pred = mdl.predict(X_test)
        scores.append({
            "Model": name,
            "R²": round(r2_score(y_test, pred), 4),
            "RMSE ($)": round(float(np.sqrt(mean_squared_error(y_test, pred))), 2),
        })
        fitted[name] = (mdl, pred)

    scores_df = pd.DataFrame(scores).sort_values("R²", ascending=False)
    best_name = scores_df.iloc[0]["Model"]
    best_model, y_pred = fitted[best_name]

    # ---- Iterative multi-day forecast ----
    # Predict day+1, append it to the price series, recompute features, repeat.
    closes = list(df["Close"].values)
    forecast = []
    for _ in range(forecast_days):
        s = pd.Series(closes)
        row = {f"lag_{i}": closes[-i] for i in range(1, N_LAGS + 1)}
        row["ma_7"] = s.rolling(7).mean().iloc[-1]
        row["ma_30"] = s.rolling(30).mean().iloc[-1]
        row["rsi"] = compute_rsi(s).iloc[-1]
        macd, signal = compute_macd(s)
        row["macd"], row["macd_signal"] = macd.iloc[-1], signal.iloc[-1]
        row["close"] = closes[-1]
        nxt = float(best_model.predict(
            pd.DataFrame([row])[FEATURE_COLS])[0])
        forecast.append(nxt)
        closes.append(nxt)

    forecast_dates = pd.bdate_range(
        df.index[-1] + pd.Timedelta(days=1), periods=forecast_days)

    last_close = float(df["Close"].iloc[-1])
    return {
        "ticker": ticker,
        "history": df_ind,
        "test_dates": y_test.index,
        "y_test": y_test.values,
        "y_pred": y_pred,
        "scores": scores_df,
        "best_model": best_name,
        "r2": float(scores_df.iloc[0]["R²"]),
        "rmse": float(scores_df.iloc[0]["RMSE ($)"]),
        "last_close": last_close,
        "next_close": forecast[0],
        "expected_change_pct": (forecast[0] - last_close) / last_close * 100,
        "forecast": pd.DataFrame(
            {"Date": forecast_dates, "Predicted Close": np.round(forecast, 2)}),
    }


def compare_stocks(tickers: list, period: str = "1y") -> pd.DataFrame:
    """Normalized performance (% growth from day 0) for multiple tickers."""
    out = {}
    for t in tickers:
        try:
            close = fetch_history(t, period)["Close"]
            out[t] = (close / close.iloc[0] - 1) * 100
        except Exception:
            continue
    return pd.DataFrame(out)


if __name__ == "__main__":
    res = train_and_predict("AAPL")
    print(res["scores"].to_string(index=False))
    print(f"\nBest model    : {res['best_model']}")
    print(f"Last close    : ${res['last_close']:.2f}")
    print(f"Predicted next: ${res['next_close']:.2f} "
          f"({res['expected_change_pct']:+.2f}%)")
    print("\n7-day forecast:")
    print(res["forecast"].to_string(index=False))
