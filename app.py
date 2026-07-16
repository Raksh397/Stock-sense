"""
app.py — Streamlit UI (professional)
------------------------------------
Tabs:
  1. Market Dashboard — live prices, gainers/losers, movers chart
  2. Predictor        — multi-model ML, indicators, 7-day forecast
  3. Compare Stocks   — normalized performance comparison
Run locally:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from model import (
    get_dashboard_data, get_company_info, train_and_predict,
    compare_stocks, DASHBOARD_TICKERS,
)

# ============================================================
# Page config + custom CSS
# ============================================================
st.set_page_config(page_title="StockSense — AI Stock Predictor",
                   page_icon="📈", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Gradient hero header */
.hero {
    background: linear-gradient(135deg, #0f2027 0%, #203a43 45%, #2c5364 100%);
    border: 1px solid rgba(38, 208, 206, 0.35);
    padding: 2.2rem 2.6rem; border-radius: 20px; margin-bottom: 1.4rem;
    box-shadow: 0 10px 40px rgba(38, 208, 206, 0.15);
    position: relative; overflow: hidden;
}
.hero::after {
    content: ""; position: absolute; top: -60%; right: -10%;
    width: 420px; height: 420px; border-radius: 50%;
    background: radial-gradient(circle, rgba(38,208,206,0.25), transparent 65%);
}
.hero h1 {
    color: #ffffff; margin: 0; font-size: 2.5rem; font-weight: 800;
    letter-spacing: -0.5px;
}
.hero h1 span {
    background: linear-gradient(90deg, #26d0ce, #7bffce);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { color: rgba(255,255,255,0.75); margin: 0.5rem 0 1rem 0; font-size: 1.05rem; }

/* Feature badges */
.badges { display: flex; gap: 8px; flex-wrap: wrap; }
.badge {
    background: rgba(38, 208, 206, 0.12);
    border: 1px solid rgba(38, 208, 206, 0.4);
    color: #7de8e6; font-size: 0.78rem; font-weight: 600;
    padding: 5px 13px; border-radius: 999px; letter-spacing: 0.3px;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: linear-gradient(160deg, rgba(38,208,206,0.08), rgba(38,208,206,0.02));
    border: 1px solid rgba(38, 208, 206, 0.25);
    border-radius: 14px; padding: 16px 18px;
    transition: transform .15s ease, box-shadow .15s ease;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 24px rgba(38, 208, 206, 0.18);
}
div[data-testid="stMetric"] label { font-weight: 600; opacity: 0.8; }

/* Tabs */
button[data-baseweb="tab"] { font-size: 1rem; font-weight: 600; }
button[data-baseweb="tab"][aria-selected="true"] { color: #26d0ce; }

/* Buttons */
div.stButton > button[kind="primary"] {
    background: linear-gradient(120deg, #26d0ce, #1a9e9c);
    color: #06282b; border: none; border-radius: 12px; font-weight: 800;
    padding: 0.65rem 1.7rem; letter-spacing: 0.3px;
    transition: transform .12s ease, box-shadow .12s ease;
}
div.stButton > button[kind="primary"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 22px rgba(38, 208, 206, 0.35);
}

/* Dataframes / dividers */
hr { border-color: rgba(38, 208, 206, 0.2); }
</style>

<div class="hero">
  <h1>📈 Stock<span>Sense</span></h1>
  <p>AI-powered stock analysis &amp; multi-day price forecasting</p>
  <div class="badges">
    <span class="badge">Linear Regression</span>
    <span class="badge">Ridge</span>
    <span class="badge">Random Forest</span>
    <span class="badge">RSI</span>
    <span class="badge">MACD</span>
    <span class="badge">Bollinger Bands</span>
    <span class="badge">Live Yahoo Finance data</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ============================================================
# Sidebar
# ============================================================
with st.sidebar:
    st.header("⚙️ Settings")
    period = st.selectbox("Training history", ["1y", "2y", "5y"], index=1)
    forecast_days = st.slider("Forecast horizon (days)", 1, 14, 7)
    st.divider()
    st.markdown(
        "**How it works**\n\n"
        "1. Fetch historical data (Yahoo Finance)\n"
        "2. Engineer features: 5 lag prices, MA-7/30, RSI, MACD\n"
        "3. Train 3 models, keep the best by test R²\n"
        "4. Iteratively forecast future closes"
    )
    st.divider()
    st.caption("⚠️ Educational project — not financial advice.")

tab_dash, tab_pred, tab_cmp = st.tabs(
    ["🏠 Market Dashboard", "🔮 Predictor", "⚖️ Compare Stocks"])

# ============================================================
# TAB 1 — MARKET DASHBOARD
# ============================================================
with tab_dash:
    @st.cache_data(ttl=300)
    def load_dashboard():
        return get_dashboard_data()

    with st.spinner("Fetching live prices..."):
        board = load_dashboard()

    if board.empty:
        st.error("Could not fetch market data. Try refreshing in a minute.")
    else:
        gainers = board[board["Change %"] > 0]
        losers = board[board["Change %"] < 0]
        top = board.loc[board["Change %"].idxmax()]
        bottom = board.loc[board["Change %"].idxmin()]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("🟢 Gainers", len(gainers))
        c2.metric("🔴 Losers", len(losers))
        c3.metric(f"🏆 Top: {top['Ticker']}", f"${top['Price']:,.2f}",
                  f"{top['Change %']:+.2f}%")
        c4.metric(f"📉 Worst: {bottom['Ticker']}", f"${bottom['Price']:,.2f}",
                  f"{bottom['Change %']:+.2f}%")

        st.divider()
        cols = st.columns(5)
        for i, row in board.reset_index(drop=True).iterrows():
            with cols[i % 5]:
                st.metric(row["Ticker"], f"${row['Price']:,.2f}",
                          f"{row['Change %']:+.2f}%")

        board_sorted = board.sort_values("Change %")
        fig = go.Figure(go.Bar(
            x=board_sorted["Change %"], y=board_sorted["Ticker"],
            orientation="h",
            marker_color=["#EF553B" if v < 0 else "#00CC96"
                          for v in board_sorted["Change %"]],
            text=[f"{v:+.2f}%" for v in board_sorted["Change %"]],
            textposition="outside",
        ))
        fig.update_layout(title="Daily Change (%)", height=420,
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# TAB 2 — PREDICTOR
# ============================================================
with tab_pred:
    c1, c2 = st.columns([3, 1])
    ticker = c1.selectbox(
        "Choose a stock (or type any Yahoo Finance ticker)",
        DASHBOARD_TICKERS, index=0, accept_new_options=True)
    c2.write("")  # vertical align
    run = c2.button("🚀 Train & Predict", type="primary",
                    use_container_width=True)

    if run:
        try:
            with st.spinner(f"Training 3 models on {ticker}..."):
                res = train_and_predict(ticker.upper().strip(),
                                        period, forecast_days)
                info = get_company_info(ticker.upper().strip())
        except Exception as e:
            st.error(f"Failed: {e}")
            st.stop()

        # ---- Company snapshot ----
        st.markdown(f"### {info['name']}  ·  {info['sector']}")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Last Close", f"${res['last_close']:,.2f}")
        s2.metric("Next Close (predicted)", f"${res['next_close']:,.2f}",
                  f"{res['expected_change_pct']:+.2f}%")
        s3.metric("52-Week High",
                  f"${info['high_52w']:,.2f}" if info['high_52w'] else "—")
        s4.metric("52-Week Low",
                  f"${info['low_52w']:,.2f}" if info['low_52w'] else "—")

        # ---- Model comparison ----
        st.markdown("#### 🤖 Model Comparison")
        mc1, mc2 = st.columns([1, 1])
        with mc1:
            st.dataframe(res["scores"], hide_index=True,
                         use_container_width=True)
            st.success(f"Best model: **{res['best_model']}** "
                       f"(R² = {res['r2']:.4f}, RMSE = ${res['rmse']:.2f})")
        with mc2:
            st.markdown(
                "- **R²** — % of price variance explained on *unseen* data\n"
                "- **RMSE** — average prediction error in dollars\n"
                "- Data split chronologically (80/20) — never shuffled, "
                "so the model is always tested on the *future*"
            )

        # ---- Price chart + Bollinger + volume + RSI/MACD ----
        hist = res["history"]
        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True,
            row_heights=[0.55, 0.2, 0.25], vertical_spacing=0.04,
            subplot_titles=(f"{res['ticker']} Price & Bollinger Bands",
                            "Volume", "RSI (14)"))
        fig.add_trace(go.Candlestick(
            x=hist.index, open=hist["Open"], high=hist["High"],
            low=hist["Low"], close=hist["Close"], name="Price"), 1, 1)
        for col, dash in [("BB_upper", "dot"), ("BB_mid", "dash"),
                          ("BB_lower", "dot")]:
            fig.add_trace(go.Scatter(
                x=hist.index, y=hist[col], name=col,
                line=dict(width=1, dash=dash, color="#888")), 1, 1)
        fig.add_trace(go.Bar(x=hist.index, y=hist["Volume"], name="Volume",
                             marker_color="#26d0ce"), 2, 1)
        fig.add_trace(go.Scatter(x=hist.index, y=hist["RSI"], name="RSI",
                                 line=dict(color="#ab63fa")), 3, 1)
        fig.add_hline(y=70, line_dash="dot", line_color="red", row=3, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="green", row=3, col=1)
        fig.update_layout(height=750, xaxis_rangeslider_visible=False,
                          showlegend=False,
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

        # ---- Predicted vs actual + forecast ----
        left, right = st.columns(2)
        with left:
            pv = go.Figure()
            pv.add_trace(go.Scatter(x=res["test_dates"], y=res["y_test"],
                                    name="Actual",
                                    line=dict(color="#00CC96")))
            pv.add_trace(go.Scatter(x=res["test_dates"], y=res["y_pred"],
                                    name="Predicted",
                                    line=dict(color="#EF553B", dash="dot")))
            pv.update_layout(title="Predicted vs Actual (test set)",
                             height=400,
                             margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(pv, use_container_width=True)
        with right:
            fc = res["forecast"]
            recent = hist["Close"].iloc[-60:]
            f = go.Figure()
            f.add_trace(go.Scatter(x=recent.index, y=recent.values,
                                   name="Recent actual",
                                   line=dict(color="#26d0ce")))
            f.add_trace(go.Scatter(x=fc["Date"], y=fc["Predicted Close"],
                                   name="Forecast",
                                   line=dict(color="#ffa15a", dash="dash"),
                                   mode="lines+markers"))
            f.update_layout(title=f"{forecast_days}-Day Forecast",
                            height=400,
                            margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(f, use_container_width=True)

        st.download_button(
            "⬇️ Download forecast as CSV",
            fc.to_csv(index=False).encode(),
            file_name=f"{res['ticker']}_forecast.csv", mime="text/csv")

        st.info("⚠️ The model extrapolates recent price behavior — it cannot "
                "foresee news or market events. Multi-day forecasts compound "
                "uncertainty and are indicative only. Not financial advice.")

# ============================================================
# TAB 3 — COMPARE STOCKS
# ============================================================
with tab_cmp:
    picks = st.multiselect("Pick 2–4 stocks to compare",
                           DASHBOARD_TICKERS,
                           default=["AAPL", "MSFT", "NVDA"], max_selections=4)
    if len(picks) >= 2 and st.button("📊 Compare", type="primary"):
        with st.spinner("Fetching..."):
            cmp_df = compare_stocks(picks, period)
        if cmp_df.empty:
            st.error("No data returned.")
        else:
            fig = go.Figure()
            for col in cmp_df.columns:
                fig.add_trace(go.Scatter(x=cmp_df.index, y=cmp_df[col],
                                         name=col))
            fig.update_layout(
                title=f"Normalized Growth over {period} (% from start)",
                height=500, yaxis_title="Growth %",
                margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)

            totals = cmp_df.iloc[-1].sort_values(ascending=False)
            cols = st.columns(len(totals))
            for c, (tick, val) in zip(cols, totals.items()):
                c.metric(tick, f"{val:+.1f}%")
