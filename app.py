# app.py — Streamlit NSE Investment App (PEGY + ML + Portfolio)
import streamlit as st
import pandas as pd
import numpy as np
import datetime as dt
import plotly.express as px

from core import (
    download_prices, fundamentals_for_universe, make_ml_table,
    train_ml_and_score, merge_signals, backtest
)

st.set_page_config(page_title="India Investment Model (NSE)", layout="wide")
st.title("🇮🇳 India Investment Model — PEGY + ML + Portfolio (NSE)")

with st.sidebar:
    st.header("Controls")
    default_tickers = ["RELIANCE.NS","HDFCBANK.NS","ICICIBANK.NS","INFY.NS","TCS.NS","ITC.NS","LT.NS","AXISBANK.NS","SBIN.NS","BHARTIARTL.NS"]
    tickers = st.text_area("NSE Tickers (comma-separated; must end with .NS)", value=",".join(default_tickers)).split(",")
    tickers = [t.strip() for t in tickers if t.strip()]
    start = st.date_input("Start date", dt.date(2019,1,1))
    end = st.date_input("End date", dt.date.today())
    pegy_max = st.slider("PEGY max (undervaluation threshold)", 0.5, 3.0, 1.2, 0.05)
    proba_min = st.slider("ML probability min", 0.50, 0.75, 0.55, 0.01)
    tx_bps = st.slider("Transaction cost (bps per turnover)", 0, 50, 10, 1)

    run_btn = st.button("Run Backtest")

st.info("Tip: keep 8–12 tickers for fast runs. Increase later for deeper tests.")

if run_btn:
    with st.status("Fetching fundamentals & prices…", expanded=False) as status:
        fund = fundamentals_for_universe(tickers)
        status.update(label="Downloading prices & computing indicators…")
        prices = download_prices(tickers, start=start.isoformat(), end=end.isoformat())
        if len(prices)==0:
            st.error("No price data fetched. Check tickers or date range.")
            st.stop()
        status.update(label="Preparing ML table…")
        big, feats = make_ml_table(prices)
        status.update(label="Training ML & scoring weekly…")
        weekly = train_ml_and_score(big, feats)
        status.update(label="Merging signals…")
        sig = merge_signals(weekly, fund, PEGY_MAX=pegy_max, PROBA_MIN=proba_min)
        status.update(label="Backtesting portfolio…")
        perf, stats = backtest(prices, sig, TX_COST_BPS=tx_bps)
        status.update(label="Done!", state="complete")

    st.subheader("Fundamentals (PEGY)")
    st.dataframe(fund.sort_values("pegy"))

    st.subheader("Weekly Signals (last 20 rows)")
    st.dataframe(sig.sort_values(["Date","proba_up_infer"], ascending=[True, False]).tail(20))

    st.subheader("Performance")
    c1, c2, c3 = st.columns(3)
    c1.metric("CAGR", f"{stats['CAGR']*100:0.2f}%")
    c2.metric("Sharpe", f"{stats['Sharpe']:0.2f}")
    c3.metric("Max Drawdown", f"{stats['MaxDD']*100:0.2f}%")

    st.subheader("Equity Curve")
    fig = px.line(perf.reset_index(), x=perf.index.name or perf.index.astype(str), y="equity", labels={"x":"Date","equity":"Equity"})
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Drawdown")
    fig2 = px.area(perf.reset_index(), x=perf.index.name or perf.index.astype(str), y="dd", labels={"x":"Date","dd":"Drawdown"})
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Daily Returns (tail)")
    st.dataframe(perf[["ret"]].tail(30))
else:
    st.write("Configure tickers & dates in the left panel, then click **Run Backtest**.")
