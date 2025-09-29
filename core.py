# core.py — reusable logic for the Streamlit NSE investment app
import os, warnings, datetime as dt
from dataclasses import dataclass
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import HistGradientBoostingClassifier

from pypfopt import expected_returns, risk_models, EfficientFrontier, objective_functions

warnings.filterwarnings("ignore")
np.random.seed(42)

# ---------- INDICATORS ----------
def sma(s, n): return s.rolling(n).mean()
def ema(s, n): return s.ewm(span=n, adjust=False).mean()

def rsi(series, n=14):
    delta = series.diff()
    up = delta.clip(lower=0).rolling(n).mean()
    down = -delta.clip(upper=0).rolling(n).mean()
    rs = up / (down + 1e-12)
    return 100 - (100 / (1 + rs))

def macd(close, fast=12, slow=26, sig=9):
    macd_line = ema(close, fast) - ema(close, slow)
    signal = ema(macd_line, sig)
    hist = macd_line - signal
    return macd_line, signal, hist

def atr(df, n=14):
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(n).mean()

def add_indicators(df, FAST_SMA=20, SLOW_SMA=100, RSI_LEN=14, MACD=(12,26,9), ATR_LEN=14):
    df = df.copy()
    df["SMA_FAST"] = sma(df["Close"], FAST_SMA)
    df["SMA_SLOW"] = sma(df["Close"], SLOW_SMA)
    df["RSI"] = rsi(df["Close"], RSI_LEN)
    macd_line, macd_sig, macd_hist = macd(df["Close"], *MACD)
    df["MACD"] = macd_line
    df["MACD_SIG"] = macd_sig
    df["MACD_HIST"] = macd_hist
    df["ATR"] = atr(df, ATR_LEN)
    df["RET_1D"] = df["Close"].pct_change()
    df["VOL_20"] = df["RET_1D"].rolling(20).std() * np.sqrt(252)
    df["MOM_20"] = df["Close"] / df["Close"].shift(20) - 1
    df["MOM_120"] = df["Close"] / df["Close"].shift(120) - 1
    return df

# ---------- FUNDAMENTALS & PEGY ----------
@dataclass
class Fundamental:
    ticker: str
    pe: float
    growth: float
    div_yield: float
    pegy: float

def rolling_cagr(values):
    vals = pd.Series(values).dropna()
    if len(vals) < 2:
        return np.nan
    v0, vN = float(vals.iloc[0]), float(vals.iloc[-1])
    years = max(1, len(vals)-1)
    if v0 <= 0: return np.nan
    return (vN / v0) ** (1/years) - 1

def compute_dividend_yield(t: yf.Ticker, last_price: float) -> float:
    try:
        div = t.dividends
        if div is None or div.empty:
            return 0.0
        cutoff = pd.Timestamp.today(tz="UTC") - pd.Timedelta(days=365)
        ttm_div = float(div[div.index >= cutoff].sum())
        return ttm_div / last_price if last_price > 0 else 0.0
    except Exception:
        return 0.0

def compute_growth_proxy(t: yf.Ticker) -> float:
    try:
        earn = t.earnings
        if earn is None or earn.empty:
            return np.nan
        ni = earn["Earnings"].dropna().tail(5)
        if len(ni) < 2:
            return np.nan
        return rolling_cagr(ni)
    except Exception:
        return np.nan

def compute_pe(t: yf.Ticker, last_price: float) -> float:
    try:
        if hasattr(t, "fast_info") and "trailingPe" in t.fast_info and t.fast_info["trailingPe"]:
            return float(t.fast_info["trailingPe"])
        trailing_eps = getattr(t, "info", {}).get("trailingEps", None)
        if trailing_eps and trailing_eps > 0 and last_price > 0:
            return float(last_price / trailing_eps)
        return np.nan
    except Exception:
        return np.nan

def fundamentals_for_universe(tickers: List[str]) -> pd.DataFrame:
    out = []
    for tk in tickers:
        t = yf.Ticker(tk)
        try:
            last = t.history(period="7d")["Close"].dropna()
            last_price = float(last.iloc[-1]) if not last.empty else np.nan
        except Exception:
            last_price = np.nan
        pe = compute_pe(t, last_price)
        growth = compute_growth_proxy(t)  # decimal
        dy = compute_dividend_yield(t, last_price)  # decimal
        denom = (growth if pd.notna(growth) else 0) + dy
        pegy = (pe / denom) if (pe and denom and denom > 0) else np.nan
        out.append(Fundamental(tk, pe, growth, dy, pegy).__dict__)
    return pd.DataFrame(out)

# ---------- DATA & FEATURES ----------
def download_prices(tickers: List[str], start="2019-01-01", end=None, interval="1d",
                    FAST_SMA=20, SLOW_SMA=100, RSI_LEN=14, MACD=(12,26,9), ATR_LEN=14):
    end = end or dt.date.today().isoformat()
    data = {}
    for tk in tickers:
        df = yf.download(tk, start=start, end=end, interval=interval, auto_adjust=True, progress=False)
        if df.empty: 
            continue
        df = df[["Open","High","Low","Close","Volume"]].dropna()
        df = add_indicators(df, FAST_SMA, SLOW_SMA, RSI_LEN, MACD, ATR_LEN)
        data[tk] = df
    return data

def make_ml_table(price_dict: Dict[str, pd.DataFrame], TARGET_HORIZON=5):
    frames = []
    for tk, df in price_dict.items():
        X = df.copy()
        fut = X["Close"].shift(-TARGET_HORIZON)
        y = (fut / X["Close"] - 1.0) > 0.0
        X["TARGET_UP"] = y.astype(int)
        X["ticker"] = tk
        frames.append(X)

    big = pd.concat(frames).dropna()
    big = big.reset_index().rename(columns={"index":"Date"}).set_index("Date")
    big.index = pd.to_datetime(big.index)

    feats = [
        "SMA_FAST","SMA_SLOW","RSI","MACD","MACD_SIG","MACD_HIST","ATR",
        "RET_1D","VOL_20","MOM_20","MOM_120"
    ]
    big["SMA_FAST_DIV"] = big["SMA_FAST"].astype(float) / big["Close"].astype(float)
    big["SMA_SLOW_DIV"] = big["SMA_SLOW"].astype(float) / big["Close"].astype(float)

    feature_cols = feats + ["SMA_FAST_DIV","SMA_SLOW_DIV","Volume"]
    big = big.replace([np.inf,-np.inf], np.nan).dropna(subset=feature_cols+["TARGET_UP"])
    return big, feature_cols

# ---------- ML & WEEKLY SCORES ----------
def train_ml_and_score(big: pd.DataFrame, feature_cols: List[str], REBAL_FREQ="W-FRI"):
    big = big.sort_index()
    Xall = big[feature_cols].values
    yall = big["TARGET_UP"].values

    tscv = TimeSeriesSplit(n_splits=5)
    oof_proba = np.full(len(big), np.nan)

    clf = HistGradientBoostingClassifier(
        learning_rate=0.06, max_depth=None, max_iter=350,
        l2_regularization=0.0, max_leaf_nodes=31, min_samples_leaf=25,
        random_state=42
    )

    for train_idx, test_idx in tscv.split(Xall):
        Xtr, Xte = Xall[train_idx], Xall[test_idx]
        ytr = yall[train_idx]
        clf.fit(Xtr, ytr)
        oof_proba[test_idx] = clf.predict_proba(Xte)[:,1]

    clf.fit(Xall, yall)
    big = big.copy()
    big["proba_up"] = oof_proba
    big["proba_up_infer"] = clf.predict_proba(big[feature_cols])[:,1]

    weekly = (big.reset_index()
                .groupby([pd.Grouper(key="Date", freq=REBAL_FREQ), "ticker"])
                .last()
                .dropna(subset=["proba_up_infer"]))
    return weekly[["Close","proba_up_infer"]]

# ---------- MERGE FUNDAMENTALS ----------
def merge_signals(weekly_scores: pd.DataFrame, fund_df: pd.DataFrame, PEGY_MAX=1.2, PROBA_MIN=0.55):
    sig = weekly_scores.reset_index().merge(
        fund_df[["ticker","pe","growth","div_yield","pegy"]],
        on="ticker", how="left"
    )
    sig["is_underval"] = sig["pegy"] <= PEGY_MAX
    sig["pass_ml"] = sig["proba_up_infer"] >= PROBA_MIN
    return sig

# ---------- PORTFOLIO ----------
def compute_weights(prices_wide: pd.DataFrame, date, tickers: List[str], MAX_WEIGHT=0.30):
    end = pd.to_datetime(date)
    start = end - pd.Timedelta(days=365)
    hist = prices_wide.loc[start:end, tickers].dropna(how="all")
    if hist.empty or hist.shape[1]==0:
        return {t: 1.0/len(tickers) for t in tickers}
    try:
        mu = expected_returns.ema_historical_return(hist, span=126)
        S = risk_models.CovarianceShrinkage(hist).ledoit_wolf()
        ef = EfficientFrontier(mu.reindex(tickers).fillna(mu.mean()),
                               S.reindex(index=tickers, columns=tickers).fillna(S.values.mean()))
        ef.add_objective(objective_functions.L2_reg, gamma=0.001)
        ef.add_constraint(lambda w: w <= MAX_WEIGHT)
        ef.max_sharpe()
        w = ef.clean_weights()
        if sum(abs(v) for v in w.values()) < 1e-6:
            w = {t: 1.0/len(tickers) for t in tickers}
        return w
    except Exception:
        return {t: 1.0/len(tickers) for t in tickers}

def backtest(prices: Dict[str, pd.DataFrame], signals: pd.DataFrame, TX_COST_BPS=10):
    closes = {tk: df["Close"] for tk, df in prices.items()}
    prices_wide = pd.DataFrame(closes).sort_index().ffill()

    rebal_dates = sorted(signals["Date"].unique())
    weights_ts = []

    for d in rebal_dates:
        date = pd.to_datetime(d)
        day = signals[signals["Date"]==date]
        # choose top by filters then proba
        day = day[day["pass_ml"]].sort_values("is_underval", ascending=False).sort_values("proba_up_infer", ascending=False)
        tickers = day["ticker"].tolist()
        tickers = tickers[:5] if len(tickers)>5 else tickers
        if len(tickers)==0:
            weights_ts.append(pd.Series(0.0, index=prices_wide.columns, name=date))
            continue
        w = compute_weights(prices_wide, date, tickers)
        w_ser = pd.Series(0.0, index=prices_wide.columns, name=date)
        for t, wt in w.items():
            w_ser[t] = wt
        weights_ts.append(w_ser)

    W = pd.DataFrame(weights_ts).sort_index().ffill().reindex(prices_wide.index).ffill().fillna(0.0)
    daily_rets = prices_wide.pct_change().fillna(0.0)
    port_rets = (W.shift().fillna(0.0) * daily_rets).sum(axis=1)

    turnover = W.diff().abs().sum(axis=1).fillna(0.0)
    fees = turnover * (TX_COST_BPS/10000.0)
    port_rets = port_rets - fees

    equity = (1 + port_rets).cumprod()
    peak = equity.cummax()
    dd = equity/peak - 1.0

    stats = {
        "CAGR": (equity.iloc[-1]) ** (252/len(equity)) - 1 if len(equity)>252 else equity.iloc[-1]-1,
        "Vol": port_rets.std()*np.sqrt(252),
        "Sharpe": (port_rets.mean()*252) / (port_rets.std()*np.sqrt(252)+1e-12),
        "MaxDD": dd.min(),
        "HitRate": (port_rets > 0).mean(),
        "Turns/yr": turnover.resample("A").sum().mean() if not turnover.empty else 0.0
    }
    perf = pd.DataFrame({"ret": port_rets, "equity": equity, "dd": dd})
    return perf, stats
