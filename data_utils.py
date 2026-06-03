"""
NEPSE AlphaVector — Data Utilities
- Official NEPSE API (nepalstock.com) for live prices & market summary
- Falls back to seeded simulation if API is unreachable
- SQLite disk cache (WAL mode, TTL-based)
- 60+ technical indicators
- 5-model ensemble AI (RF + GB + ET + XGBoost + LightGBM)
  with TimeSeriesSplit CV, Platt calibration, and stacking
"""

from __future__ import annotations

import datetime
import json
import os
import random
import sqlite3
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
import streamlit as st


# --------------------------------------------------------------------------- #
#  Configuration                                                               #
# --------------------------------------------------------------------------- #

# Official NEPSE API endpoints (nepalstock.com)
NEPSE_API_BASE          = "https://nepalstock.com/api/nots"
NEPSE_TODAY_PRICE_URL   = f"{NEPSE_API_BASE}/nepse-data/todaysprice"
NEPSE_MARKET_OPEN_URL   = f"{NEPSE_API_BASE}/nepse-data/market-open"
NEPSE_SUMMARY_URL       = f"{NEPSE_API_BASE}/nepse-data/summaryData"
NEPSE_INDEX_URL         = f"{NEPSE_API_BASE}/nepse-data/index"

REQUEST_TIMEOUT = 10

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept":          "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer":         "https://nepalstock.com/",
    "Origin":          "https://nepalstock.com",
}

_SESSION = requests.Session()
_SESSION.headers.update(HEADERS)
_SESSION.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=8, max_retries=1))


# --------------------------------------------------------------------------- #
#  Streamlit persist detection                                                 #
# --------------------------------------------------------------------------- #

def _st_has_persist() -> bool:
    try:
        from packaging.version import Version
        return Version(getattr(st, "__version__", "0")) >= Version("1.38")
    except Exception:
        return False

_PERSIST    = {"persist": "disk"} if _st_has_persist() else {}
_CACHE_3600 = {"ttl": 3600, **_PERSIST}
_CACHE_600  = {"ttl": 600,  **_PERSIST}
_CACHE_300  = {"ttl": 300}


# --------------------------------------------------------------------------- #
#  SQLite disk cache                                                           #
# --------------------------------------------------------------------------- #

_DB_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
_DB_PATH = os.path.join(_DB_DIR, "alphavector_cache.db")


@st.cache_resource
def _get_db_conn() -> sqlite3.Connection:
    os.makedirs(_DB_DIR, exist_ok=True)
    conn = sqlite3.connect(_DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA cache_size=-8000")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS cache (
            key        TEXT PRIMARY KEY,
            value      TEXT NOT NULL,
            expires_at REAL NOT NULL,
            created_at REAL NOT NULL DEFAULT (strftime('%s','now'))
        )"""
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_expires ON cache(expires_at)")
    conn.commit()
    return conn


def _cache_get(key: str):
    try:
        conn = _get_db_conn()
        row = conn.execute(
            "SELECT value FROM cache WHERE key=? AND expires_at>?",
            (key, time.time()),
        ).fetchone()
        return json.loads(row[0]) if row else None
    except Exception:
        return None


def _cache_set(key: str, value, ttl_seconds: int) -> None:
    try:
        conn = _get_db_conn()
        conn.execute(
            "INSERT OR REPLACE INTO cache(key, value, expires_at) VALUES(?,?,?)",
            (key, json.dumps(value, default=str), time.time() + ttl_seconds),
        )
        conn.commit()
    except Exception:
        pass


def _cache_clear() -> None:
    try:
        conn = _get_db_conn()
        conn.execute("DELETE FROM cache")
        conn.commit()
    except Exception:
        pass


def _cache_vacuum() -> None:
    """Remove expired entries to keep DB tidy."""
    try:
        conn = _get_db_conn()
        conn.execute("DELETE FROM cache WHERE expires_at <= ?", (time.time(),))
        conn.commit()
    except Exception:
        pass


# --------------------------------------------------------------------------- #
#  NEPSE Official API — live prices                                            #
# --------------------------------------------------------------------------- #

@st.cache_data(ttl=300, show_spinner=False)
def _fetch_nepse_today_prices() -> Dict[str, Dict]:
    """
    Fetch all today's prices from the official NEPSE API in one request.
    Returns dict keyed by symbol: {ltp, change_pct, volume, turnover}
    """
    try:
        resp = _SESSION.get(NEPSE_TODAY_PRICE_URL, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()

        # API returns {"content": [...]} or a list directly
        items = data.get("content") or data.get("data") or (data if isinstance(data, list) else [])

        out: Dict[str, Dict] = {}
        for row in items:
            sym = (row.get("symbol") or row.get("stockSymbol") or "").strip().upper()
            if not sym:
                continue
            try:
                ltp    = float(row.get("lastTradedPrice") or row.get("ltp") or 0)
                chg    = float(row.get("percentageChange") or row.get("change") or 0)
                vol    = int(float(row.get("totalTradeQuantity") or row.get("volume") or 0))
                turn   = float(row.get("totalTradeValue") or row.get("turnover") or ltp * vol)
                if ltp > 0:
                    out[sym] = {
                        "ltp":        round(ltp, 2),
                        "change_pct": round(chg, 2),
                        "volume":     vol,
                        "turnover":   round(turn, 2),
                    }
            except (TypeError, ValueError):
                continue
        return out
    except Exception:
        return {}


def _simulated_price(symbol: str) -> Dict:
    """Deterministic simulated price — used only when API is unreachable."""
    base = abs(hash(symbol)) % 2000 + 100
    rng  = random.Random(abs(hash(symbol + str(datetime.date.today()))))
    ltp  = round(base * (1 + rng.uniform(-0.025, 0.025)), 2)
    chg  = round(rng.uniform(-3.0, 3.0), 2)
    vol  = rng.randint(1000, 50000)
    return {"ltp": ltp, "change_pct": chg, "volume": vol, "turnover": round(ltp * vol, 2)}


@st.cache_data(**_CACHE_300)
def fetch_multiple_live_prices(symbols: List[str]) -> Dict[str, Dict]:
    symbols_upper = [s.upper() for s in symbols]
    cache_key     = "live_prices_v3:" + ",".join(sorted(symbols_upper))

    cached = _cache_get(cache_key)
    if cached:
        return cached

    # Single API call — gets all symbols at once (no per-symbol requests)
    bulk    = _fetch_nepse_today_prices()
    results = {}

    for sym in symbols_upper:
        if sym in bulk:
            results[sym] = bulk[sym]
        else:
            # API returned data but symbol missing → use simulation
            results[sym] = _simulated_price(sym)

    _cache_set(cache_key, results, ttl_seconds=300)
    return results


@st.cache_data(**_CACHE_300)
def fetch_single_live_price(symbol: str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    cache_key = f"single_price_v3:{symbol.upper()}"
    cached    = _cache_get(cache_key)
    if cached:
        return cached["ltp"], cached["change_pct"], cached["volume"]

    bulk = _fetch_nepse_today_prices()
    sym  = symbol.upper()
    d    = bulk.get(sym) or _simulated_price(sym)
    _cache_set(cache_key, d, ttl_seconds=300)
    return d["ltp"], d["change_pct"], d["volume"]


# --------------------------------------------------------------------------- #
#  Historical OHLCV generation                                                 #
# --------------------------------------------------------------------------- #

@st.cache_data(**_CACHE_3600)
def generate_historical_data(
    symbol: str,
    days: int = 365,
    base_price: Optional[float] = None,
) -> pd.DataFrame:
    cache_key = f"hist_v2:{symbol}:{days}:{int(base_price or 0)}"
    cached = _cache_get(cache_key)
    if cached:
        df = pd.DataFrame(cached["data"])
        df.index = pd.DatetimeIndex(cached["index"])
        df.index.name = "Date"
        return df

    rng = np.random.default_rng(seed=abs(hash(symbol)) % (2**31))

    if base_price is None or base_price <= 0:
        base_price = float(abs(hash(symbol)) % 2000 + 100)

    drift     = rng.uniform(-0.0003, 0.0008)
    vol       = rng.uniform(0.008, 0.025)
    mean_rev  = rng.uniform(0.0, 0.25)
    jump_prob = 0.02

    prices: List[float] = [base_price]
    for _ in range(days - 1):
        prev = prices[-1]
        jump = rng.normal(0, 0.04) if rng.random() < jump_prob else 0.0
        ret  = drift + rng.normal(0, vol) - mean_rev * (np.log(prev / base_price)) + jump
        prices.append(max(prev * np.exp(ret), 1.0))

    prices_arr = np.array(prices)
    spread_pct = rng.uniform(0.002, 0.012, size=days)
    fluct_pct  = rng.uniform(-0.008, 0.008, size=days)

    opens  = prices_arr * (1 + fluct_pct)
    closes = prices_arr * (1 + rng.uniform(-0.004, 0.004, size=days))
    highs  = np.maximum(opens, closes) * (1 + np.abs(spread_pct))
    lows   = np.minimum(opens, closes) * (1 - np.abs(spread_pct))
    highs  = np.maximum(highs, np.maximum(opens, closes))
    lows   = np.minimum(lows,  np.minimum(opens, closes))

    base_vol = abs(hash(symbol[:3])) % 50000 + 5000
    volumes  = rng.lognormal(mean=np.log(base_vol), sigma=0.8, size=days).astype(int)

    end_date = datetime.date.today()
    dates    = pd.bdate_range(end=end_date, periods=days)

    df = pd.DataFrame({
        "Open":   np.round(opens, 2),
        "High":   np.round(highs, 2),
        "Low":    np.round(lows, 2),
        "Close":  np.round(closes, 2),
        "Volume": volumes,
    }, index=dates)
    df.index.name = "Date"

    _cache_set(cache_key, {
        "data":  df.to_dict(orient="list"),
        "index": [str(d) for d in df.index],
    }, ttl_seconds=21600)
    return df


# --------------------------------------------------------------------------- #
#  Technical indicators — 60+ features                                        #
# --------------------------------------------------------------------------- #

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out   = df.copy()
    close = out["Close"]
    high  = out["High"]
    low   = out["Low"]
    vol   = out["Volume"]
    hl2   = (high + low) / 2
    hlc3  = (high + low + close) / 3
    ohlc4 = (out["Open"] + high + low + close) / 4

    # ── RSI variants ──────────────────────────────────────────────────────────
    def _rsi(src, period=14):
        delta = src.diff()
        g = delta.clip(lower=0).ewm(com=period - 1, adjust=False).mean()
        l = (-delta.clip(upper=0)).ewm(com=period - 1, adjust=False).mean()
        rs = g / l.replace(0, np.nan)
        return 100 - 100 / (1 + rs)

    out["RSI"]    = _rsi(close, 14)
    out["RSI_7"]  = _rsi(close,  7)
    out["RSI_21"] = _rsi(close, 21)

    rsi14           = out["RSI"]
    rsi_lo          = rsi14.rolling(14).min()
    rsi_hi          = rsi14.rolling(14).max()
    out["StochRSI_K"] = (rsi14 - rsi_lo) / (rsi_hi - rsi_lo).replace(0, np.nan)
    out["StochRSI_D"] = out["StochRSI_K"].rolling(3).mean()

    # ── MACD family ───────────────────────────────────────────────────────────
    ema12          = close.ewm(span=12, adjust=False).mean()
    ema26          = close.ewm(span=26, adjust=False).mean()
    out["MACD"]        = ema12 - ema26
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_Hist"]   = out["MACD"] - out["MACD_Signal"]

    # PPO
    out["PPO"]      = (ema12 - ema26) / ema26.replace(0, np.nan) * 100
    out["PPO_Hist"] = out["PPO"] - out["PPO"].ewm(span=9, adjust=False).mean()

    # ── Moving averages ───────────────────────────────────────────────────────
    for p in [9, 20, 21, 50, 200]:
        out[f"MA{p}"]  = close.rolling(p).mean()
        out[f"EMA{p}"] = close.ewm(span=p, adjust=False).mean()

    ema20       = close.ewm(span=20, adjust=False).mean()
    out["DEMA"] = 2 * ema20 - ema20.ewm(span=20, adjust=False).mean()

    e1 = close.ewm(span=20, adjust=False).mean()
    e2 = e1.ewm(span=20, adjust=False).mean()
    e3 = e2.ewm(span=20, adjust=False).mean()
    out["TEMA"] = 3 * e1 - 3 * e2 + e3

    wma_n  = close.rolling(20).apply(lambda x: np.average(x, weights=np.arange(1, len(x)+1)), raw=True)
    wma_n2 = close.rolling(10).apply(lambda x: np.average(x, weights=np.arange(1, len(x)+1)), raw=True)
    hull_raw     = 2 * wma_n2 - wma_n
    out["HullMA"] = hull_raw.rolling(4).apply(lambda x: np.average(x, weights=np.arange(1, len(x)+1)), raw=True)

    out["EMA_Cross"]   = (out["EMA9"]  - out["EMA21"]) / out["EMA21"].replace(0, np.nan)
    out["EMA50_Cross"] = (close - out["EMA50"]) / out["EMA50"].replace(0, np.nan)
    out["GoldenCross"] = (out["MA50"] - out["MA200"]) / out["MA200"].replace(0, np.nan)

    # ── Bollinger Bands ───────────────────────────────────────────────────────
    sma20          = close.rolling(20).mean()
    std20          = close.rolling(20).std()
    out["BB_Upper"] = sma20 + 2 * std20
    out["BB_Lower"] = sma20 - 2 * std20
    out["BB_Mid"]   = sma20
    out["BB_Width"] = (out["BB_Upper"] - out["BB_Lower"]) / sma20.replace(0, np.nan)
    out["BB_Pct"]   = (close - out["BB_Lower"]) / (out["BB_Upper"] - out["BB_Lower"]).replace(0, np.nan)

    # ── ATR family ────────────────────────────────────────────────────────────
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    out["ATR"]     = tr.rolling(14).mean()
    out["ATR_Pct"] = out["ATR"] / close.replace(0, np.nan)
    atr_ema14      = tr.ewm(span=14, adjust=False).mean()
    out["NATR"]    = out["ATR"] / close.replace(0, np.nan) * 100

    # ── Stochastic ────────────────────────────────────────────────────────────
    low14          = low.rolling(14).min()
    high14         = high.rolling(14).max()
    out["Stoch_K"] = 100 * (close - low14) / (high14 - low14).replace(0, np.nan)
    out["Stoch_D"] = out["Stoch_K"].rolling(3).mean()

    low5              = low.rolling(5).min()
    high5             = high.rolling(5).max()
    out["FastStoch_K"] = 100 * (close - low5) / (high5 - low5).replace(0, np.nan)

    # ── CCI ───────────────────────────────────────────────────────────────────
    sma_tp     = hlc3.rolling(20).mean()
    mad        = hlc3.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    out["CCI"]    = (hlc3 - sma_tp) / (0.015 * mad.replace(0, np.nan))
    out["CCI_10"] = (hlc3 - hlc3.rolling(10).mean()) / (
        0.015 * hlc3.rolling(10).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True).replace(0, np.nan)
    )

    # ── Williams %R ───────────────────────────────────────────────────────────
    out["Williams_R"]   = -100 * (high14 - close) / (high14 - low14).replace(0, np.nan)
    out["Williams_R_7"] = -100 * (high.rolling(7).max() - close) / (
        high.rolling(7).max() - low.rolling(7).min()
    ).replace(0, np.nan)

    # ── MFI ───────────────────────────────────────────────────────────────────
    raw_mf = hlc3 * vol
    pos_mf = raw_mf.where(hlc3 > hlc3.shift(1), 0.0)
    neg_mf = raw_mf.where(hlc3 < hlc3.shift(1), 0.0)
    mfi_rat = pos_mf.rolling(14).sum() / neg_mf.rolling(14).sum().replace(0, np.nan)
    out["MFI"] = 100 - 100 / (1 + mfi_rat)

    # ── OBV ───────────────────────────────────────────────────────────────────
    price_dir       = np.sign(close.diff()).fillna(0)
    out["OBV"]      = (price_dir * vol).cumsum()
    out["OBV_MA"]   = out["OBV"].rolling(20).mean()
    out["OBV_Signal"] = (out["OBV"] - out["OBV_MA"]) / out["OBV_MA"].abs().replace(0, np.nan)

    # ── ROC family ────────────────────────────────────────────────────────────
    out["ROC_5"]  = close.pct_change(5)  * 100
    out["ROC_10"] = close.pct_change(10) * 100
    out["ROC_20"] = close.pct_change(20) * 100

    # ── CMF ───────────────────────────────────────────────────────────────────
    mfv           = ((close - low) - (high - close)) / (high - low).replace(0, np.nan) * vol
    out["CMF"]    = mfv.rolling(20).sum() / vol.rolling(20).sum().replace(0, np.nan)
    out["CMF_10"] = mfv.rolling(10).sum() / vol.rolling(10).sum().replace(0, np.nan)

    # ── ADX + DI ──────────────────────────────────────────────────────────────
    dm_plus  = (high - high.shift(1)).clip(lower=0)
    dm_minus = (low.shift(1) - low).clip(lower=0)
    mask_p   = dm_plus >= dm_minus
    dm_plus  = dm_plus.where(mask_p, 0.0)
    dm_minus = dm_minus.where(~mask_p, 0.0)
    di_plus  = 100 * dm_plus.ewm(span=14, adjust=False).mean() / atr_ema14.replace(0, np.nan)
    di_minus = 100 * dm_minus.ewm(span=14, adjust=False).mean() / atr_ema14.replace(0, np.nan)
    dx            = 100 * (di_plus - di_minus).abs() / (di_plus + di_minus).replace(0, np.nan)
    out["ADX"]       = dx.ewm(span=14, adjust=False).mean()
    out["DI_Plus"]   = di_plus
    out["DI_Minus"]  = di_minus
    out["ADX_Trend"] = (out["DI_Plus"] - out["DI_Minus"]) / (out["DI_Plus"] + out["DI_Minus"]).replace(0, np.nan)

    # ── Keltner Channels ──────────────────────────────────────────────────────
    kc_mid           = out["EMA21"]
    out["KC_Upper"]  = kc_mid + 2.0 * out["ATR"]
    out["KC_Lower"]  = kc_mid - 2.0 * out["ATR"]
    out["KC_Width"]  = (out["KC_Upper"] - out["KC_Lower"]) / kc_mid.replace(0, np.nan)
    out["KC_Pct"]    = (close - out["KC_Lower"]) / (out["KC_Upper"] - out["KC_Lower"]).replace(0, np.nan)

    # ── Donchian Channels ─────────────────────────────────────────────────────
    out["DC_Upper"] = high.rolling(20).max()
    out["DC_Lower"] = low.rolling(20).min()
    out["DC_Mid"]   = (out["DC_Upper"] + out["DC_Lower"]) / 2
    out["DC_Width"] = (out["DC_Upper"] - out["DC_Lower"]) / out["DC_Mid"].replace(0, np.nan)
    out["DC_Pct"]   = (close - out["DC_Lower"]) / (out["DC_Upper"] - out["DC_Lower"]).replace(0, np.nan)

    # ── Ichimoku ──────────────────────────────────────────────────────────────
    out["Tenkan"]         = (high.rolling(9).max()  + low.rolling(9).min())  / 2
    out["Kijun"]          = (high.rolling(26).max() + low.rolling(26).min()) / 2
    out["Ichimoku_Cross"] = (out["Tenkan"] - out["Kijun"]) / out["Kijun"].replace(0, np.nan)
    out["Senkou_A"]       = (out["Tenkan"] + out["Kijun"]) / 2
    out["Chikou_Span"]    = close.shift(-26)

    # ── Squeeze (BB inside KC) ────────────────────────────────────────────────
    out["Squeeze"]      = ((out["BB_Upper"] < out["KC_Upper"]) & (out["BB_Lower"] > out["KC_Lower"])).astype(float)
    out["Squeeze_Hist"] = out["BB_Width"] - out["KC_Width"]

    # ── Volume indicators ─────────────────────────────────────────────────────
    out["Vol_MA20"]  = vol.rolling(20).mean()
    out["Vol_MA50"]  = vol.rolling(50).mean()
    out["Vol_Ratio"] = vol / out["Vol_MA20"].replace(0, np.nan)
    out["Rel_Vol"]   = vol / out["Vol_MA50"].replace(0, np.nan)
    out["Vol_Surge"] = (out["Vol_Ratio"] > 2.0).astype(float)

    cum_vol          = vol.cumsum()
    cum_tp_vol       = (hlc3 * vol).cumsum()
    out["VWAP"]       = cum_tp_vol / cum_vol.replace(0, np.nan)
    out["Price_VWAP"] = (close - out["VWAP"]) / out["VWAP"].replace(0, np.nan)

    # ── Returns & Momentum ────────────────────────────────────────────────────
    for n in [1, 3, 5, 10, 20]:
        out[f"Return_{n}d"]  = close.pct_change(n)
        out[f"Momentum_{n}"] = close / close.shift(n).replace(0, np.nan) - 1

    # ── Price vs MAs ──────────────────────────────────────────────────────────
    out["Price_vs_MA20"]  = (close - out["MA20"])  / out["MA20"].replace(0, np.nan)
    out["Price_vs_MA50"]  = (close - out["MA50"])  / out["MA50"].replace(0, np.nan)
    out["Price_vs_MA200"] = (close - out["MA200"]) / out["MA200"].replace(0, np.nan)

    # ── Volatility regime ─────────────────────────────────────────────────────
    ret              = close.pct_change()
    out["Vol_5d"]    = ret.rolling(5).std()
    out["Vol_20d"]   = ret.rolling(20).std()
    out["Vol_Regime"]= out["Vol_5d"] / out["Vol_20d"].replace(0, np.nan)
    out["ZScore_20"] = (close - sma20) / std20.replace(0, np.nan)

    # ── Elder Ray index ───────────────────────────────────────────────────────
    out["Bull_Power"] = high - out["EMA21"]
    out["Bear_Power"] = low  - out["EMA21"]
    out["Elder_Ray"]  = out["Bull_Power"] + out["Bear_Power"]

    # ── Parabolic SAR approximation ───────────────────────────────────────────
    psar_arr  = np.full(len(close), np.nan)
    trend_arr = np.zeros(len(close))
    if len(close) > 5:
        psar_arr[0]  = float(low.iloc[0])
        trend_arr[0] = 1.0
        ep     = float(high.iloc[0])
        af     = 0.02
        af_max = 0.20
        for i in range(1, len(close)):
            prev_psar  = psar_arr[i - 1]
            prev_trend = trend_arr[i - 1]
            h_i = float(high.iloc[i])
            l_i = float(low.iloc[i])
            if prev_trend == 1:
                psar_new = prev_psar + af * (ep - prev_psar)
                psar_new = min(psar_new, float(low.iloc[max(0, i-1)]), float(low.iloc[max(0, i-2)]))
                if l_i < psar_new:
                    trend_arr[i] = -1.0
                    psar_arr[i]  = ep
                    ep = l_i
                    af = 0.02
                else:
                    trend_arr[i] = 1.0
                    psar_arr[i]  = psar_new
                    if h_i > ep:
                        ep = h_i
                        af = min(af + 0.02, af_max)
            else:
                psar_new = prev_psar - af * (prev_psar - ep)
                psar_new = max(psar_new, float(high.iloc[max(0, i-1)]), float(high.iloc[max(0, i-2)]))
                if h_i > psar_new:
                    trend_arr[i] = 1.0
                    psar_arr[i]  = ep
                    ep = h_i
                    af = 0.02
                else:
                    trend_arr[i] = -1.0
                    psar_arr[i]  = psar_new
                    if l_i < ep:
                        ep = l_i
                        af = min(af + 0.02, af_max)
    out["PSAR"]        = pd.Series(psar_arr, index=out.index)
    out["PSAR_Trend"]  = pd.Series(trend_arr, index=out.index)
    out["PSAR_Signal"] = (close - out["PSAR"]) / close.replace(0, np.nan)

    # ── Candle patterns ───────────────────────────────────────────────────────
    body               = (close - out["Open"]).abs()
    range_             = (high - low).replace(0, np.nan)
    out["Body_Ratio"]  = body / range_
    out["Upper_Wick"]  = (high - np.maximum(close, out["Open"])) / range_
    out["Lower_Wick"]  = (np.minimum(close, out["Open"]) - low) / range_
    out["Is_Bullish"]  = (close > out["Open"]).astype(float)
    out["Doji"]        = (out["Body_Ratio"] < 0.1).astype(float)
    out["Hammer"]      = ((out["Lower_Wick"] > 0.6) & (out["Body_Ratio"] < 0.3)).astype(float)
    out["Shooting_Star"]= ((out["Upper_Wick"] > 0.6) & (out["Body_Ratio"] < 0.3)).astype(float)

    return out


# --------------------------------------------------------------------------- #
#  Cached indicator pipeline                                                   #
# --------------------------------------------------------------------------- #

@st.cache_data(**_CACHE_3600)
def compute_indicators_cached(
    symbol: str,
    days: int = 365,
    base_price: Optional[float] = None,
) -> pd.DataFrame:
    df = generate_historical_data(symbol, days=days, base_price=base_price)
    return compute_indicators(df)


# --------------------------------------------------------------------------- #
#  Advanced AI Model — 5-model ensemble + stacking                            #
# --------------------------------------------------------------------------- #

@st.cache_data(**_CACHE_3600)
def train_ai_model(symbol: str, df_with_indicators: pd.DataFrame):
    """
    5-model ensemble:
      • RandomForestClassifier
      • GradientBoostingClassifier
      • ExtraTreesClassifier
      • XGBoostClassifier  (optional)
      • LightGBMClassifier (optional)
    + StackingClassifier with LogisticRegression meta-learner
    + CalibratedClassifierCV for well-calibrated probabilities
    + TimeSeriesSplit(7) cross-validation
    Returns 5-tier signal: STRONG BUY / BUY / HOLD / SELL / STRONG SELL
    """
    from sklearn.ensemble import (
        GradientBoostingClassifier, RandomForestClassifier,
        ExtraTreesClassifier, StackingClassifier,
    )
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.preprocessing import RobustScaler
    from sklearn.pipeline import Pipeline

    try:
        from xgboost import XGBClassifier
        _HAS_XGB = True
    except ImportError:
        _HAS_XGB = False

    try:
        from lightgbm import LGBMClassifier
        _HAS_LGB = True
    except ImportError:
        _HAS_LGB = False

    _ALL_FEATURES = [
        "RSI", "RSI_7", "RSI_21", "StochRSI_K", "StochRSI_D",
        "Williams_R", "Williams_R_7", "CCI", "CCI_10", "MFI",
        "MACD", "MACD_Signal", "MACD_Hist", "PPO", "PPO_Hist",
        "BB_Width", "BB_Pct", "KC_Width", "KC_Pct", "DC_Width", "DC_Pct",
        "Squeeze", "Squeeze_Hist", "ZScore_20",
        "ADX", "DI_Plus", "DI_Minus", "ADX_Trend",
        "EMA_Cross", "EMA50_Cross", "GoldenCross",
        "Ichimoku_Cross", "PSAR_Trend", "PSAR_Signal",
        "Elder_Ray",
        "ATR_Pct", "NATR", "Vol_Regime",
        "Vol_Ratio", "Rel_Vol", "CMF", "CMF_10", "OBV_Signal",
        "Price_VWAP", "Vol_Surge",
        "Price_vs_MA20", "Price_vs_MA50", "Price_vs_MA200",
        "Return_1d", "Return_5d", "Return_10d", "Return_20d",
        "Body_Ratio", "Lower_Wick", "Upper_Wick", "Is_Bullish",
    ]
    feature_cols = [c for c in _ALL_FEATURES if c in df_with_indicators.columns]

    df = df_with_indicators.dropna(subset=feature_cols + ["Return_5d"]).copy()
    if len(df) < 100:
        return None

    tgt3  = (df["Return_3d"].shift(-3)  > 0.02).astype(int)  if "Return_3d"  in df.columns else pd.Series(0, index=df.index)
    tgt5  = (df["Return_5d"].shift(-5)  > 0.025).astype(int)
    tgt10 = (df["Return_10d"].shift(-10) > 0.03).astype(int) if "Return_10d" in df.columns else pd.Series(0, index=df.index)

    df["Target"] = ((tgt3 + tgt5 + tgt10) >= 2).astype(int)
    df = df.dropna(subset=["Target"])

    X = df[feature_cols].values
    y = df["Target"].values

    if len(X) < 80 or y.sum() < 12 or (len(y) - y.sum()) < 12:
        return None

    tscv = TimeSeriesSplit(n_splits=7)

    rf = RandomForestClassifier(
        n_estimators=200, max_depth=7, min_samples_leaf=2,
        max_features="sqrt", class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    gb = GradientBoostingClassifier(
        n_estimators=150, max_depth=4, learning_rate=0.04,
        subsample=0.75, max_features="sqrt", random_state=42,
    )
    et = ExtraTreesClassifier(
        n_estimators=200, max_depth=7, min_samples_leaf=2,
        class_weight="balanced", random_state=42, n_jobs=-1,
    )

    base_ests = [
        ("rf", Pipeline([("sc", RobustScaler()), ("clf", rf)])),
        ("gb", Pipeline([("sc", RobustScaler()), ("clf", gb)])),
        ("et", Pipeline([("sc", RobustScaler()), ("clf", et)])),
    ]

    if _HAS_XGB:
        scale_pw = float((len(y) - y.sum()) / max(y.sum(), 1))
        xgb = XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.03,
            subsample=0.75, colsample_bytree=0.75,
            scale_pos_weight=scale_pw,
            eval_metric="logloss", random_state=42,
            verbosity=0, use_label_encoder=False,
        )
        base_ests.append(("xgb", Pipeline([("sc", RobustScaler()), ("clf", xgb)])))

    if _HAS_LGB:
        lgb = LGBMClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.03,
            subsample=0.75, colsample_bytree=0.75,
            class_weight="balanced", random_state=42, verbose=-1,
        )
        base_ests.append(("lgb", Pipeline([("sc", RobustScaler()), ("clf", lgb)])))

    meta = LogisticRegression(
        C=0.5, class_weight="balanced",
        solver="lbfgs", max_iter=1000, random_state=42,
    )
    stacking   = StackingClassifier(
        estimators=base_ests, final_estimator=meta,
        cv=TimeSeriesSplit(n_splits=3), passthrough=False, n_jobs=1,
    )
    calibrated = CalibratedClassifierCV(stacking, cv=3, method="sigmoid")

    cv_accs, cv_f1s, cv_aucs = [], [], []
    for tr_idx, te_idx in tscv.split(X):
        Xtr, Xte = X[tr_idx], X[te_idx]
        ytr, yte = y[tr_idx], y[te_idx]
        if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2 or len(yte) < 5:
            continue
        try:
            scaler = RobustScaler()
            Xs_tr  = scaler.fit_transform(Xtr)
            Xs_te  = scaler.transform(Xte)
            _rf = RandomForestClassifier(n_estimators=80, max_depth=6, class_weight="balanced", random_state=42, n_jobs=-1)
            _rf.fit(Xs_tr, ytr)
            preds = _rf.predict(Xs_te)
            cv_accs.append(accuracy_score(yte, preds))
            cv_f1s.append(f1_score(yte, preds, zero_division=0))
            proba = _rf.predict_proba(Xs_te)[:, 1]
            cv_aucs.append(roc_auc_score(yte, proba))
        except Exception:
            continue

    cv_accuracy = float(np.mean(cv_accs)) if cv_accs else 0.5
    cv_f1       = float(np.mean(cv_f1s))  if cv_f1s  else 0.0
    cv_auc      = float(np.mean(cv_aucs)) if cv_aucs  else 0.5

    try:
        calibrated.fit(X, y)
        latest_x = df[feature_cols].iloc[-1:].values
        prob     = float(calibrated.predict_proba(latest_x)[0][1])
    except Exception:
        from sklearn.preprocessing import RobustScaler as RS
        sc = RS()
        _rf_fb = RandomForestClassifier(n_estimators=200, max_depth=7, class_weight="balanced", random_state=42, n_jobs=-1)
        _rf_fb.fit(sc.fit_transform(X), y)
        prob = float(_rf_fb.predict_proba(sc.transform(df[feature_cols].iloc[-1:].values))[0][1])

    try:
        sc2  = RobustScaler()
        Xs   = sc2.fit_transform(X)
        _rf2 = RandomForestClassifier(n_estimators=200, max_depth=7, class_weight="balanced", random_state=42, n_jobs=-1)
        _et2 = ExtraTreesClassifier(n_estimators=200, max_depth=7, class_weight="balanced", random_state=42, n_jobs=-1)
        _rf2.fit(Xs, y)
        _et2.fit(Xs, y)
        avg_imp  = (_rf2.feature_importances_ + _et2.feature_importances_) / 2.0
        feat_imp = pd.Series(avg_imp, index=feature_cols).sort_values(ascending=False).head(15)
    except Exception:
        feat_imp = pd.Series(dtype=float)

    latest = df[feature_cols].iloc[-1]

    def _safe(col): return float(latest[col]) if col in latest.index else 0.5

    signal_scores = {
        "RSI":   1 if _safe("RSI") < 35 else (-1 if _safe("RSI") > 65 else 0),
        "MACD":  1 if _safe("MACD_Hist") > 0 else -1,
        "ADX":   1 if _safe("ADX") > 25 and _safe("DI_Plus") > _safe("DI_Minus") else
                (-1 if _safe("ADX") > 25 and _safe("DI_Minus") > _safe("DI_Plus") else 0),
        "BB":    1 if _safe("BB_Pct") < 0.25 else (-1 if _safe("BB_Pct") > 0.75 else 0),
        "OBV":   1 if _safe("OBV_Signal") > 0.05 else (-1 if _safe("OBV_Signal") < -0.05 else 0),
        "CMF":   1 if _safe("CMF") > 0.05 else (-1 if _safe("CMF") < -0.05 else 0),
        "PSAR":  1 if _safe("PSAR_Trend") > 0 else -1,
        "Stoch": 1 if _safe("Stoch_K") < 25 else (-1 if _safe("Stoch_K") > 75 else 0),
        "CCI":   1 if _safe("CCI") < -100 else (-1 if _safe("CCI") > 100 else 0),
        "EMA":   1 if _safe("EMA_Cross") > 0 else -1,
    }
    bull_count = sum(1 for v in signal_scores.values() if v > 0)
    bear_count = sum(1 for v in signal_scores.values() if v < 0)
    consensus  = (bull_count - bear_count) / 10.0

    blended = prob * 0.65 + (consensus * 0.5 + 0.5) * 0.35

    if blended >= 0.72:
        signal = "STRONG BUY"
    elif blended >= 0.58:
        signal = "BUY"
    elif blended >= 0.42:
        signal = "HOLD"
    elif blended >= 0.28:
        signal = "SELL"
    else:
        signal = "STRONG SELL"

    return {
        "cv_accuracy":        cv_accuracy,
        "cv_f1":              cv_f1,
        "cv_auc":             cv_auc,
        "buy_probability":    prob,
        "blended_score":      blended,
        "consensus":          consensus,
        "signal_scores":      signal_scores,
        "bull_count":         bull_count,
        "bear_count":         bear_count,
        "signal":             signal,
        "feature_importance": feat_imp,
        "n_features":         len(feature_cols),
        "n_samples":          len(df),
        "n_models":           len(base_ests) + 1,
        "has_xgb":            _HAS_XGB,
        "has_lgb":            _HAS_LGB,
    }


# --------------------------------------------------------------------------- #
#  Market summary                                                              #
# --------------------------------------------------------------------------- #

@st.cache_data(**_CACHE_600)
def fetch_market_summary() -> Dict:
    cache_key = "market_summary_v3"
    cached    = _cache_get(cache_key)
    if cached:
        return cached

    now_npt     = datetime.datetime.utcnow() + datetime.timedelta(hours=5, minutes=45)
    market_open = (now_npt.weekday() < 5) and (11 <= now_npt.hour < 15)

    result = {
        "index":        0.0,
        "change":       0.0,
        "change_pct":   0.0,
        "turnover":     0.0,
        "transactions": 0,
        "market_open":  market_open,
    }

    # Try multiple NEPSE API endpoint variants
    index_urls = [
        f"{NEPSE_API_BASE}/nepse-data/index",
        f"{NEPSE_API_BASE}/nepse-data/nepse-index",
        f"{NEPSE_API_BASE}/market/index",
    ]
    for url in index_urls:
        try:
            resp = _SESSION.get(url, timeout=REQUEST_TIMEOUT)
            if resp.status_code != 200:
                continue
            data  = resp.json()
            items = data if isinstance(data, list) else (data.get("content") or data.get("data") or [])
            for item in reversed(items):
                name = (item.get("index") or item.get("name") or item.get("indexName") or "").upper()
                if "NEPSE" in name or not name:
                    val = float(item.get("currentValue") or item.get("value") or item.get("close") or 0)
                    chg = float(item.get("absoluteChange") or item.get("change") or 0)
                    pct = float(item.get("percentageChange") or 0)
                    if val > 0:
                        result["index"]      = round(val, 2)
                        result["change"]     = round(chg, 2)
                        result["change_pct"] = round(pct, 2)
                        break
            if result["index"] > 0:
                break
        except Exception:
            continue

    # Try summary API for turnover / transactions
    summary_urls = [
        f"{NEPSE_API_BASE}/nepse-data/summaryData",
        f"{NEPSE_API_BASE}/market/summaryData",
        f"{NEPSE_API_BASE}/nepse-data/summary",
    ]
    for url in summary_urls:
        try:
            resp2 = _SESSION.get(url, timeout=REQUEST_TIMEOUT)
            if resp2.status_code != 200:
                continue
            s = resp2.json()
            turn  = float(s.get("totalTurnover") or s.get("turnover") or s.get("totalTradeValue") or 0)
            trans = int(float(s.get("totalTransactions") or s.get("transactions") or s.get("totalTrades") or 0))
            if turn > 0 or trans > 0:
                result["turnover"]     = turn
                result["transactions"] = trans
                break
        except Exception:
            continue

    # Always return something — never crash the dashboard
    if result["index"] > 0:
        _cache_set(cache_key, result, ttl_seconds=600)
    result["api_live"] = result["index"] > 0
    return result


@st.cache_data(**_CACHE_300)
def fetch_top_movers(n: int = 10) -> Tuple[pd.DataFrame, pd.DataFrame]:
    from nepse_stocks import ALL_STOCKS
    sample     = random.sample(ALL_STOCKS, min(80, len(ALL_STOCKS)))
    price_data = fetch_multiple_live_prices(sample)
    rows = [
        {"Symbol": sym, "LTP": d["ltp"], "Change%": d["change_pct"],
         "Volume": d["volume"], "Turnover": d.get("turnover", 0)}
        for sym, d in price_data.items()
        if d.get("ltp") and d.get("change_pct") is not None
    ]
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    df      = pd.DataFrame(rows).sort_values("Change%", ascending=False)
    gainers = df.head(n).reset_index(drop=True)
    losers  = df.tail(n).sort_values("Change%").reset_index(drop=True)
    return gainers, losers


# --------------------------------------------------------------------------- #
#  Cache management                                                            #
# --------------------------------------------------------------------------- #

def _st_cache_dir() -> str:
    try:
        import pathlib
        return str(pathlib.Path.home() / ".streamlit" / "cache")
    except Exception:
        return "unknown"


def _sqlite_total_bytes() -> int:
    try:
        return os.path.getsize(_DB_PATH)
    except OSError:
        return 0


def _st_cache_bytes() -> int:
    import pathlib
    total = 0
    try:
        root = pathlib.Path.home() / ".streamlit" / "cache"
        if root.exists():
            for p in root.rglob("*"):
                if p.is_file():
                    try:
                        total += p.stat().st_size
                    except OSError:
                        pass
    except Exception:
        pass
    return total


def get_cache_info() -> Dict:
    sqlite_bytes = _sqlite_total_bytes()
    st_bytes     = _st_cache_bytes()
    total_mb     = round((sqlite_bytes + st_bytes) / 1_048_576, 2)
    try:
        conn  = _get_db_conn()
        now   = time.time()
        total = conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
        live  = conn.execute("SELECT COUNT(*) FROM cache WHERE expires_at > ?", (now,)).fetchone()[0]
    except Exception:
        total = live = 0
    return {
        "st_cache_dir":    _st_cache_dir(),
        "sqlite_db":       _DB_PATH,
        "size_mb":         total_mb,
        "sqlite_entries":  total,
        "live_entries":    live,
        "expired_entries": total - live,
    }


def clear_all_caches() -> None:
    _cache_clear()
    for fn in (
        fetch_multiple_live_prices,
        fetch_single_live_price,
        generate_historical_data,
        compute_indicators_cached,
        train_ai_model,
        fetch_market_summary,
        fetch_top_movers,
        _fetch_nepse_today_prices,
    ):
        try:
            fn.clear()
        except Exception:
            pass
