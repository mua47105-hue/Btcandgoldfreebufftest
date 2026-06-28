"""
Market Data Fetcher
Fetches OHLCV data for BTC/USD and Gold (XAU/USD).

Primary sources (no scraping, stable APIs):
  - BTC: Binance public REST API (no auth, high rate limits)
  - Gold: Twelve Data (API key, 800 req/day free)

Fallback sources:
  - Both: yfinance (unofficial, rate-limited, prone to blocks)

Also fetches the Crypto Fear & Greed Index.

Includes retry/backoff and GC=F weekend/gap data quality filtering.
"""
import logging
import time
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import requests

from src.config import (
    BTC_BINANCE,
    GOLD_SYMBOL,
    GOLD_TWELVEDATA,
    TWELVEDATA_API_KEY,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Retry/backoff helper
# ─────────────────────────────────────────────────────────────
def _request_with_retry(
    url: str,
    params: dict = None,
    max_retries: int = 3,
    base_delay: float = 2.0,
    timeout: int = 20,
) -> Optional[requests.Response]:
    """Make an HTTP GET with exponential backoff on failure."""
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if resp.status_code == 429:
                retry_after = int(resp.headers.get("Retry-After", base_delay * (2 ** attempt)))
                logger.warning(f"Rate limited (429). Retrying in {retry_after}s (attempt {attempt+1}/{max_retries})")
                time.sleep(retry_after)
                continue
            resp.raise_for_status()
            return resp
        except requests.exceptions.RequestException as e:
            delay = base_delay * (2 ** attempt)
            logger.warning(f"Request failed: {e}. Retrying in {delay:.1f}s (attempt {attempt+1}/{max_retries})")
            time.sleep(delay)
    logger.error(f"All {max_retries} retries failed for {url}")
    return None


# ─────────────────────────────────────────────────────────────
# Binance — Primary BTC data source (no auth, stable)
# ─────────────────────────────────────────────────────────────
def _fetch_binance_klines(
    symbol: str = "BTCUSDT",
    interval: str = "1h",
    limit: int = 1000,
) -> pd.DataFrame:
    """
    Fetch OHLCV klines from Binance public API.
    No authentication required. Weight: 2 per request.
    Supports: 1m, 5m, 15m, 1h, 4h, 1d, 1w, 1M
    """
    url = "https://api.binance.com/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}

    resp = _request_with_retry(url, params=params)
    if resp is None:
        return pd.DataFrame()

    data = resp.json()
    if not data:
        return pd.DataFrame()

    df = pd.DataFrame(data, columns=[
        "open_time", "Open", "High", "Low", "Close", "Volume",
        "close_time", "quote_vol", "trades", "taker_buy_base",
        "taker_buy_quote", "ignore",
    ])
    df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    df.index = pd.to_datetime([d[0] for d in data], unit="ms")
    df.index.name = "Datetime"
    return df


# ─────────────────────────────────────────────────────────────
# Twelve Data — Primary Gold data source (API key, 800/day)
# ─────────────────────────────────────────────────────────────
def _fetch_twelvedata(
    symbol: str = "XAU/USD",
    interval: str = "1h",
    outputsize: int = 500,
) -> pd.DataFrame:
    """
    Fetch OHLCV data from Twelve Data free tier.
    800 requests/day, 8 requests/minute.
    """
    if not TWELVEDATA_API_KEY:
        logger.info("Twelve Data API key not configured, skipping")
        return pd.DataFrame()

    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": TWELVEDATA_API_KEY,
        "format": "JSON",
    }

    resp = _request_with_retry(url, params=params)
    if resp is None:
        return pd.DataFrame()

    data = resp.json()
    if data.get("status") == "error":
        logger.error(f"Twelve Data error: {data.get('message', 'Unknown')}")
        return pd.DataFrame()

    values = data.get("values", [])
    if not values:
        return pd.DataFrame()

    df = pd.DataFrame(values)
    df = df.rename(columns={"datetime": "Datetime"})
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.set_index("Datetime").sort_index()
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    df.columns = ["Open", "High", "Low", "Close", "Volume"]
    return df


# ─────────────────────────────────────────────────────────────
# yfinance — Fallback data source (unofficial, scraped)
# ─────────────────────────────────────────────────────────────
def _fetch_yfinance(symbol: str, interval: str = "1h", period: str = "60d") -> pd.DataFrame:
    """
    Fetch OHLCV from Yahoo Finance (yfinance).
    WARNING: Unofficial scraped API, prone to rate-limiting and IP blocks.
    Used as fallback only.
    """
    try:
        import yfinance as yf
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, interval=interval)
        if df.empty:
            logger.warning(f"yfinance returned no data for {symbol}")
            return pd.DataFrame()
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        return df
    except Exception as e:
        logger.error(f"yfinance failed for {symbol}: {e}")
        return pd.DataFrame()


# ─────────────────────────────────────────────────────────────
# GC=F Data Quality Filter
# ─────────────────────────────────────────────────────────────
def _filter_gold_data_quality(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter out malformed bars from Gold futures data.
    GC=F has weekend closures and daily settlement gaps that produce
    zero-volume or zero-range candles — these create false signals
    in BB-squeeze and price-extreme checks.
    """
    if df.empty:
        return df

    original_len = len(df)

    # Remove bars with zero volume (weekends, holidays, gaps)
    if "Volume" in df.columns:
        df = df[df["Volume"] > 0]

    # Remove bars where High == Low (no trading range — stale data)
    df = df[df["High"] != df["Low"]]

    # Remove bars with zero or negative prices
    df = df[(df["Close"] > 0) & (df["Open"] > 0)]

    removed = original_len - len(df)
    if removed > 0:
        logger.info(f"Gold data quality filter: removed {removed}/{original_len} malformed bars")

    return df


# ─────────────────────────────────────────────────────────────
# Public API — Unified data fetching with fallback chain
# ─────────────────────────────────────────────────────────────
def fetch_btc_ohlcv(interval: str = "1h", limit: int = 500) -> pd.DataFrame:
    """
    Fetch BTC/USD OHLCV data.
    Primary: Binance public API (no auth, stable, real-time)
    Fallback: yfinance (unofficial)
    """
    # Map interval names for Binance (same format)
    df = _fetch_binance_klines("BTCUSDT", interval=interval, limit=limit)
    if not df.empty:
        logger.info(f"BTC data fetched from Binance: {len(df)} bars ({interval})")
        return df

    # Fallback to yfinance
    logger.warning("Binance failed, falling back to yfinance for BTC")
    period_map = {"1h": "60d", "4h": "60d", "1d": "90d"}
    period = period_map.get(interval, "60d")
    return _fetch_yfinance("BTC-USD", interval=interval, period=period)


def fetch_gold_ohlcv(interval: str = "1h", limit: int = 500) -> pd.DataFrame:
    """
    Fetch Gold (XAU/USD) OHLCV data.
    Primary: Twelve Data (API key, 800 req/day)
    Fallback: yfinance GC=F (unofficial, with data quality filtering)
    """
    df = _fetch_twelvedata("XAU/USD", interval=interval, outputsize=limit)
    if not df.empty:
        df = _filter_gold_data_quality(df)
        logger.info(f"Gold data fetched from Twelve Data: {len(df)} bars ({interval})")
        return df

    # Fallback to yfinance
    logger.warning("Twelve Data unavailable, falling back to yfinance for Gold")
    period_map = {"1h": "60d", "4h": "60d", "1d": "90d"}
    period = period_map.get(interval, "60d")
    df = _fetch_yfinance(GOLD_SYMBOL, interval=interval, period=period)
    if not df.empty:
        df = _filter_gold_data_quality(df)
    return df


# Legacy function names for backward compatibility
def fetch_ohlcv(symbol: str, interval: str = "1h", period: str = "60d") -> pd.DataFrame:
    """Legacy wrapper — routes to the appropriate primary source."""
    if "BTC" in symbol.upper():
        return fetch_btc_ohlcv(interval=interval)
    elif symbol in ("GC=F", "XAU/USD", "GOLD"):
        return fetch_gold_ohlcv(interval=interval)
    else:
        return _fetch_yfinance(symbol, interval=interval, period=period)


def fetch_btc_daily(days: int = 90) -> pd.DataFrame:
    """Fetch daily BTC data for correlation analysis."""
    return fetch_btc_ohlcv(interval="1d", limit=days)


def fetch_gold_daily(days: int = 90) -> pd.DataFrame:
    """Fetch daily Gold data for correlation analysis."""
    return fetch_gold_ohlcv(interval="1d", limit=days)


# ─────────────────────────────────────────────────────────────
# Fear & Greed Index
# ─────────────────────────────────────────────────────────────
def fetch_fear_greed_index(limit: int = 30) -> dict:
    """
    Fetch the Crypto Fear & Greed Index from alternative.me.

    Returns:
        dict with keys: value (0-100), classification, timestamp, history
    """
    url = f"https://api.alternative.me/fng/?limit={limit}&format=json"
    resp = _request_with_retry(url)
    if resp is None:
        return {"value": 50, "classification": "Neutral", "timestamp": 0, "history": []}

    try:
        data = resp.json()
        if data.get("data"):
            latest = data["data"][0]
            return {
                "value": int(latest["value"]),
                "classification": latest["value_classification"],
                "timestamp": int(latest["timestamp"]),
                "history": [
                    {"value": int(d["value"]), "timestamp": int(d["timestamp"])}
                    for d in data["data"]
                ],
            }
        return {"value": 50, "classification": "Neutral", "timestamp": 0, "history": []}
    except Exception as e:
        logger.error(f"Failed to parse Fear & Greed response: {e}")
        return {"value": 50, "classification": "Neutral", "timestamp": 0, "history": []}
