#!/usr/bin/env python3
"""
Cycle 0 Validation Harness — Forward Outcomes Backfill

For every analysis snapshot in Supabase that doesn't yet have forward
outcomes, fetches the actual price at +6h/+24h/+72h and computes
realized returns and volatility.

Usage:
    python scripts/backfill_outcomes.py              # backfill all unfilled snapshots
    python scripts/backfill_outcomes.py --dry-run    # show what would be computed
    python scripts/backfill_outcomes.py --since 2026-06-01  # only process snapshots after date

Environment variables required:
    SUPABASE_URL, SUPABASE_KEY
    TWELVEDATA_API_KEY (optional, for Gold data)

Data sources for forward price lookups:
    BTC: Binance klines API (no auth, fetches by startTime)
    Gold: Twelve Data (API key) → yfinance fallback
"""

import argparse
import logging
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.persistence import _get_client
from src.data_fetcher import _request_with_retry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("backfill")

# Forward windows in hours
FORWARD_WINDOWS = [6, 24, 72]


def fetch_btc_price_at(target_time: datetime) -> Optional[float]:
    """
    Fetch BTC price at a specific time from Binance.
    Uses 1h klines and finds the candle that contains target_time.
    """
    # Fetch a small window around the target time
    start_ms = int((target_time - timedelta(hours=2)).timestamp() * 1000)
    end_ms = int((target_time + timedelta(hours=2)).timestamp() * 1000)

    url = "https://api.binance.com/api/v3/klines"
    params = {
        "symbol": "BTCUSDT",
        "interval": "1h",
        "startTime": start_ms,
        "endTime": end_ms,
        "limit": 10,
    }

    try:
        resp = _request_with_retry(url, params=params)
        if resp is None:
            return None

        data = resp.json()
        if not data:
            return None

        # Find the candle closest to target_time
        target_ms = int(target_time.timestamp() * 1000)
        best_candle = None
        best_diff = float("inf")

        for candle in data:
            candle_time = candle[0]
            diff = abs(candle_time - target_ms)
            if diff < best_diff:
                best_diff = diff
                best_candle = candle

        if best_candle and best_diff < 2 * 3600 * 1000:  # within 2 hours
            return float(best_candle[4])  # Close price

        return None
    except Exception as e:
        logger.warning(f"Binance price lookup failed for {target_time}: {e}")
        return None


def fetch_gold_price_at(target_time: datetime) -> Optional[float]:
    """
    Fetch Gold price at a specific time from Twelve Data or yfinance.
    """
    from src.data_fetcher import TWELVEDATA_API_KEY

    if TWELVEDATA_API_KEY:
        # Try Twelve Data: fetch 1h data around the target time
        url = "https://api.twelvedata.com/time_series"
        params = {
            "symbol": "XAU/USD",
            "interval": "1h",
            "outputsize": 10,
            "apikey": TWELVEDATA_API_KEY,
            "start_date": (target_time - timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S"),
            "end_date": (target_time + timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S"),
            "format": "JSON",
        }

        try:
            resp = _request_with_retry(url, params=params)
            if resp is not None:
                data = resp.json()
                values = data.get("values", [])
                if values:
                    # Find closest candle
                    best_close = None
                    best_diff = float("inf")
                    for v in values:
                        candle_time = datetime.strptime(v["datetime"], "%Y-%m-%d %H:%M:%S")
                        diff = abs((candle_time - target_time).total_seconds())
                        if diff < best_diff:
                            best_diff = diff
                            best_close = float(v["close"])

                    if best_close and best_diff < 2 * 3600:
                        return best_close
        except Exception as e:
            logger.warning(f"Twelve Data price lookup failed for {target_time}: {e}")

    # Fallback: yfinance daily data (less precise but works)
    try:
        import yfinance as yf
        import pandas as pd
        ticker = yf.Ticker("GC=F")
        hist = ticker.history(
            start=(target_time - timedelta(days=1)).strftime("%Y-%m-%d"),
            end=(target_time + timedelta(days=2)).strftime("%Y-%m-%d"),
            interval="1h",
        )
        if not hist.empty:
            hist.index = pd.to_datetime(hist.index)
            # Find closest candle
            time_diffs = abs(hist.index - target_time)
            closest_idx = time_diffs.argmin()
            if time_diffs[closest_idx] < timedelta(hours=3):
                return float(hist.iloc[closest_idx]["Close"])
    except Exception as e:
        logger.warning(f"yfinance price lookup failed for {target_time}: {e}")

    return None


def compute_realized_volatility(prices: list[float]) -> float:
    """
    Compute annualized realized volatility from a series of prices.
    Uses log returns, annualized by sqrt(8760) for hourly data.
    """
    if len(prices) < 2:
        return float("nan")

    log_returns = [math.log(prices[i] / prices[i - 1]) for i in range(1, len(prices)) if prices[i - 1] > 0]
    if len(log_returns) < 2:
        return float("nan")

    hourly_vol = np.std(log_returns, ddof=1)
    annualized_vol = hourly_vol * math.sqrt(8760)  # 8760 hours/year
    return round(annualized_vol, 6)


def fetch_prices_in_window(
    symbol: str,
    start_time: datetime,
    end_time: datetime,
) -> list[float]:
    """
    Fetch all hourly close prices between start_time and end_time.
    Used for computing realized volatility.
    """
    prices = []

    if "BTC" in symbol.upper():
        start_ms = int(start_time.timestamp() * 1000)
        end_ms = int(end_time.timestamp() * 1000)

        url = "https://api.binance.com/api/v3/klines"
        params = {
            "symbol": "BTCUSDT",
            "interval": "1h",
            "startTime": start_ms,
            "endTime": end_ms,
            "limit": 1000,
        }

        try:
            resp = _request_with_retry(url, params=params)
            if resp is not None:
                data = resp.json()
                prices = [float(c[4]) for c in data]  # Close prices
        except Exception as e:
            logger.warning(f"Binance window fetch failed: {e}")

    else:
        # Gold: Twelve Data or yfinance
        from src.data_fetcher import TWELVEDATA_API_KEY

        if TWELVEDATA_API_KEY:
            url = "https://api.twelvedata.com/time_series"
            params = {
                "symbol": "XAU/USD",
                "interval": "1h",
                "outputsize": 100,
                "apikey": TWELVEDATA_API_KEY,
                "start_date": start_time.strftime("%Y-%m-%d %H:%M:%S"),
                "end_date": end_time.strftime("%Y-%m-%d %H:%M:%S"),
                "format": "JSON",
            }
            try:
                resp = _request_with_retry(url, params=params)
                if resp is not None:
                    data = resp.json()
                    values = data.get("values", [])
                    if values:
                        prices = [float(v["close"]) for v in reversed(values)]
            except Exception as e:
                logger.warning(f"Twelve Data window fetch failed: {e}")

        if not prices:
            try:
                import yfinance as yf
                import pandas as pd
                ticker = yf.Ticker("GC=F")
                hist = ticker.history(
                    start=start_time.strftime("%Y-%m-%d"),
                    end=(end_time + timedelta(days=1)).strftime("%Y-%m-%d"),
                    interval="1h",
                )
                if not hist.empty:
                    hist.index = pd.to_datetime(hist.index)
                    mask = (hist.index >= start_time) & (hist.index <= end_time)
                    prices = hist.loc[mask, "Close"].tolist()
            except Exception as e:
                logger.warning(f"yfinance window fetch failed: {e}")

    return prices


def process_snapshot(
    snapshot_time: str,
    symbol: str,
    snapshot_price: float,
    fetch_price_fn,
    dry_run: bool = False,
) -> dict:
    """
    Compute forward outcomes for a single snapshot.
    Returns dict with return_6h, return_24h, return_72h, vol_6h, vol_24h, vol_72h.
    """
    ts = datetime.fromisoformat(snapshot_time.replace("Z", "+00:00"))
    now = datetime.now(timezone.utc)

    result = {
        "snapshot_time": snapshot_time,
        "symbol": symbol,
        "price_at_6h": None,
        "price_at_24h": None,
        "price_at_72h": None,
        "return_6h": None,
        "return_24h": None,
        "return_72h": None,
        "vol_6h": None,
        "vol_24h": None,
        "vol_72h": None,
        "filled_at": now.isoformat(),
        "data_quality": "complete",
    }

    available_windows = []

    for hours in FORWARD_WINDOWS:
        target_time = ts + timedelta(hours=hours)

        # Skip if the target time is in the future
        if target_time > now:
            result["data_quality"] = f"partial_{hours}h"
            continue

        if dry_run:
            logger.info(f"  [DRY RUN] Would fetch {symbol} price at {target_time}")
            available_windows.append(hours)
            continue

        price = fetch_price_fn(target_time)
        if price is None:
            logger.warning(f"  Could not fetch {symbol} price at {target_time}")
            result["data_quality"] = f"partial_{hours}h"
            continue

        result[f"price_at_{hours}h"] = round(price, 2)
        if snapshot_price > 0:
            result[f"return_{hours}h"] = round((price / snapshot_price - 1) * 100, 4)

        available_windows.append(hours)

    # Compute realized volatility for available windows
    if not dry_run:
        for hours in available_windows:
            window_start = ts + timedelta(hours=1)  # start 1h after snapshot
            window_end = ts + timedelta(hours=hours)
            prices_in_window = fetch_prices_in_window(symbol, window_start, window_end)

            if prices_in_window:
                vol = compute_realized_volatility(prices_in_window)
                result[f"vol_{hours}h"] = round(vol, 6) if not math.isnan(vol) else None

    if not available_windows:
        result["data_quality"] = "no_forward_data"

    return result


def backfill(dry_run: bool = False, since: Optional[str] = None):
    """
    Main backfill loop. Reads unfilled snapshots from Supabase,
    computes forward outcomes, and upserts results.
    """
    client = _get_client()
    if client is None:
        logger.error("Supabase not configured. Set SUPABASE_URL and SUPABASE_KEY.")
        sys.exit(1)

    # Step 1: Get snapshots that don't have outcomes yet
    # First, get all snapshot times from market_analysis
    query = client.table("market_analysis").select("time, symbol, price")
    if since:
        query = query.gte("time", since)
    query = query.order("time", desc=False)

    try:
        result = query.execute()
        snapshots = result.data if result.data else []
    except Exception as e:
        logger.error(f"Failed to query market_analysis: {e}")
        sys.exit(1)

    if not snapshots:
        logger.info("No snapshots found in market_analysis table.")
        return

    logger.info(f"Found {len(snapshots)} snapshots to check")

    # Step 2: Check which ones already have outcomes
    try:
        existing = client.table("run_outcomes").select("snapshot_time, symbol").execute()
        existing_keys = set()
        if existing.data:
            existing_keys = {(r["snapshot_time"], r["symbol"]) for r in existing.data}
    except Exception as e:
        logger.warning(f"Could not query existing outcomes (table may not exist): {e}")
        existing_keys = set()

    # Step 3: Process unfilled snapshots
    unfilled = [
        s for s in snapshots
        if (s["time"], s["symbol"]) not in existing_keys
    ]

    if not unfilled:
        logger.info("All snapshots already have outcomes. Nothing to backfill.")
        return

    logger.info(f"Processing {len(unfilled)} unfilled snapshots...")

    processed = 0
    errors = 0

    for snapshot in unfilled:
        symbol = snapshot["symbol"]
        snapshot_time = snapshot["time"]
        snapshot_price = float(snapshot["price"]) if snapshot["price"] else 0.0

        if snapshot_price <= 0:
            logger.warning(f"  Skipping {symbol} at {snapshot_time}: invalid price {snapshot_price}")
            errors += 1
            continue

        # Choose the right price fetcher
        if "BTC" in symbol.upper():
            fetch_fn = fetch_btc_price_at
        else:
            fetch_fn = fetch_gold_price_at

        try:
            outcome = process_snapshot(
                snapshot_time=snapshot_time,
                symbol=symbol,
                snapshot_price=snapshot_price,
                fetch_price_fn=fetch_fn,
                dry_run=dry_run,
            )

            if dry_run:
                logger.info(f"  [DRY RUN] {symbol} at {snapshot_time}: quality={outcome['data_quality']}")
            else:
                # Upsert to run_outcomes
                client.table("run_outcomes").upsert(outcome).execute()
                logger.info(
                    f"  {symbol} at {snapshot_time}: "
                    f"return_6h={outcome['return_6h']}, "
                    f"return_24h={outcome['return_24h']}, "
                    f"return_72h={outcome['return_72h']}, "
                    f"quality={outcome['data_quality']}"
                )

            processed += 1

        except Exception as e:
            logger.error(f"  Error processing {symbol} at {snapshot_time}: {e}")
            errors += 1

    logger.info(f"Backfill complete: {processed} processed, {errors} errors")


def main():
    parser = argparse.ArgumentParser(
        description="Cycle 0 backfill: compute forward outcomes for analysis snapshots"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be computed without writing to Supabase",
    )
    parser.add_argument(
        "--since",
        type=str,
        default=None,
        help="Only process snapshots after this date (YYYY-MM-DD)",
    )
    args = parser.parse_args()

    logger.info(f"Starting backfill (dry_run={args.dry_run}, since={args.since})")
    backfill(dry_run=args.dry_run, since=args.since)


if __name__ == "__main__":
    main()
