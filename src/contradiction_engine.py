"""
Contradiction Detection Engine
Identifies contradicting market situations across 7 strategies.
Each strategy returns a score (0.0–1.0) and a human-readable description.
"""
import logging
import threading
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pandas_ta as ta

from src.config import WEIGHTS

logger = logging.getLogger(__name__)


@dataclass
class ContradictionResult:
    """Result from a single contradiction strategy."""
    name: str
    triggered: bool
    score: float  # 0.0 to 1.0
    description: str
    details: dict = field(default_factory=dict)


@dataclass
class AnalysisSnapshot:
    """Complete analysis result for an asset."""
    asset: str
    timestamp: str
    current_price: float
    conflict_score: int  # 0–100 composite
    contradictions: list  # List[ContradictionResult]
    fear_greed: dict
    summary: str = ""


# ─────────────────────────────────────────────────────────────
# Strategy 1: Price-RSI Divergence
# ─────────────────────────────────────────────────────────────
def detect_price_rsi_divergence(df: pd.DataFrame) -> ContradictionResult:
    """
    Detect when price makes a new high/low but RSI does not confirm.
    Uses 4H data with RSI(14) and 15-period lookback.
    """
    name = "Price-RSI Divergence"
    if len(df) < 30:
        return ContradictionResult(name, False, 0.0, "Insufficient data", {})

    try:
        close = df["Close"]
        rsi = ta.rsi(close, length=14)
        if rsi is None or rsi.dropna().empty:
            return ContradictionResult(name, False, 0.0, "RSI calculation failed", {})

        # Get recent values (last 15 bars)
        recent_close = close.iloc[-15:]
        recent_rsi = rsi.iloc[-15:]
        valid_rsi = recent_rsi.dropna()
        if len(valid_rsi) < 5:
            return ContradictionResult(name, False, 0.0, "Insufficient RSI data", {})

        current_price = close.iloc[-1]
        current_rsi = rsi.iloc[-1]
        max_price = recent_close.max()
        min_price = recent_close.min()
        max_rsi = valid_rsi.max()
        min_rsi = valid_rsi.min()

        # Bearish divergence: price at highs, RSI falling
        price_at_highs = current_price >= max_price * 0.99  # within 1%
        rsi_not_at_highs = current_rsi < max_rsi * 0.95
        bearish = price_at_highs and rsi_not_at_highs and current_rsi > 55

        # Bullish divergence: price at lows, RSI rising
        price_at_lows = current_price <= min_price * 1.01  # within 1%
        rsi_not_at_lows = current_rsi > min_rsi * 1.05
        bullish = price_at_lows and rsi_not_at_lows and current_rsi < 45

        triggered = bearish or bullish
        score = 0.0
        desc = "No divergence detected"

        if bearish:
            score = min(1.0, (max_rsi - current_rsi) / 20 + 0.5)
            desc = (
                f"Bearish Divergence: Price near ${current_price:,.2f} (high) "
                f"but RSI={current_rsi:.1f} declining from {max_rsi:.1f}"
            )
        elif bullish:
            score = min(1.0, (current_rsi - min_rsi) / 20 + 0.5)
            desc = (
                f"Bullish Divergence: Price near ${current_price:,.2f} (low) "
                f"but RSI={current_rsi:.1f} rising from {min_rsi:.1f}"
            )

        return ContradictionResult(
            name, triggered, round(score, 2), desc,
            {"price": current_price, "rsi": round(current_rsi, 1),
             "bearish": bearish, "bullish": bullish}
        )
    except Exception as e:
        logger.error(f"Price-RSI divergence error: {e}")
        return ContradictionResult(name, False, 0.0, f"Error: {e}", {})


# ─────────────────────────────────────────────────────────────
# Strategy 2: MACD vs Price Trend
# ─────────────────────────────────────────────────────────────
def detect_macd_vs_trend(df: pd.DataFrame) -> ContradictionResult:
    """
    Detect when MACD histogram contradicts the dominant price trend (EMA200).
    """
    name = "MACD vs Trend"
    if len(df) < 200:
        # Fall back to EMA50 if insufficient data
        ema_period = min(50, len(df) - 10)
        if ema_period < 20:
            return ContradictionResult(name, False, 0.0, "Insufficient data", {})

    try:
        close = df["Close"]
        current_price = close.iloc[-1]

        # Determine long-term trend
        ema_period = 200 if len(df) >= 200 else 50
        ema_long = ta.ema(close, length=ema_period)
        if ema_long is None or ema_long.dropna().empty:
            return ContradictionResult(name, False, 0.0, "EMA calculation failed", {})

        trend_bullish = current_price > ema_long.iloc[-1]

        # MACD
        macd = ta.macd(close, fast=12, slow=26, signal=9)
        if macd is None:
            return ContradictionResult(name, False, 0.0, "MACD calculation failed", {})

        macd_hist = macd.iloc[:, 1]  # MACD histogram
        current_hist = macd_hist.iloc[-1]
        prev_hist = macd_hist.iloc[-2]
        hist_sloping_down = current_hist < prev_hist
        hist_sloping_up = current_hist > prev_hist

        # Contradiction: bullish trend + bearish MACD momentum (or vice versa)
        bearish_contra = trend_bullish and current_hist < 0 and hist_sloping_down
        bullish_contra = not trend_bullish and current_hist > 0 and hist_sloping_up

        triggered = bearish_contra or bullish_contra
        score = 0.0
        desc = "MACD confirms trend direction"

        if bearish_contra:
            score = min(1.0, abs(current_hist) / (close.iloc[-1] * 0.001) * 0.3 + 0.4)
            desc = (
                f"Bearish Contradiction: Price ABOVE EMA{ema_period} "
                f"(bullish trend) but MACD histogram negative and declining"
            )
        elif bullish_contra:
            score = min(1.0, abs(current_hist) / (close.iloc[-1] * 0.001) * 0.3 + 0.4)
            desc = (
                f"Bullish Contradiction: Price BELOW EMA{ema_period} "
                f"(bearish trend) but MACD histogram positive and rising"
            )

        return ContradictionResult(
            name, triggered, round(score, 2), desc,
            {"trend": "bullish" if trend_bullish else "bearish",
             "macd_hist": round(float(current_hist), 4), "ema_period": ema_period}
        )
    except Exception as e:
        logger.error(f"MACD vs trend error: {e}")
        return ContradictionResult(name, False, 0.0, f"Error: {e}", {})


# ─────────────────────────────────────────────────────────────
# Strategy 3: Volume-Price Divergence
# ─────────────────────────────────────────────────────────────
def detect_volume_price_divergence(df: pd.DataFrame) -> ContradictionResult:
    """
    Detect when price moves significantly but volume doesn't confirm.
    """
    name = "Volume-Price Divergence"
    if len(df) < 25:
        return ContradictionResult(name, False, 0.0, "Insufficient data", {})

    try:
        close = df["Close"]
        volume = df["Volume"]

        # Price return over last 5 periods
        price_return = (close.iloc[-1] - close.iloc[-6]) / close.iloc[-6] * 100

        # Volume trend: compare recent avg vs longer avg
        vol_ma_short = volume.iloc[-5:].mean()
        vol_ma_long = volume.iloc[-20:].mean()

        if vol_ma_long == 0:
            return ContradictionResult(name, False, 0.0, "Zero volume data", {})

        vol_ratio = vol_ma_short / vol_ma_long

        # Price up > 1.5% but volume declining (< 0.8 of average)
        price_up_vol_down = price_return > 1.5 and vol_ratio < 0.8
        # Price down > 1.5% but volume declining (< 0.8 of average)
        price_down_vol_down = price_return < -1.5 and vol_ratio < 0.8

        triggered = price_up_vol_down or price_down_vol_down
        score = 0.0
        desc = "Volume confirms price action"

        if price_up_vol_down:
            score = min(1.0, (abs(price_return) / 5) * 0.5 + (1 - vol_ratio) * 0.5)
            desc = (
                f"Price UP {price_return:+.1f}% but volume is "
                f"{(vol_ratio * 100):.0f}% of normal — weak conviction"
            )
        elif price_down_vol_down:
            score = min(1.0, (abs(price_return) / 5) * 0.5 + (1 - vol_ratio) * 0.5)
            desc = (
                f"Price DOWN {price_return:+.1f}% but volume is "
                f"{(vol_ratio * 100):.0f}% of normal — weak selling pressure"
            )

        return ContradictionResult(
            name, triggered, round(score, 2), desc,
            {"price_return_pct": round(price_return, 2),
             "vol_ratio": round(vol_ratio, 2)}
        )
    except Exception as e:
        logger.error(f"Volume-price divergence error: {e}")
        return ContradictionResult(name, False, 0.0, f"Error: {e}", {})


# ─────────────────────────────────────────────────────────────
# Strategy 4: Gold-BTC Correlation Breakdown
# ─────────────────────────────────────────────────────────────
def detect_correlation_breakdown(
    btc_daily: pd.DataFrame, gold_daily: pd.DataFrame
) -> ContradictionResult:
    """
    Detect when the rolling correlation between Gold and BTC shifts dramatically.
    """
    name = "Gold-BTC Correlation Breakdown"
    if btc_daily.empty or gold_daily.empty:
        return ContradictionResult(name, False, 0.0, "Missing data for correlation", {})

    try:
        # Align on dates
        btc_returns = btc_daily["Close"].pct_change().dropna()
        gold_returns = gold_daily["Close"].pct_change().dropna()

        # Find common dates
        common_idx = btc_returns.index.intersection(gold_returns.index)
        if len(common_idx) < 60:
            return ContradictionResult(name, False, 0.0, "Insufficient overlapping data", {})

        btc_r = btc_returns.loc[common_idx]
        gold_r = gold_returns.loc[common_idx]

        # Rolling 30-day correlation
        rolling_corr = btc_r.rolling(30).corr(gold_r)
        # 90-day baseline correlation
        baseline_corr = btc_r.rolling(90).corr(gold_r)

        current_corr = rolling_corr.iloc[-1]
        baseline = baseline_corr.iloc[-1]

        if np.isnan(current_corr) or np.isnan(baseline):
            return ContradictionResult(name, False, 0.0, "Correlation calc returned NaN", {})

        shift = abs(current_corr - baseline)
        triggered = shift > 0.4  # Significant correlation regime change

        score = min(1.0, shift / 0.8)
        if triggered:
            direction = "positive" if current_corr > 0 else "negative"
            baseline_dir = "positive" if baseline > 0 else "negative"
            desc = (
                f"Correlation shifted from {baseline:.2f} ({baseline_dir}) to "
                f"{current_corr:.2f} ({direction}) — assets decoupling"
            )
        else:
            desc = f"Correlation stable at {current_corr:.2f} (baseline: {baseline:.2f})"

        return ContradictionResult(
            name, triggered, round(score, 2), desc,
            {"current_corr": round(current_corr, 3),
             "baseline_corr": round(baseline, 3),
             "shift": round(shift, 3)}
        )
    except Exception as e:
        logger.error(f"Correlation breakdown error: {e}")
        return ContradictionResult(name, False, 0.0, f"Error: {e}", {})


# ─────────────────────────────────────────────────────────────
# Strategy 5: Bollinger Band Squeeze vs Momentum
# ─────────────────────────────────────────────────────────────
def detect_bb_squeeze_momentum(df: pd.DataFrame) -> ContradictionResult:
    """
    Detect when Bollinger Bands narrow (squeeze) but RSI is at extremes,
    contradicting the expected breakout direction.
    """
    name = "BB Squeeze vs Momentum"
    if len(df) < 30:
        return ContradictionResult(name, False, 0.0, "Insufficient data", {})

    try:
        close = df["Close"]
        bb = ta.bbands(close, length=20, std=2)
        rsi = ta.rsi(close, length=14)

        if bb is None or rsi is None:
            return ContradictionResult(name, False, 0.0, "Indicator calc failed", {})

        # BB width — use column name pattern matching for robustness
        bb_cols = bb.columns.tolist()
        bbl_matches = [c for c in bb_cols if c.startswith("BBL_")]
        bbm_matches = [c for c in bb_cols if c.startswith("BBM_")]
        bbu_matches = [c for c in bb_cols if c.startswith("BBU_")]
        if not (bbl_matches and bbm_matches and bbu_matches):
            return ContradictionResult(name, False, 0.0, f"BB columns not found in: {bb_cols}", {})
        bbl_col, bbm_col, bbu_col = bbl_matches[0], bbm_matches[0], bbu_matches[0]
        bb_upper = bb[bbu_col]
        bb_lower = bb[bbl_col]
        bb_mid = bb[bbm_col]
        bb_width = (bb_upper - bb_lower) / bb_mid

        # Is current width near the minimum of last 20 periods?
        recent_width = bb_width.iloc[-20:]
        current_width = bb_width.iloc[-1]
        min_width = recent_width.min()
        squeeze = current_width <= min_width * 1.15  # within 15% of min

        current_rsi = rsi.iloc[-1]
        rsi_extreme_high = current_rsi > 70
        rsi_extreme_low = current_rsi < 30

        triggered = squeeze and (rsi_extreme_high or rsi_extreme_low)
        score = 0.0
        desc = "No squeeze-momentum contradiction"

        if triggered:
            if rsi_extreme_high:
                score = min(1.0, (current_rsi - 70) / 30 * 0.5 + 0.5)
                desc = (
                    f"BB Squeeze (width={current_width:.4f}) with RSI at {current_rsi:.1f} "
                    f"— low volatility + overbought exhaustion risk"
                )
            else:
                score = min(1.0, (30 - current_rsi) / 30 * 0.5 + 0.5)
                desc = (
                    f"BB Squeeze (width={current_width:.4f}) with RSI at {current_rsi:.1f} "
                    f"— low volatility + oversold capitulation risk"
                )

        return ContradictionResult(
            name, triggered, round(score, 2), desc,
            {"bb_width": round(float(current_width), 4),
             "rsi": round(float(current_rsi), 1), "squeeze": squeeze}
        )
    except Exception as e:
        logger.error(f"BB squeeze error: {e}")
        return ContradictionResult(name, False, 0.0, f"Error: {e}", {})


# ─────────────────────────────────────────────────────────────
# Strategy 6: Multi-Timeframe Contradiction
# ─────────────────────────────────────────────────────────────
def detect_multi_timeframe(
    df_short: pd.DataFrame, df_long: pd.DataFrame
) -> ContradictionResult:
    """
    Detect when short-term trend contradicts long-term trend.
    Uses 1H vs Daily EMA50.
    """
    name = "Multi-Timeframe Contradiction"
    if df_short.empty or df_long.empty:
        return ContradictionResult(name, False, 0.0, "Missing timeframe data", {})

    try:
        close_short = df_short["Close"]
        close_long = df_long["Close"]

        ema_short = ta.ema(close_short, length=min(50, len(close_short) - 5))
        ema_long = ta.ema(close_long, length=min(50, len(close_long) - 5))

        if ema_short is None or ema_long is None:
            return ContradictionResult(name, False, 0.0, "EMA calc failed", {})

        short_bullish = close_short.iloc[-1] > ema_short.iloc[-1]
        long_bullish = close_long.iloc[-1] > ema_long.iloc[-1]

        # Check RSI for short-term extreme (filters out normal pullbacks)
        rsi_short = ta.rsi(close_short, length=14)
        rsi_val = rsi_short.iloc[-1] if rsi_short is not None else 50
        rsi_extreme = (rsi_val < 35) or (rsi_val > 65)

        triggered = (short_bullish != long_bullish) and rsi_extreme

        score = 0.0
        desc = "Timeframes are aligned"

        if triggered:
            score = 0.6 + (abs(rsi_val - 50) / 50) * 0.4
            short_dir = "BULLISH" if short_bullish else "BEARISH"
            long_dir = "BULLISH" if long_bullish else "BEARISH"
            desc = (
                f"Short-term ({short_dir}) contradicts Long-term ({long_dir}) "
                f"— RSI={rsi_val:.1f} at local extreme"
            )

        return ContradictionResult(
            name, triggered, round(score, 2), desc,
            {"short_trend": "bullish" if short_bullish else "bearish",
             "long_trend": "bullish" if long_bullish else "bearish",
             "rsi_short": round(float(rsi_val), 1)}
        )
    except Exception as e:
        logger.error(f"Multi-timeframe error: {e}")
        return ContradictionResult(name, False, 0.0, f"Error: {e}", {})


# ─────────────────────────────────────────────────────────────
# Strategy 7: Fear & Greed vs Price Action
# ─────────────────────────────────────────────────────────────
def detect_fear_greed_vs_price(
    df: pd.DataFrame, fear_greed: dict
) -> ContradictionResult:
    """
    Detect when the Fear & Greed Index contradicts recent price action.
    """
    name = "Fear/Greed vs Price"
    if df.empty:
        return ContradictionResult(name, False, 0.0, "No price data", {})

    try:
        close = df["Close"]
        # 24h price return (use last 6 4H candles as proxy)
        price_return = (close.iloc[-1] - close.iloc[-7]) / close.iloc[-7] * 100

        fg_value = fear_greed.get("value", 50)
        fg_class = fear_greed.get("classification", "Neutral")

        # Extreme greed (75+) but price falling
        greed_falling = fg_value > 75 and price_return < -1.5
        # Extreme fear (25-) but price rising
        fear_rising = fg_value < 25 and price_return > 1.5

        triggered = greed_falling or fear_rising
        score = 0.0
        desc = f"Fear/Greed ({fg_value}, {fg_class}) aligns with price action"

        if greed_falling:
            score = min(1.0, (fg_value - 75) / 25 * 0.5 + abs(price_return) / 10 * 0.5)
            desc = (
                f"Extreme GREED ({fg_value}, {fg_class}) but price DOWN "
                f"{price_return:+.1f}% — distribution risk"
            )
        elif fear_rising:
            score = min(1.0, (25 - fg_value) / 25 * 0.5 + abs(price_return) / 10 * 0.5)
            desc = (
                f"Extreme FEAR ({fg_value}, {fg_class}) but price UP "
                f"{price_return:+.1f}% — accumulation signal"
            )

        return ContradictionResult(
            name, triggered, round(score, 2), desc,
            {"fg_value": fg_value, "fg_class": fg_class,
             "price_return_pct": round(price_return, 2)}
        )
    except Exception as e:
        logger.error(f"Fear/Greed vs price error: {e}")
        return ContradictionResult(name, False, 0.0, f"Error: {e}", {})


# ─────────────────────────────────────────────────────────────
# Main Analysis Orchestrator
# ─────────────────────────────────────────────────────────────
def run_full_analysis(
    asset_name: str,
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    df_daily: pd.DataFrame,
    btc_daily: pd.DataFrame = None,
    gold_daily: pd.DataFrame = None,
    fear_greed: dict = None,
) -> AnalysisSnapshot:
    """
    Run all 7 contradiction strategies and compute the composite Conflict Score.
    """
    from datetime import datetime, timezone

    contradictions = []

    # Strategy 1: Price-RSI Divergence (on 4H data)
    contradictions.append(detect_price_rsi_divergence(df_4h))

    # Strategy 2: MACD vs Price Trend (on 4H data)
    contradictions.append(detect_macd_vs_trend(df_4h))

    # Strategy 3: Volume-Price Divergence (on 4H data)
    contradictions.append(detect_volume_price_divergence(df_4h))

    # Strategy 4: Correlation Breakdown (only if both asset histories available)
    if btc_daily is not None and gold_daily is not None:
        contradictions.append(detect_correlation_breakdown(btc_daily, gold_daily))
    else:
        contradictions.append(ContradictionResult(
            "Gold-BTC Correlation Breakdown", False, 0.0,
            "Skipped — need both BTC and Gold daily data", {}
        ))

    # Strategy 5: BB Squeeze vs Momentum (on 4H data)
    contradictions.append(detect_bb_squeeze_momentum(df_4h))

    # Strategy 6: Multi-Timeframe (1H vs Daily)
    contradictions.append(detect_multi_timeframe(df_1h, df_daily))

    # Strategy 7: Fear/Greed vs Price (only for BTC)
    if fear_greed and asset_name == "BTC/USD":
        contradictions.append(detect_fear_greed_vs_price(df_4h, fear_greed))
    else:
        contradictions.append(ContradictionResult(
            "Fear/Greed vs Price", False, 0.0,
            "Skipped — Fear/Greed index applies to BTC only", {}
        ))

    # Compute composite score
    weight_keys = list(WEIGHTS.keys())
    total_score = 0.0
    for i, c in enumerate(contradictions):
        if i < len(weight_keys):
            total_score += c.score * WEIGHTS[weight_keys[i]]

    conflict_score = int(round(total_score * 100))
    conflict_score = min(100, max(0, conflict_score))

    # Current price
    current_price = float(df_4h["Close"].iloc[-1]) if not df_4h.empty else 0.0

    return AnalysisSnapshot(
        asset=asset_name,
        timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        current_price=current_price,
        conflict_score=conflict_score,
        contradictions=contradictions,
        fear_greed=fear_greed or {},
    )
