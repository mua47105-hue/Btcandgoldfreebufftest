#!/usr/bin/env python3
"""
Standalone analysis script for GitHub Actions cron workflow.
Runs the full pipeline: fetch data → detect contradictions → LLM analysis → persist + alert.

Usage:
    python scripts/run_analysis.py

Environment variables required (set as GitHub Actions secrets):
    GROQ_API_KEY, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID,
    SUPABASE_URL, SUPABASE_KEY, TWELVEDATA_API_KEY (optional)
"""
import logging
import sys
import os

# Add project root to path so src/ is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from src.data_fetcher import fetch_btc_ohlcv, fetch_gold_ohlcv, fetch_btc_daily, fetch_gold_daily, fetch_fear_greed_index
from src.contradiction_engine import run_full_analysis
from src.llm_engine import generate_analysis
from src.telegram_notifier import send_analysis_report
from src.persistence import persist_analysis
from src.config import CONFLICT_SCORE_NOTICE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("cron")


def main():
    logger.info("Starting analysis pipeline (GitHub Actions cron)...")

    # 1. Fetch data
    logger.info("Fetching market data...")
    btc_1h = fetch_btc_ohlcv("1h", 1500)
    btc_4h = (
        btc_1h.resample("4h")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        .dropna()
        if not btc_1h.empty
        else pd.DataFrame()
    )
    btc_daily = fetch_btc_daily(90)

    gold_1h = fetch_gold_ohlcv("1h", 1500)
    gold_4h = (
        gold_1h.resample("4h")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        .dropna()
        if not gold_1h.empty
        else pd.DataFrame()
    )
    gold_daily = fetch_gold_daily(90)

    fg = fetch_fear_greed_index(30)
    logger.info(f"Fear & Greed Index: {fg.get('value', 'N/A')}")

    # 2. Run contradiction detection
    logger.info("Running contradiction detection engine...")
    btc_a = run_full_analysis(
        "BTC/USD", btc_1h,
        btc_4h if not btc_4h.empty else btc_daily,
        btc_daily, btc_daily, gold_daily, fg,
    )
    gold_a = run_full_analysis(
        "Gold (XAU/USD)", gold_1h,
        gold_4h if not gold_4h.empty else gold_daily,
        gold_daily, btc_daily, gold_daily, {},
    )

    logger.info(f"BTC Score: {btc_a.conflict_score}, Gold Score: {gold_a.conflict_score}")

    # 3. Generate LLM analysis (only if contradictions triggered)
    btc_llm = generate_analysis(btc_a) if any(c.triggered for c in btc_a.contradictions) else "No contradictions detected."
    gold_llm = generate_analysis(gold_a) if any(c.triggered for c in gold_a.contradictions) else "No contradictions detected."

    # 4. Persist to Supabase
    persist_analysis(btc_a, btc_llm)
    persist_analysis(gold_a, gold_llm)

    # 5. Send Telegram alerts (only when score >= threshold)
    if btc_a.conflict_score >= CONFLICT_SCORE_NOTICE:
        send_analysis_report(btc_a, btc_llm)
        logger.info(f"BTC [{btc_a.conflict_score}] Telegram alert sent")
    else:
        logger.info(f"BTC [{btc_a.conflict_score}] Below threshold, no alert")

    if gold_a.conflict_score >= CONFLICT_SCORE_NOTICE:
        send_analysis_report(gold_a, gold_llm)
        logger.info(f"Gold [{gold_a.conflict_score}] Telegram alert sent")
    else:
        logger.info(f"Gold [{gold_a.conflict_score}] Below threshold, no alert")

    logger.info("Analysis pipeline complete.")


if __name__ == "__main__":
    main()
