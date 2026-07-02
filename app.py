"""
Market Contradiction Bot — Main Application
Runs on Hugging Face Spaces with Gradio. Features:
• 7 contradiction detection strategies for Gold & BTC
• LLM-powered analysis via Groq (free, ultra-fast) with multi-provider fallback
• Telegram alerts for high-conflict situations
• Background scheduling with keep-alive ping endpoint
"""
import concurrent.futures
import logging
import threading
import time
import traceback
from datetime import datetime, timezone

import gradio as gr
import pandas as pd

from src.config import (
    ANALYSIS_INTERVAL_MINUTES,
    CONFLICT_SCORE_NOTICE,
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_CHAT_ID,
)
from src.contradiction_engine import AnalysisSnapshot, run_full_analysis
from src.data_fetcher import (
    fetch_btc_daily,
    fetch_btc_ohlcv,
    fetch_fear_greed_index,
    fetch_gold_daily,
    fetch_gold_ohlcv,
)
from src.llm_engine import generate_analysis
from src.persistence import persist_analysis, load_recent_analyses
from src.telegram_notifier import (
    format_analysis_report,
    send_analysis_report,
    send_message,
    send_startup_message,
)

# ─────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("main")

# ─────────────────────────────────────────────────────────────
# Global State (thread-safe)
# ─────────────────────────────────────────────────────────────
_state_lock = threading.Lock()
_last_analysis: dict = {"btc": None, "gold": None}
_last_run_time: str = "Never"
_scheduler_running: bool = False
_analysis_log: list = []  # Recent analysis log for the UI


def _log(msg: str):
    """Add a timestamped message to the analysis log."""
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    entry = f"[{ts}] {msg}"
    with _state_lock:
        _analysis_log.append(entry)
        if len(_analysis_log) > 100:
            _analysis_log.pop(0)
    logger.info(msg)


# ─────────────────────────────────────────────────────────────
# Core Analysis Pipeline
# ─────────────────────────────────────────────────────────────
def run_analysis_pipeline() -> dict:
    """
    Execute the full analysis pipeline:
    1. Fetch market data
    2. Run contradiction detection
    3. Generate LLM analysis
    4. Send Telegram notifications (if conflict score above threshold)
    """
    global _last_analysis, _last_run_time

    _log("Starting analysis pipeline...")
    results = {"btc": None, "gold": None, "errors": []}

    try:
        # 1. Fetch data (Binance primary for BTC, Twelve Data primary for Gold)
        _log("Fetching market data...")

        # ⚡ Bolt Optimization: Run API calls concurrently to reduce I/O wait time.
        # Expected Impact: Reduces data fetch time from ~30s to ~15s (network dependent).
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            f_btc_1h = executor.submit(fetch_btc_ohlcv, interval="1h", limit=1500)
            f_btc_daily = executor.submit(fetch_btc_daily, 90)
            f_gold_1h = executor.submit(fetch_gold_ohlcv, interval="1h", limit=1500)
            f_gold_daily = executor.submit(fetch_gold_daily, 90)
            f_fear_greed = executor.submit(fetch_fear_greed_index, 30)

            btc_1h = f_btc_1h.result()
            btc_daily = f_btc_daily.result()
            gold_1h = f_gold_1h.result()
            gold_daily = f_gold_daily.result()
            fear_greed = f_fear_greed.result()

        # 4H proxy from 1H data via resample
        if not btc_1h.empty:
            btc_4h_proxy = btc_1h.resample("4h").agg({
                "Open": "first", "High": "max", "Low": "min",
                "Close": "last", "Volume": "sum"
            }).dropna()
        else:
            btc_4h_proxy = pd.DataFrame()

        if not gold_1h.empty:
            gold_4h_proxy = gold_1h.resample("4h").agg({
                "Open": "first", "High": "max", "Low": "min",
                "Close": "last", "Volume": "sum"
            }).dropna()
        else:
            gold_4h_proxy = pd.DataFrame()

        _log(f"Fear & Greed Index: {fear_greed.get('value', 'N/A')}")

        # 2. Run contradiction detection
        _log("Running contradiction detection engine...")

        btc_analysis = run_full_analysis(
            asset_name="BTC/USD",
            df_1h=btc_1h,
            df_4h=btc_4h_proxy if not btc_4h_proxy.empty else btc_daily,
            df_daily=btc_daily,
            btc_daily=btc_daily,
            gold_daily=gold_daily,
            fear_greed=fear_greed,
        )

        gold_analysis = run_full_analysis(
            asset_name="Gold (XAU/USD)",
            df_1h=gold_1h,
            df_4h=gold_4h_proxy if not gold_4h_proxy.empty else gold_daily,
            df_daily=gold_daily,
            btc_daily=btc_daily,
            gold_daily=gold_daily,
            fear_greed={},  # F&G is crypto-only
        )

        # 3. Generate LLM analysis for triggered contradictions
        _log("Generating LLM analysis...")

        btc_triggered = [c for c in btc_analysis.contradictions if c.triggered]
        gold_triggered = [c for c in gold_analysis.contradictions if c.triggered]

        # ⚡ Bolt Optimization: Run LLM analysis concurrently for both assets.
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            if btc_triggered:
                f_btc_llm = executor.submit(generate_analysis, btc_analysis)
            else:
                f_btc_llm = None

            if gold_triggered:
                f_gold_llm = executor.submit(generate_analysis, gold_analysis)
            else:
                f_gold_llm = None

            btc_llm = f_btc_llm.result() if f_btc_llm else "No significant contradictions detected. Market signals are aligned."
            gold_llm = f_gold_llm.result() if f_gold_llm else "No significant contradictions detected. Market signals are aligned."

        # 4. Send Telegram notifications — ONLY when score >= threshold
        #    This prevents alert fatigue (no more 48 messages/day of noise)
        _log("Checking alert thresholds...")

        if btc_analysis.conflict_score >= CONFLICT_SCORE_NOTICE:
            btc_sent = send_analysis_report(btc_analysis, btc_llm)
            _log(f"BTC [{btc_analysis.conflict_score}] Telegram: {'✅ Sent' if btc_sent else '❌ Failed'}")
        else:
            _log(f"BTC [{btc_analysis.conflict_score}] Below threshold ({CONFLICT_SCORE_NOTICE}), no alert")

        if gold_analysis.conflict_score >= CONFLICT_SCORE_NOTICE:
            gold_sent = send_analysis_report(gold_analysis, gold_llm)
            _log(f"Gold [{gold_analysis.conflict_score}] Telegram: {'✅ Sent' if gold_sent else '❌ Failed'}")
        else:
            _log(f"Gold [{gold_analysis.conflict_score}] Below threshold ({CONFLICT_SCORE_NOTICE}), no alert")

        # 5. Persist to Supabase (if configured)
        persist_analysis(btc_analysis, btc_llm)
        persist_analysis(gold_analysis, gold_llm)

        # Store results (thread-safe)
        with _state_lock:
            _last_analysis["btc"] = (btc_analysis, btc_llm)
            _last_analysis["gold"] = (gold_analysis, gold_llm)
            _last_run_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        results["btc"] = btc_analysis
        results["gold"] = gold_analysis

        _log(f"Pipeline complete. BTC Score: {btc_analysis.conflict_score}, Gold Score: {gold_analysis.conflict_score}")

    except Exception as e:
        error_msg = f"Pipeline error: {traceback.format_exc()}"
        _log(f"❌ {error_msg}")
        results["errors"].append(error_msg)
        send_message(f"⚠️ <b>Bot Error:</b>\n<pre>{str(e)[:500]}</pre>")

    return results


# ─────────────────────────────────────────────────────────────
# Background Scheduler
# ─────────────────────────────────────────────────────────────
def _scheduler_loop():
    """Background thread that runs analysis at the configured interval."""
    global _scheduler_running
    with _state_lock:
        _scheduler_running = True
    _log("Scheduler started")

    # Run initial analysis after 30 seconds (let the app start up)
    time.sleep(30)

    while True:
        with _state_lock:
            if not _scheduler_running:
                break
        try:
            run_analysis_pipeline()
        except Exception as e:
            _log(f"Scheduler error: {e}")

        # Sleep for the configured interval
        sleep_seconds = ANALYSIS_INTERVAL_MINUTES * 60
        _log(f"Next analysis in {ANALYSIS_INTERVAL_MINUTES} minutes")
        for _ in range(sleep_seconds):
            with _state_lock:
                if not _scheduler_running:
                    break
            time.sleep(1)


def start_scheduler():
    """Start the background analysis scheduler."""
    thread = threading.Thread(target=_scheduler_loop, daemon=True)
    thread.start()
    _log("Background scheduler thread started")


# ─────────────────────────────────────────────────────────────
# Gradio UI
# ─────────────────────────────────────────────────────────────
def get_analysis_display() -> str:
    """Format the latest analysis results for the Gradio UI.
    Falls back to Supabase history when in-memory state is empty (e.g., after Space restart)."""
    with _state_lock:
        has_memory = _last_analysis["btc"] is not None or _last_analysis["gold"] is not None

    if has_memory:
        output = []
        with _state_lock:
            for asset_key in ("btc", "gold"):
                data = _last_analysis[asset_key]
                if data is None:
                    continue
                analysis, llm_text = data
                report = format_analysis_report(analysis, llm_text)
                clean_report = (
                    report.replace("<b>", "**")
                    .replace("</b>", "**")
                    .replace("<i>", "*")
                    .replace("</i>", "*")
                    .replace("<pre>", "```\n")
                    .replace("</pre>", "\n```")
                )
                output.append(clean_report)
        return "\n\n" + "\n\n---\n\n".join(output)

    # Fallback: try loading from Supabase persistence
    try:
        recent = load_recent_analyses(limit=4)
        if recent:
            lines = ["📋 **Latest analyses from Supabase** (Space was restarted):\n"]
            for row in recent:
                score = row.get("conflict_score", "?")
                symbol = row.get("symbol", "?")
                price = row.get("price", "?")
                time_str = row.get("time", "?")
                emoji = "🔴" if isinstance(score, int) and score >= 80 else "🟡" if isinstance(score, int) and score >= 60 else "🟢"
                lines.append(f"{emoji} **{symbol}** — Score: {score}/100 — ${price:,.2f} — {time_str}")
            return "\n".join(lines)
    except Exception:
        pass

    return "⏳ No analysis has been run yet. Click 'Run Analysis Now' or wait for the scheduled run."


def get_log_display() -> str:
    """Get the recent analysis log for the UI."""
    with _state_lock:
        if not _analysis_log:
            return "No log entries yet."
        return "\n".join(_analysis_log[-50:])


def run_analysis_manual():
    """Manually trigger analysis (called from UI button)."""
    _log("Manual analysis triggered")
    results = run_analysis_pipeline()
    return get_analysis_display(), get_log_display()


def build_ui() -> gr.Blocks:
    """Build the Gradio interface."""
    with gr.Blocks(
        title="Market Contradiction Bot",
        theme=gr.themes.Soft(
            primary_hue="amber",
            secondary_hue="blue",
        ),
        css="""
        .header { text-align: center; margin-bottom: 1em; }
        .score-high { color: #ef4444; font-weight: bold; }
        .score-warning { color: #f59e0b; font-weight: bold; }
        .score-notice { color: #f97316; }
        .score-low { color: #22c55e; }
        """
    ) as demo:
        gr.Markdown(
            """
            # 🔍 Market Contradiction Bot
            
            **AI-powered analysis of contradicting market signals for Gold (XAU/USD) and BTC/USD**
            
            This bot monitors 7 contradiction strategies and uses free LLM providers to generate 
            institutional-grade market analysis. Alerts are sent via Telegram.
            
            **Strategies Active:** Price-RSI Divergence • MACD vs Trend • Volume-Price Divergence • 
            Gold-BTC Correlation Breakdown • BB Squeeze vs Momentum • Multi-Timeframe Conflict • 
            Fear/Greed vs Price Action
            """,
            elem_classes="header",
        )

        with gr.Row():
            with gr.Column(scale=3):
                analysis_output = gr.Markdown(
                    value="⏳ Click 'Run Analysis Now' to start.",
                    label="Latest Analysis",
                )
            with gr.Column(scale=1):
                gr.Markdown("### Controls")
                run_btn = gr.Button(
                    "🚀 Run Analysis Now",
                    variant="primary",
                    size="lg",
                )
                status_display = gr.Markdown(
                    f"""
                    **Status:** 
                    - Last Run: `{_last_run_time}`
                    - Interval: `{ANALYSIS_INTERVAL_MINUTES} min`
                    - Telegram: `{'✅ Configured' if TELEGRAM_BOT_TOKEN else '❌ Not configured'}`
                    """
                )

        with gr.Accordion("📋 Analysis Log", open=False):
            log_output = gr.Textbox(
                value=get_log_display(),
                label="Activity Log",
                lines=15,
                max_lines=50,
                interactive=False,
            )

        with gr.Accordion("📖 How It Works", open=False):
            gr.Markdown(
                """
                ### Contradiction Detection Engine
                
                The bot analyzes market data through 7 independent strategies, each producing 
                a contradiction score from 0 to 1. These are weighted and combined into a 
                **Composite Conflict Score** (0-100):
                
                | Score | Level | Meaning |
                |-------|-------|---------|
                | 0-39 | 🟢 Low | Market signals aligned |
                | 40-59 | 🟠 Notice | Minor divergences detected |
                | 60-79 | 🟡 Warning | Significant contradictions |
                | 80-100 | 🔴 High | Major conflict zone — reversal risk |
                
                ### LLM Analysis
                
                When contradictions are detected, the bot sends the data to a free LLM 
                (Groq, Cerebras, SambaNova, etc.) which provides institutional-grade commentary 
                on what market mechanics might be causing the divergences.
                
                ### Telegram Alerts
                
                Analysis reports are sent to your configured Telegram chat. Set up:
                1. Create a bot via [@BotFather](https://t.me/botfather)
                2. Add `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` as HF Space Secrets
                
                ### Keep-Alive
                
                Free HF Spaces sleep after inactivity. Use [cron-job.org](https://cron-job.org) 
                or [UptimeRobot](https://uptimerobot.com) to ping the Space URL every 10 minutes.
                """
            )

        # Wire up events
        run_btn.click(
            fn=run_analysis_manual,
            outputs=[analysis_output, log_output],
        )

        # Auto-refresh display every 30 seconds
        def refresh_all():
            with _state_lock:
                lr = _last_run_time
            status = (
                f"**Status:**\n"
                f"- Last Run: `{lr}`\n"
                f"- Interval: `{ANALYSIS_INTERVAL_MINUTES} min`\n"
                f"- Telegram: `{'✅ Configured' if TELEGRAM_BOT_TOKEN else '❌ Not configured'}`"
            )
            return get_analysis_display(), get_log_display(), status

        demo.load(
            fn=refresh_all,
            outputs=[analysis_output, log_output, status_display],
            every=30,
        )

    return demo


# ─────────────────────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Start background scheduler
    start_scheduler()

    # Send startup notification
    if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID:
        threading.Timer(5.0, send_startup_message).start()

    # Build and launch Gradio app
    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )
