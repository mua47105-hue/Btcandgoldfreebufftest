"""
Telegram Notification Module
Sends formatted market analysis reports via Telegram Bot API.
Uses only the `requests` library — no extra dependencies needed.
"""
import html
import logging

import requests

from src.config import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID

logger = logging.getLogger(__name__)

TELEGRAM_API = "https://api.telegram.org/bot{token}/{method}"
MAX_MESSAGE_LENGTH = 4096


def _escape_html(text: str) -> str:
    """Escape HTML special characters for Telegram."""
    return html.escape(str(text))


def send_message(text: str, parse_mode: str = "HTML") -> bool:
    """
    Send a message to the configured Telegram chat.

    Args:
        text: Message text (HTML or Markdown formatted)
        parse_mode: 'HTML' or 'MarkdownV2'

    Returns:
        True if sent successfully, False otherwise.
    """
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        logger.warning("Telegram not configured — skipping notification")
        return False

    url = TELEGRAM_API.format(token=TELEGRAM_BOT_TOKEN, method="sendMessage")

    # Split long messages
    chunks = _split_message(text, MAX_MESSAGE_LENGTH - 200)
    success = True

    for chunk in chunks:
        payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": chunk,
            "parse_mode": parse_mode,
            "disable_web_page_preview": True,
        }
        try:
            resp = requests.post(url, json=payload, timeout=15)
            if resp.status_code != 200:
                logger.error(f"Telegram API error {resp.status_code}: {resp.text}")
                # Retry without parse_mode if HTML parsing fails
                if "parse" in resp.text.lower():
                    payload.pop("parse_mode", None)
                    resp = requests.post(url, json=payload, timeout=15)
                    if resp.status_code != 200:
                        success = False
                else:
                    success = False
        except Exception as e:
            logger.error(f"Failed to send Telegram message: {e}")
            success = False

    return success


def _split_message(text: str, max_len: int) -> list:
    """Split a long message into chunks at line boundaries."""
    if len(text) <= max_len:
        return [text]

    chunks = []
    current = ""
    for line in text.split("\n"):
        if len(current) + len(line) + 1 > max_len:
            if current:
                chunks.append(current)
            current = line
        else:
            current = current + "\n" + line if current else line
    if current:
        chunks.append(current)
    return chunks


def format_analysis_report(analysis, llm_analysis: str) -> str:
    """
    Format a complete analysis report for Telegram using HTML.

    Args:
        analysis: AnalysisSnapshot from the contradiction engine
        llm_analysis: Text output from the LLM engine

    Returns:
        HTML-formatted Telegram message
    """
    # Header with score indicator
    score = analysis.conflict_score
    if score >= 80:
        score_emoji = "🔴"
        level = "HIGH CONFLICT"
    elif score >= 60:
        score_emoji = "🟡"
        level = "WARNING"
    elif score >= 40:
        score_emoji = "🟠"
        level = "NOTICE"
    else:
        score_emoji = "🟢"
        level = "LOW"

    price_fmt = f"${analysis.current_price:,.2f}" if analysis.current_price > 0 else "N/A"

    lines = [
        f"{'='*30}",
        f"{score_emoji} <b>MARKET CONTRADICTION ALERT: {_escape_html(analysis.asset)}</b>",
        f"<b>Time:</b> {_escape_html(analysis.timestamp)}",
        f"<b>Price:</b> {_escape_html(price_fmt)}",
        f"<b>Conflict Score:</b> {score}/100 [{level}] {score_emoji}",
        f"{'='*30}",
        "",
    ]

    # Triggered contradictions
    triggered = [c for c in analysis.contradictions if c.triggered]
    if triggered:
        lines.append("⚡ <b>ACTIVE CONTRADICTIONS:</b>")
        lines.append("")
        for i, c in enumerate(triggered, 1):
            lines.append(f"<b>{i}. {_escape_html(c.name)}</b> (Score: {c.score:.0%})")
            lines.append(f"   {_escape_html(c.description)}")
            lines.append("")

    # Clear signals
    clear = [c for c in analysis.contradictions if not c.triggered]
    if clear:
        lines.append("✅ <b>ALIGNED SIGNALS:</b>")
        for c in clear:
            lines.append(f"   • {_escape_html(c.name)}")
        lines.append("")

    # Fear & Greed
    fg = analysis.fear_greed
    if fg and fg.get("value"):
        lines.append(
            f"📊 <b>Fear & Greed:</b> {fg['value']} ({_escape_html(fg.get('classification', ''))})"
        )
        lines.append("")

    # LLM Analysis
    if llm_analysis:
        lines.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        lines.append("🤖 <b>QUANT ANALYSIS:</b>")
        lines.append("")
        # Clean up the LLM output for Telegram
        clean_analysis = _escape_html(llm_analysis)
        lines.append(clean_analysis)

    # Footer
    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    lines.append("<i>⚠️ Not financial advice. For educational purposes only.</i>")

    return "\n".join(lines)


def send_analysis_report(analysis, llm_analysis: str) -> bool:
    """Format and send the full analysis report via Telegram."""
    report = format_analysis_report(analysis, llm_analysis)
    return send_message(report)


def send_startup_message() -> bool:
    """Send a notification that the bot has started."""
    return send_message(
        "🤖 <b>Market Contradiction Bot Started</b>\n\n"
        "Monitoring: <b>BTC/USD</b> and <b>Gold (XAU/USD)</b>\n"
        "Strategies: 7 contradiction detectors active\n"
        "Analysis interval: Check settings\n\n"
        "You will receive alerts when contradicting "
        "market situations are detected.",
        parse_mode="HTML",
    )
