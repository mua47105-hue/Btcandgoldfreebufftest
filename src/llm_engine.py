"""
LLM Analysis Engine
Uses Groq as primary provider with fallbacks to Cerebras, SambaNova, Together AI, and HF Inference.
All providers use OpenAI-compatible API format.

Note: Cerebras's free model catalog changes frequently (collapsed from ~12 to 2 models
in May/June 2026). We discover available models via their /v1/models endpoint at startup
rather than hardcoding model names.
"""
import logging
from typing import List, Optional, Tuple

import requests as http_requests
from openai import OpenAI

from src.config import (
    CEREBRAS_API_KEY, CEREBRAS_BASE_URL, CEREBRAS_MODEL,
    GROQ_API_KEY, GROQ_BASE_URL, GROQ_MODEL,
    HF_BASE_URL, HF_MODEL, HF_TOKEN,
    SAMBANOVA_API_KEY, SAMBANOVA_BASE_URL, SAMBANOVA_MODEL,
    TOGETHER_API_KEY, TOGETHER_BASE_URL, TOGETHER_MODEL,
)

logger = logging.getLogger(__name__)


def _discover_cerebras_model(api_key: str) -> Optional[str]:
    """
    Query Cerebras /v1/models endpoint to find an available free model.
    Returns the first available model ID, or None if discovery fails.
    """
    try:
        resp = http_requests.get(
            f"{CEREBRAS_BASE_URL}/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
        if resp.status_code == 200:
            models = resp.json().get("data", [])
            model_ids = [m["id"] for m in models]
            # Prefer gpt-oss-120b if available, otherwise use first model
            if CEREBRAS_MODEL in model_ids:
                return CEREBRAS_MODEL
            if model_ids:
                logger.info(f"Cerebras available models: {model_ids}")
                return model_ids[0]
        logger.warning(f"Cerebras /v1/models returned {resp.status_code}")
    except Exception as e:
        logger.warning(f"Cerebras model discovery failed: {e}")
    return None


# ─────────────────────────────────────────────────────────────
# Build provider list at module load
# ─────────────────────────────────────────────────────────────
PROVIDERS: List[Tuple[str, str, str, str]] = []

if GROQ_API_KEY:
    PROVIDERS.append(("Groq", GROQ_API_KEY, GROQ_BASE_URL, GROQ_MODEL))

if CEREBRAS_API_KEY:
    # Discover available models dynamically instead of hardcoding
    cerebras_model = _discover_cerebras_model(CEREBRAS_API_KEY)
    if cerebras_model:
        PROVIDERS.append(("Cerebras", CEREBRAS_API_KEY, CEREBRAS_BASE_URL, cerebras_model))
        logger.info(f"Cerebras model resolved: {cerebras_model}")
    else:
        logger.warning("Cerebras: no models available, skipping")

if SAMBANOVA_API_KEY:
    PROVIDERS.append(("SambaNova", SAMBANOVA_API_KEY, SAMBANOVA_BASE_URL, SAMBANOVA_MODEL))
if TOGETHER_API_KEY:
    PROVIDERS.append(("Together AI", TOGETHER_API_KEY, TOGETHER_BASE_URL, TOGETHER_MODEL))
if HF_TOKEN:
    PROVIDERS.append(("HF Inference", HF_TOKEN, HF_BASE_URL, HF_MODEL))


SYSTEM_PROMPT = """You are a senior quantitative market analyst specializing in detecting contradicting market situations for Gold (XAU/USD) and Bitcoin (BTC/USD).

Your role is to analyze contradicting technical signals and provide institutional-grade commentary on what market mechanics might be causing the contradictions.

RULES:
- NEVER give financial advice or trading recommendations
- Focus on EXPLAINING WHY contradictions exist, not predicting prices
- Reference specific market dynamics: institutional rotation, retail exhaustion, macro uncertainty, liquidity shifts, derivative hedging, etc.
- Keep analysis concise (3-5 sentences max per contradiction)
- If multiple contradictions align, synthesize them into a coherent narrative
- Use a professional, analytical tone

OUTPUT FORMAT:
Provide a brief market regime assessment, then explain the key contradictions and their likely causes. End with a risk awareness note."""


def _build_analysis_prompt(analysis) -> str:
    """Build the user prompt from an AnalysisSnapshot."""
    triggered = [c for c in analysis.contradictions if c.triggered]
    not_triggered = [c for c in analysis.contradictions if not c.triggered]

    prompt = f"""ANALYSIS SNAPSHOT — {analysis.asset}
Timestamp: {analysis.timestamp}
Current Price: ${analysis.current_price:,.2f}
Composite Conflict Score: {analysis.conflict_score}/100

TRIGGERED CONTRADICTIONS ({len(triggered)}):
"""
    for c in triggered:
        prompt += f"• [{c.name}] Score: {c.score:.2f} — {c.description}\n"

    if not_triggered:
        prompt += f"\nCLEAR SIGNALS ({len(not_triggered)}):\n"
        for c in not_triggered:
            prompt += f"• [{c.name}] — {c.description}\n"

    fear_greed = analysis.fear_greed
    if fear_greed:
        prompt += (
            f"\nFEAR & GREED INDEX: {fear_greed.get('value', 'N/A')} "
            f"({fear_greed.get('classification', 'N/A')})\n"
        )

    prompt += (
        "\nProvide your analysis of the contradicting signals. "
        "Explain what market mechanics are likely causing these divergences "
        "and what risk awareness investors should have."
    )
    return prompt


def generate_analysis(analysis) -> str:
    """
    Generate LLM analysis of contradicting market signals.
    Tries each provider in order until one succeeds.
    """
    if not PROVIDERS:
        return _generate_fallback_analysis(analysis)

    prompt = _build_analysis_prompt(analysis)

    for provider_name, api_key, base_url, model in PROVIDERS:
        try:
            logger.info(f"Trying LLM provider: {provider_name}")
            client = OpenAI(api_key=api_key, base_url=base_url)
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=500,
            )
            result = response.choices[0].message.content
            logger.info(f"Success with provider: {provider_name}")
            return f"📊 Analysis by {provider_name} ({model}):\n\n{result}"
        except Exception as e:
            logger.warning(f"Provider {provider_name} failed: {e}")
            continue

    # All providers failed — use rule-based fallback
    logger.warning("All LLM providers failed, using fallback analysis")
    return _generate_fallback_analysis(analysis)


def _generate_fallback_analysis(analysis) -> str:
    """Rule-based fallback when no LLM provider is available."""
    triggered = [c for c in analysis.contradictions if c.triggered]

    if not triggered:
        return (
            "📊 Rule-Based Analysis:\n\n"
            "No significant contradictions detected. Market signals are relatively "
            "aligned across the monitored indicators. This suggests a trending or "
            "consolidating market without major conflicting pressures."
        )

    lines = ["📊 Rule-Based Analysis (LLM unavailable):\n"]

    score = analysis.conflict_score
    if score >= 80:
        lines.append(
            "🔴 HIGH CONFLICT ZONE: Multiple indicators are producing contradicting "
            "signals simultaneously. This typically signals a market in transition — "
            "either a trend exhaustion or a regime change. Heightened volatility is likely.\n"
        )
    elif score >= 60:
        lines.append(
            "🟡 MODERATE CONFLICT: Several indicators disagree with each other. "
            "The market is showing mixed conviction. This often precedes a directional "
            "move once the contradictions resolve.\n"
        )
    else:
        lines.append(
            "🟠 MILD CONFLICT: A few indicators are diverging from the broader trend. "
            "This is common during normal market fluctuations but worth monitoring.\n"
        )

    for c in triggered:
        lines.append(f"• {c.description}")

    lines.append(
        "\n⚠️ Risk Awareness: Contradicting signals suggest uncertainty. "
        "Position sizing and risk management are critical in such environments."
    )
    return "\n".join(lines)
