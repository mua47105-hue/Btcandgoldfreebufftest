"""
Configuration management for the Market Contradiction Bot.
All secrets are loaded from environment variables (HF Spaces Secrets).

Verified and updated: 2026-06-28
- Groq: llama-3.3-70b-versatile deprecated 2026-06-17, migrated to openai/gpt-oss-120b
- Cerebras: free catalog collapsed to gpt-oss-120b and zai-glm-4.7 (2026-05-31)
- HF Inference: api-inference.huggingface.co retired, migrated to router.huggingface.co/v1
"""
import os

# --- Telegram ---
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# --- LLM Providers (OpenAI-compatible) ---
# Primary: Groq (ultra-fast, free) — models updated 2026-06-28
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "openai/gpt-oss-120b"  # Replaced deprecated llama-3.3-70b-versatile

# Fallback 1: Cerebras — free catalog reduced to 2 models as of 2026-05-31
CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY", "")
CEREBRAS_BASE_URL = "https://api.cerebras.ai/v1"
CEREBRAS_MODEL = "gpt-oss-120b"  # Llama variants no longer free on Cerebras

# Fallback 2: SambaNova (free credits)
SAMBANOVA_API_KEY = os.getenv("SAMBANOVA_API_KEY", "")
SAMBANOVA_BASE_URL = "https://api.sambanova.ai/v1"
SAMBANOVA_MODEL = "Meta-Llama-3.3-70B-Instruct"

# Fallback 3: Together AI (free credits)
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY", "")
TOGETHER_BASE_URL = "https://api.together.xyz/v1"
TOGETHER_MODEL = "meta-llama/Llama-3.3-70B-Instruct-Turbo"

# Fallback 4: HF Inference — migrated to router.huggingface.co (2026-06)
HF_TOKEN = os.getenv("HF_TOKEN", "")
HF_BASE_URL = "https://router.huggingface.co/v1"  # Old api-inference.huggingface.co is retired
HF_MODEL = "meta-llama/Llama-3.3-70B-Instruct"

# --- Supabase (persistence layer) ---
SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")

# --- Data Source APIs ---
TWELVEDATA_API_KEY = os.getenv("TWELVEDATA_API_KEY", "")  # Free: 800 req/day

# --- Analysis Settings ---
ANALYSIS_INTERVAL_MINUTES = int(os.getenv("ANALYSIS_INTERVAL_MINUTES", "60"))
CONFLICT_SCORE_NOTICE = 40
CONFLICT_SCORE_WARNING = 60
CONFLICT_SCORE_HIGH = 80

# --- Asset Settings ---
BTC_SYMBOL = "BTC-USD"        # yfinance fallback
BTC_BINANCE = "BTCUSDT"       # Binance primary (no auth, stable)
GOLD_SYMBOL = "GC=F"          # yfinance fallback
GOLD_TWELVEDATA = "XAU/USD"   # Twelve Data primary (API key needed)

# --- Contradiction Strategy Weights (must sum to 1.0) ---
# IMPORTANT: These are DEFAULT placeholder weights, NOT validated against real outcomes.
# After 4-6 weeks of persisted data, calibrate by checking whether score>=80
# actually precedes reversals more often than score<40. If it doesn't, the
# conflict score is theater — fix the weights before adding more strategies.
WEIGHTS = {
    "price_rsi_divergence": 0.20,
    "macd_vs_trend": 0.15,
    "volume_price_divergence": 0.15,
    "correlation_breakdown": 0.10,
    "bb_squeeze_momentum": 0.10,
    "multi_timeframe": 0.20,
    "fear_greed_vs_price": 0.10,
}
