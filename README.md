---
title: Market Contradiction Bot
emoji: 🔍
colorFrom: amber
colorTo: blue
sdk: gradio
sdk_version: 4.44.1
app_file: app.py
pinned: true
license: mit
---

# 🔍 Market Contradiction Bot

**AI-powered detection of contradicting market signals for Gold (XAU/USD) and BTC/USD**

## What It Does

This bot doesn't just track prices — it identifies **contradictions** between different market indicators. When multiple technical signals disagree with each other, it's often a sign of market uncertainty, trend exhaustion, or an impending reversal.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│  GitHub Actions Cron (every hour)                       │
│  → Runs analysis pipeline                               │
│  → Writes to Supabase (persistence)                     │
│  → Sends Telegram alerts (only when score ≥ threshold)  │
└─────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│  HF Spaces Gradio App (read-only dashboard)             │
│  → Reads latest results from Supabase                   │
│  → Manual "Run Analysis" button                         │
│  → Activity log and analysis history                    │
└─────────────────────────────────────────────────────────┘
```

## Data Sources (Dual Redundancy)

| Asset | Primary Source | Fallback |
|-------|---------------|----------|
| **BTC/USD** | Binance Public API (no auth, stable) | yfinance (unofficial) |
| **Gold XAU/USD** | Twelve Data (API key, 800 req/day) | yfinance GC=F (with gap filtering) |

## 7 Contradiction Strategies

| # | Strategy | Weight | What It Detects |
|---|----------|--------|-----------------|
| 1 | **Price-RSI Divergence** | 20% | Price at highs/lows but RSI doesn't confirm |
| 2 | **MACD vs Trend** | 15% | MACD momentum contradicts long-term trend |
| 3 | **Volume-Price Divergence** | 15% | Price moves without volume conviction |
| 4 | **Gold-BTC Correlation** | 10% | Historical correlation regime breaks down |
| 5 | **BB Squeeze + Momentum** | 10% | Low volatility coexists with extreme RSI |
| 6 | **Multi-Timeframe** | 20% | Short-term signal contradicts long-term trend |
| 7 | **Fear/Greed vs Price** | 10% | Sentiment index contradicts price action |

## Conflict Score & Alert Gating

All strategies are weighted into a **Composite Conflict Score** (0–100):

- 🟢 **0–39**: Low — signals aligned, **no Telegram alert sent**
- 🟠 **40–59**: Notice — minor divergences, **alert sent**
- 🟡 **60–79**: Warning — significant contradictions, **alert sent**
- 🔴 **80–100**: High Conflict — major reversal risk, **alert sent**

> **Alert fatigue fix:** Telegram messages are only sent when score ≥ 40 (the `CONFLICT_SCORE_NOTICE` threshold). This prevents 48 messages/day of noise.

## LLM Providers (Free, Verified June 2026)

| Priority | Provider | Model | Free Tier | Status |
|----------|----------|-------|-----------|--------|
| 1 | **Groq** | `openai/gpt-oss-120b` | Fast inference, generous limits | ✅ Active |
| 2 | **Cerebras** | `gpt-oss-120b` | 5 req/min, 30K tokens/min | ✅ Active |
| 3 | **SambaNova** | `Meta-Llama-3.3-70B-Instruct` | Free credits | ✅ Active |
| 4 | **Together AI** | `Llama-3.3-70B-Instruct-Turbo` | Free credits | ✅ Active |
| 5 | **HF Inference** | `Llama-3.3-70B-Instruct` | Via `router.huggingface.co` | ✅ Active |

Only **one** provider key is needed. The bot tries them in order and falls back to rule-based analysis if all fail.

## Setup

### 1. Create Telegram Bot
1. Message [@BotFather](https://t.me/botfather) → `/newbot` → get your token
2. Message your new bot, then visit `https://api.telegram.org/bot<TOKEN>/getUpdates` to find your `chat_id`

### 2. Get LLM API Key (free)
- **Groq** (recommended): [console.groq.com](https://console.groq.com)

### 3. Deploy to HF Spaces
1. Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space) (Gradio, free CPU)
2. Upload all files from this repo
3. Add Secrets in Space Settings (see `.env.example` for full list)

### 4. Set Up Persistence (Supabase)
1. Create a free project at [supabase.com](https://supabase.com) (no credit card)
2. Run this SQL in the SQL Editor:
```sql
CREATE TABLE market_analysis (
  time TIMESTAMPTZ NOT NULL,
  symbol TEXT NOT NULL,
  conflict_score INT,
  price NUMERIC,
  contradictions JSONB,
  llm_analysis TEXT,
  fear_greed JSONB,
  PRIMARY KEY (time, symbol)
);
```
3. Add `SUPABASE_URL` and `SUPABASE_KEY` as secrets

### 5. Set Up GitHub Actions Cron (Recommended)
This decouples scheduling from HF Spaces (which sleeps):

1. Push this repo to GitHub
2. Add all secrets in repo Settings > Secrets and Variables > Actions
3. The workflow at `.github/workflows/analysis-cron.yml` runs every hour automatically
4. The Gradio Space becomes a read-only dashboard

### 6. Keep-Alive (if using HF Spaces scheduler instead)
Use [cron-job.org](https://cron-job.org) (free) to ping your Space URL every 10 minutes.

## Optional: Twelve Data for Gold

For more reliable Gold data (recommended):
1. Register at [twelvedata.com](https://twelvedata.com/register) (free: 800 req/day)
2. Add `TWELVEDATA_API_KEY` as a secret
3. If not configured, falls back to yfinance (with weekend/gap data quality filtering)

## Tech Stack

- **Data**: Binance API (BTC), Twelve Data (Gold), yfinance (fallback), Alternative.me (Fear/Greed)
- **Analysis**: pandas-ta for indicators, custom contradiction engine with 7 weighted strategies
- **LLM**: Groq → Cerebras → SambaNova → Together AI → HF Inference (OpenAI-compatible)
- **Persistence**: Supabase (PostgreSQL, JSONB, free tier)
- **Scheduling**: GitHub Actions cron (primary) or HF Spaces background thread (fallback)
- **UI**: Gradio on Hugging Face Spaces
- **Alerts**: Telegram Bot API (gated by conflict score threshold)
