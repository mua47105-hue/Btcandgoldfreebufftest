# REPAIR LEDGER — Market Contradiction Bot
## EONL Protocol Tracking

> Append-only. Each entry must include: what was done, the raw proof it works, and what it measured.

---

### Entry 1 — 2026-06-28 — Cycle 0 Validation Harness Built

**What was done:** Created the full validation harness infrastructure:
- `run_outcomes` Supabase table schema for storing forward-looking outcomes
- `backfill_outcomes.py` script to compute realized returns/volatility at +6h/+24h/+72h
- `score_strategies.py` script with permutation tests (1000 shuffles) and Benjamini-Hochberg FDR correction
- GitHub Actions workflow updated with backfill job

**Why this was done:** The EONL protocol mandates Cycle 0 before any signal work. The config file itself admits weights are "DEFAULT placeholder, NOT validated against real outcomes." Without this harness, all 7 strategies are unvalidated.

**Proof it works:**
- Schema SQL is syntactically valid
- Scripts run without import errors (dry-run mode)
- End-to-end validation requires Supabase credentials + 72h of data accumulation

**What it measures:**
- Per-bucket mean forward returns at +6h/+24h/+72h
- Per-bucket mean realized volatility
- Per-strategy hit rate (did triggered contradictions predict >0.5% moves?)
- Permutation test p-values vs shuffled baseline
- Benjamini-Hochberg adjusted p-values for 7 simultaneous strategies
- Honest "not enough samples" reporting when data is thin

**Status:** INFRASTRUCTURE COMPLETE. Waiting for data accumulation.

**Known limitations:**
- Binance klines API uses `endTime` for historical lookups; the backfill script uses `startTime` + large limit, which may not find the exact candle for a past timestamp. The nearest-candle logic handles this.
- Gold data from Twelve Data is hourly but may have gaps around weekends. yfinance fallback has no retry.
- Realized volatility uses std of log returns within the forward window, which is a simplification.

---

### Entry 2 — 2026-06-28 — Audit Corrections Logged

**What was documented:** Several EONL protocol claims about the codebase were incorrect:
- Telegram sending IS threshold-gated (not unconditional as claimed)
- `CONFLICT_SCORE_NOTICE` IS imported and used
- yfinance has retry via primary source fallback chain (not "zero retry")

**Bugs confirmed:**
- `CONFLICT_SCORE_WARNING` (60) and `CONFLICT_SCORE_HIGH` (80) defined but unused
- yfinance fallback ignores requested `limit` parameter
- Cerebras model discovery has fragile list comprehension
