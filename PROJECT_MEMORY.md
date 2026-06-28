# PROJECT MEMORY — Market Contradiction Bot
## EONL Protocol Tracking

> This file is append-only. Each session appends its findings. Never edit prior entries.

---

### Session 0 — 2026-06-28 — Initial Audit & Cycle 0 Harness Build

**Session Goal:** Deep audit of codebase + build Cycle 0 validation harness (EONL mandatory prerequisite).

**Last session claims to verify:** N/A — first EONL session.

**Audit Findings (CORRECTIONS to EONL assumptions):**
- Telegram threshold gating: WORKING CORRECTLY. `app.py:163-173` and `scripts/run_analysis.py:88-98` both gate by `CONFLICT_SCORE_NOTICE`. EONL claim of "unconditional sending" was wrong for current codebase.
- `CONFLICT_SCORE_NOTICE` (40): USED in both entry points. `CONFLICT_SCORE_WARNING` (60) and `CONFLICT_SCORE_HIGH` (80): defined in `config.py:52-53` but NEVER imported. Instead, hardcoded `80`, `60`, `40` appear in `telegram_notifier.py:80-87`, `llm_engine.py:144-150`, `app.py:257`.

**Confirmed Bugs Found:**
1. `CONFLICT_SCORE_WARNING` and `CONFLICT_SCORE_HIGH` defined but unused (magic numbers used instead)
2. yfinance fallback ignores requested `limit` parameter — `fetch_btc_daily(90)` returns 60 days via fallback
3. `_fetch_yfinance` has no retry logic (unlike `_request_with_retry` used by primary sources)
4. Cerebras model discovery `[m["id"] for m in models]` silently swallows KeyError on malformed responses

**Deep Research Findings:**
1. RSI/MACD/BB vanilla parameters are the most crowded in quant finance. BTC has residual edge (retail-dense), Gold is heavily arbitraged. Both decaying.
2. Walk-forward validation: rolling 2-3yr IS / 3-6mo OOS windows, embargo periods, minimum ~200-500 events for significance.
3. Permutation tests (1000-5000 shuffles) + Benjamini-Hochberg FDR correction mandatory for 7 strategies.
4. Gold-BTC correlation breakdown signal has different meaning in risk-on vs risk-off. Free regime stack: VIX>22, 10Y-2Y spread<0, S&P<MA200.
5. Current dual-source redundancy (Binance/Twelve Data + yfinance) is reasonable.

**Cycle 0 Deliverables Built:**
- `scripts/setup_outcomes_table.sql` — Supabase schema for `run_outcomes` table
- `scripts/backfill_outcomes.py` — Computes realized returns/volatility at +6h/+24h/+72h
- `scripts/score_strategies.py` — Bucketing, permutation tests, BH correction, honest reporting
- Updated `.github/workflows/analysis-cron.yml` — Added backfill job
- `PROJECT_MEMORY.md` and `REPAIR_LEDGER.md` — EONL tracking infrastructure

**Validation Harness Status:** BUILT. Cannot run end-to-end without Supabase credentials configured. Dry-run mode available via `--dry-run` flag.

**What needs to happen next:**
1. Run `setup_outcomes_table.sql` in Supabase SQL Editor
2. Configure `SUPABASE_URL` and `SUPABASE_KEY` as GitHub secrets
3. Wait 72+ hours for first snapshots to have complete forward outcomes
4. Run `python scripts/score_strategies.py` to get first validation numbers
5. Even with thin data, the script will report honestly with confidence intervals

**Honest Status:** The conflict score is unvalidated theater until the scoring script shows real numbers. This is known and documented.
