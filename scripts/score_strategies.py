#!/usr/bin/env python3
"""
Cycle 0 Validation Harness — Strategy Scoring Script

Buckets historical conflict scores and tests whether forward outcomes
actually differ by bucket using permutation tests and Benjamini-Hochberg
FDR correction.

Usage:
    python scripts/score_strategies.py                  # full run with 1000 permutations
    python scripts/score_strategies.py --permutations 5000  # more permutations
    python scripts/score_strategies.py --min-samples 5     # override min samples check
    python scripts/score_strategies.py --symbol BTC/USD    # filter by symbol

Environment variables required:
    SUPABASE_URL, SUPABASE_KEY

Exit condition for Cycle 0: this script outputs real numbers —
hit rate, mean forward move by bucket, p-value vs shuffled baseline —
pointed at real logged history. Thin data with honest "not enough
samples yet" is acceptable. A skipped script is not.
"""

import argparse
import json
import logging
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.persistence import _get_client

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("score")

# Score buckets matching the alert thresholds
BUCKETS = [
    ("0-39 (Low)", 0, 39),
    ("40-59 (Notice)", 40, 59),
    ("60-79 (Warning)", 60, 79),
    ("80-100 (High)", 80, 100),
]

# Strategy names matching the contradiction engine order
STRATEGY_NAMES = [
    "Price-RSI Divergence",
    "MACD vs Trend",
    "Volume-Price Divergence",
    "Gold-BTC Correlation Breakdown",
    "BB Squeeze vs Momentum",
    "Multi-Timeframe Contradiction",
    "Fear/Greed vs Price",
]

# Minimum samples per bucket to report statistics
DEFAULT_MIN_SAMPLES = 3


def load_joined_data(symbol=None):
    """
    Load analysis data joined with outcomes from Supabase.
    Uses the analysis_with_outcomes view if available,
    otherwise joins manually.
    """
    client = _get_client()
    if client is None:
        logger.error("Supabase not configured. Set SUPABASE_URL and SUPABASE_KEY.")
        sys.exit(1)

    # Try the view first
    try:
        query = client.table("analysis_with_outcomes").select("*")
        if symbol:
            query = query.eq("symbol", symbol)
        query = query.order("time", desc=False)
        result = query.execute()
        if result.data:
            logger.info(f"Loaded {len(result.data)} rows from analysis_with_outcomes view")
            return result.data
    except Exception:
        pass  # View might not exist, fall back to manual join

    # Manual join: load market_analysis and run_outcomes separately
    try:
        ma_query = client.table("market_analysis").select("*")
        if symbol:
            ma_query = ma_query.eq("symbol", symbol)
        ma_query = ma_query.order("time", desc=False)
        ma_result = ma_query.execute()
        snapshots = ma_result.data if ma_result.data else []

        ro_result = client.table("run_outcomes").select("*").execute()
        outcomes = {}
        if ro_result.data:
            for r in ro_result.data:
                outcomes[(r["snapshot_time"], r["symbol"])] = r

        # Join
        joined = []
        for snap in snapshots:
            key = (snap["time"], snap["symbol"])
            outcome = outcomes.get(key, {})
            row = {**snap, **outcome}
            joined.append(row)

        logger.info(f"Manual join: {len(snapshots)} snapshots, {len(outcomes)} outcomes, {len(joined)} joined")
        return joined

    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        sys.exit(1)


def extract_strategy_scores(contradictions_json):
    """
    Parse the contradictions JSONB and extract per-strategy scores.
    Returns dict: strategy_name -> {score, triggered}
    """
    if isinstance(contradictions_json, str):
        contradictions = json.loads(contradictions_json)
    elif isinstance(contradictions_json, list):
        contradictions = contradictions_json
    else:
        return {}

    result = {}
    for c in contradictions:
        name = c.get("name", "Unknown")
        result[name] = {
            "score": c.get("score", 0.0),
            "triggered": c.get("triggered", False),
        }

    return result


def bucket_stats(data, return_field, min_samples=None):
    """
    Compute per-bucket statistics for a given return field.
    Returns dict with bucket name -> {count, mean, median, std, hit_rate}.
    """
    if min_samples is None:
        min_samples = DEFAULT_MIN_SAMPLES

    stats = {}

    for bucket_name, low, high in BUCKETS:
        bucket_returns = []
        for row in data:
            score = row.get("conflict_score")
            ret = row.get(return_field)
            if score is not None and ret is not None and low <= score <= high:
                bucket_returns.append(float(ret))

        n = len(bucket_returns)
        if n < min_samples:
            stats[bucket_name] = {
                "count": n,
                "mean": None,
                "median": None,
                "std": None,
                "hit_rate": None,
                "note": f"Insufficient data ({n} samples, need {min_samples}+)",
            }
        else:
            arr = np.array(bucket_returns)
            # Hit rate: |return| > 0.5% (the contradiction "predicted" a meaningful move)
            hit_rate = np.mean(np.abs(arr) > 0.5) * 100

            stats[bucket_name] = {
                "count": n,
                "mean": round(float(np.mean(arr)), 4),
                "median": round(float(np.median(arr)), 4),
                "std": round(float(np.std(arr, ddof=1)), 4),
                "hit_rate": round(float(hit_rate), 1),
            }

    return stats


def permutation_test(
    data,
    return_field,
    n_permutations=1000,
):
    """
    Permutation test: does the actual difference in mean returns between
    high-score (>=60) and low-score (<60) buckets beat random shuffling?

    Returns p-value (fraction of shuffled differences >= actual difference).
    Returns None if insufficient data.
    """
    high_returns = []
    low_returns = []

    for row in data:
        score = row.get("conflict_score")
        ret = row.get(return_field)
        if score is not None and ret is not None:
            if score >= 60:
                high_returns.append(float(ret))
            else:
                low_returns.append(float(ret))

    if len(high_returns) < 3 or len(low_returns) < 3:
        return None

    actual_diff = abs(np.mean(high_returns) - np.mean(low_returns))

    # Combine and shuffle
    all_returns = np.array(high_returns + low_returns)
    n_high = len(high_returns)
    n_total = len(all_returns)

    count_extreme = 0
    for _ in range(n_permutations):
        np.random.shuffle(all_returns)
        shuffled_diff = abs(np.mean(all_returns[:n_high]) - np.mean(all_returns[n_high:]))
        if shuffled_diff >= actual_diff:
            count_extreme += 1

    p_value = count_extreme / n_permutations
    return round(p_value, 4)


def benjamini_hochberg(p_values, q=0.05):
    """
    Apply Benjamini-Hochberg FDR correction.

    Args:
        p_values: list of (strategy_name, p_value) tuples
        q: desired false discovery rate (default 0.05)

    Returns:
        list of dicts with {name, p_value, threshold, significant, rank}
    """
    # Sort by p-value
    sorted_pv = sorted(p_values, key=lambda x: x[1])
    m = len(sorted_pv)

    results = []
    for rank, (name, pval) in enumerate(sorted_pv, 1):
        threshold = (rank / m) * q
        results.append({
            "name": name,
            "p_value": pval,
            "threshold": round(threshold, 4),
            "significant": pval <= threshold,
            "rank": rank,
        })

    return results


def run_full_scoring(
    symbol=None,
    n_permutations=1000,
    min_samples=None,
):
    """Run the full scoring pipeline."""

    if min_samples is None:
        min_samples = DEFAULT_MIN_SAMPLES

    logger.info(f"Loading data (symbol={symbol}, permutations={n_permutations})")
    data = load_joined_data(symbol)

    if not data:
        logger.error("No data found. Run the analysis pipeline first.")
        print("\n" + "=" * 60)
        print("CYCLE 0 VALIDATION REPORT")
        print("=" * 60)
        print("\n❌ NO DATA AVAILABLE")
        print("   Run the analysis pipeline to populate market_analysis table.")
        print("   Then run backfill_outcomes.py to compute forward outcomes.")
        print("=" * 60)
        return

    # Separate data with outcomes from data without
    with_outcomes = [d for d in data if d.get("return_24h") is not None]
    without_outcomes = [d for d in data if d.get("return_24h") is None]

    print("\n" + "=" * 70)
    print("  CYCLE 0 VALIDATION REPORT — Market Contradiction Bot")
    print("  Generated:", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
    print("=" * 70)

    print(f"\n📊 DATA SUMMARY")
    print(f"   Total snapshots: {len(data)}")
    print(f"   With forward outcomes: {len(with_outcomes)}")
    print(f"   Without outcomes (run backfill): {len(without_outcomes)}")

    if not with_outcomes:
        print("\n⚠️  NO SNAPSHOTS HAVE FORWARD OUTCOMES YET")
        print("   Run: python scripts/backfill_outcomes.py")
        print("   Need at least 72 hours of data accumulation.")
        print("=" * 70)
        return

    # ── Section 1: Composite Score Bucketing ──
    print(f"\n{'─' * 70}")
    print("  1. COMPOSITE CONFLICT SCORE vs FORWARD RETURNS")
    print(f"{'─' * 70}")

    for return_field, label in [
        ("return_6h", "+6h Return"),
        ("return_24h", "+24h Return"),
        ("return_72h", "+72h Return"),
    ]:
        print(f"\n  📈 {label} by Conflict Score Bucket:")
        stats = bucket_stats(with_outcomes, return_field, min_samples)

        print(f"  {'Bucket':<20} {'Count':>6} {'Mean %':>10} {'Median %':>10} {'Std %':>10} {'Hit Rate':>10}")
        print(f"  {'─' * 66}")

        for bucket_name, s in stats.items():
            if s["mean"] is None:
                print(f"  {bucket_name:<20} {s['count']:>6} {'N/A':>10} {'N/A':>10} {'N/A':>10} {'N/A':>10}")
                print(f"    → {s['note']}")
            else:
                print(
                    f"  {bucket_name:<20} {s['count']:>6} "
                    f"{s['mean']:>+10.4f} {s['median']:>+10.4f} {s['std']:>10.4f} "
                    f"{s['hit_rate']:>9.1f}%"
                )

    # ── Section 2: Permutation Tests (Composite Score) ──
    print(f"\n{'─' * 70}")
    print("  2. PERMUTATION TESTS — Composite Score (high ≥60 vs low <60)")
    print(f"{'─' * 70}")

    composite_p_values = []
    for return_field, label in [
        ("return_6h", "+6h"),
        ("return_24h", "+24h"),
        ("return_72h", "+72h"),
    ]:
        pval = permutation_test(with_outcomes, return_field, n_permutations)
        if pval is not None:
            composite_p_values.append((f"Composite Score ({label})", pval))
            status = "✅ SIGNIFICANT" if pval < 0.05 else "❌ NOT SIGNIFICANT"
            print(f"\n  {label} Return: p-value = {pval:.4f}  {status}")
        else:
            print(f"\n  {label} Return: INSUFFICIENT DATA (need ≥3 in each bucket)")

    # ── Section 3: Per-Strategy Analysis ──
    print(f"\n{'─' * 70}")
    print("  3. PER-STRATEGY ANALYSIS")
    print(f"{'─' * 70}")

    strategy_p_values = []

    for strategy_name in STRATEGY_NAMES:
        # Separate returns by whether this strategy was triggered
        triggered_returns_24h = []
        not_triggered_returns_24h = []

        for row in with_outcomes:
            contradictions = extract_strategy_scores(row.get("contradictions"))
            if strategy_name not in contradictions:
                continue

            ret_24h = row.get("return_24h")
            if ret_24h is None:
                continue

            if contradictions[strategy_name]["triggered"]:
                triggered_returns_24h.append(float(ret_24h))
            else:
                not_triggered_returns_24h.append(float(ret_24h))

        n_triggered = len(triggered_returns_24h)
        n_not_triggered = len(not_triggered_returns_24h)

        print(f"\n  📌 {strategy_name}")
        print(f"     Triggered: {n_triggered} | Not triggered: {n_not_triggered}")

        if n_triggered >= 3 and n_not_triggered >= 3:
            mean_triggered = np.mean(triggered_returns_24h)
            mean_not_triggered = np.mean(not_triggered_returns_24h)
            hit_triggered = np.mean(np.abs(np.array(triggered_returns_24h)) > 0.5) * 100
            hit_not_triggered = np.mean(np.abs(np.array(not_triggered_returns_24h)) > 0.5) * 100

            # Permutation test for this strategy
            all_rets = triggered_returns_24h + not_triggered_returns_24h
            actual_diff = abs(mean_triggered - mean_not_triggered)
            n_t = len(triggered_returns_24h)
            count_extreme = 0
            for _ in range(n_permutations):
                np.random.shuffle(all_rets)
                shuf_diff = abs(np.mean(all_rets[:n_t]) - np.mean(all_rets[n_t:]))
                if shuf_diff >= actual_diff:
                    count_extreme += 1
            pval = count_extreme / n_permutations

            strategy_p_values.append((strategy_name, pval))

            print(f"     Mean 24h return (triggered):     {mean_triggered:+.4f}%")
            print(f"     Mean 24h return (not triggered): {mean_not_triggered:+.4f}%")
            print(f"     Hit rate (triggered):     {hit_triggered:.1f}%")
            print(f"     Hit rate (not triggered): {hit_not_triggered:.1f}%")
            print(f"     p-value: {pval:.4f}  {'✅' if pval < 0.05 else '❌'}")
        else:
            print(f"     ⚠️  Insufficient data for statistical test")

    # ── Section 4: Benjamini-Hochberg FDR Correction ──
    all_p_values = composite_p_values + strategy_p_values

    if all_p_values:
        print(f"\n{'─' * 70}")
        print("  4. BENJAMINI-HOCHBERG FDR CORRECTION")
        print(f"     (Controlling false discovery rate at q=0.05 across {len(all_p_values)} tests)")
        print(f"{'─' * 70}")

        bh_results = benjamini_hochberg(all_p_values, q=0.05)

        print(f"\n  {'Rank':>4} {'Test':<40} {'p-value':>10} {'Threshold':>10} {'Pass?':>8}")
        print(f"  {'─' * 74}")

        for r in bh_results:
            status = "✅ YES" if r["significant"] else "❌ NO"
            print(
                f"  {r['rank']:>4} {r['name']:<40} "
                f"{r['p_value']:>10.4f} {r['threshold']:>10.4f} {status:>8}"
            )

        n_significant = sum(1 for r in bh_results if r["significant"])
        print(f"\n  Result: {n_significant}/{len(bh_results)} tests survive BH correction")

        if n_significant == 0:
            print("\n  ⚠️  NO STRATEGIES SURVIVE BH CORRECTION")
            print("  This means: with current data, we cannot reject the null hypothesis")
            print("  that the conflict score is indistinguishable from random labeling.")
            print("  This is expected with thin data. Re-run after 4-6 weeks of accumulation.")
    else:
        print("\n  ⚠️  No p-values to correct (insufficient data)")

    # ── Section 5: Honest Assessment ──
    print(f"\n{'─' * 70}")
    print("  5. HONEST ASSESSMENT")
    print(f"{'─' * 70}")

    total_samples = len(with_outcomes)
    if total_samples < 50:
        print(f"\n  🔴 THIN DATA ({total_samples} samples with outcomes)")
        print(f"  Statistical power is very low. Results are not trustworthy.")
        print(f"  Continue accumulating data. Re-run after 4-6 weeks.")
        print(f"  Minimum recommended: 200+ samples per bucket for meaningful tests.")
    elif total_samples < 200:
        print(f"\n  🟡 MODERATE DATA ({total_samples} samples with outcomes)")
        print(f"  Some statistical power, but wide confidence intervals.")
        print(f"  Treat results as preliminary. Continue accumulating.")
    else:
        print(f"\n  🟢 SUFFICIENT DATA ({total_samples} samples with outcomes)")
        print(f"  Results should have reasonable statistical power.")

    # Check if any strategy actually discriminates
    if all_p_values:
        surviving = [r for r in bh_results if r["significant"]]
        if surviving:
            print(f"\n  The following tests are statistically significant after BH correction:")
            for r in surviving:
                print(f"    ✅ {r['name']} (p={r['p_value']:.4f})")
            print(f"\n  These signals MAY have predictive value. Validate with more data.")
        else:
            print(f"\n  No signals survive BH correction at q=0.05.")
            print(f"  The conflict score is currently UNVALIDATED.")

    print(f"\n{'=' * 70}")
    print(f"  Cycle 0 validation complete. Update REPAIR_LEDGER.md with results.")
    print(f"{'=' * 70}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Cycle 0 scoring: validate contradiction strategies against forward returns"
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=1000,
        help="Number of permutations for statistical tests (default: 1000)",
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default=None,
        help="Filter by symbol (e.g., 'BTC/USD')",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=None,
        help="Override minimum samples per bucket",
    )
    args = parser.parse_args()

    run_full_scoring(
        symbol=args.symbol,
        n_permutations=args.permutations,
        min_samples=args.min_samples,
    )


if __name__ == "__main__":
    main()
