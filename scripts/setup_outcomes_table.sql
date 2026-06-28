-- ═══════════════════════════════════════════════════════════
-- Cycle 0 Validation Harness — Forward Outcomes Table
-- ═══════════════════════════════════════════════════════════
-- Run this in the Supabase SQL Editor to create the
-- run_outcomes table that stores forward-looking returns
-- and realized volatility for each analysis snapshot.
--
-- This links to the existing market_analysis table via
-- (time, symbol) composite key.
-- ═══════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS run_outcomes (
    -- Link to market_analysis
    snapshot_time   TIMESTAMPTZ NOT NULL,
    symbol          TEXT        NOT NULL,

    -- Forward outcomes (filled in by backfill script)
    price_at_6h     NUMERIC,
    price_at_24h    NUMERIC,
    price_at_72h    NUMERIC,

    return_6h       NUMERIC,    -- (price_at_6h / snapshot_price - 1) * 100
    return_24h      NUMERIC,    -- (price_at_24h / snapshot_price - 1) * 100
    return_72h      NUMERIC,    -- (price_at_72h / snapshot_price - 1) * 100

    vol_6h          NUMERIC,    -- realized volatility (annualized) over +6h
    vol_24h         NUMERIC,    -- realized volatility (annualized) over +24h
    vol_72h         NUMERIC,    -- realized volatility (annualized) over +72h

    -- Metadata
    filled_at       TIMESTAMPTZ,  -- when backfill computed these values
    data_quality    TEXT DEFAULT 'complete',  -- 'complete', 'partial_6h', 'partial_24h', etc.

    PRIMARY KEY (snapshot_time, symbol)
);

-- Index for backfill queries (find rows without outcomes)
CREATE INDEX IF NOT EXISTS idx_run_outcomes_unfilled
    ON run_outcomes (filled_at)
    WHERE filled_at IS NULL;

-- Index for scoring queries
CREATE INDEX IF NOT EXISTS idx_run_outcomes_symbol
    ON run_outcomes (symbol);

-- ═══════════════════════════════════════════════════════════
-- Optional: View that joins analysis + outcomes for scoring
-- ═══════════════════════════════════════════════════════════
CREATE OR REPLACE VIEW analysis_with_outcomes AS
SELECT
    ma.time,
    ma.symbol,
    ma.conflict_score,
    ma.price AS snapshot_price,
    ma.contradictions,
    ma.fear_greed,
    ro.return_6h,
    ro.return_24h,
    ro.return_72h,
    ro.vol_6h,
    ro.vol_24h,
    ro.vol_72h,
    ro.data_quality,
    ro.filled_at
FROM market_analysis ma
LEFT JOIN run_outcomes ro
    ON ma.time = ro.snapshot_time
    AND ma.symbol = ro.symbol;
