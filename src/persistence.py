"""
Persistence Layer
Stores analysis snapshots in Supabase (free tier: 500MB, no credit card).
If Supabase is not configured, gracefully falls back to in-memory only.
"""
import json
import logging
from datetime import datetime, timezone

from src.config import SUPABASE_URL, SUPABASE_KEY

logger = logging.getLogger(__name__)

_supabase_client = None


def _get_client():
    """Lazy-init Supabase client (avoids import error if package missing)."""
    global _supabase_client
    if _supabase_client is not None:
        return _supabase_client
    if not SUPABASE_URL or not SUPABASE_KEY:
        return None
    try:
        from supabase import create_client
        _supabase_client = create_client(SUPABASE_URL, SUPABASE_KEY)
        logger.info("Supabase client initialized")
        return _supabase_client
    except ImportError:
        logger.warning("supabase-py not installed — persistence disabled")
        return None
    except Exception as e:
        logger.error(f"Failed to init Supabase: {e}")
        return None


def persist_analysis(analysis, llm_analysis: str) -> bool:
    """
    Store an AnalysisSnapshot + LLM output to Supabase.

    Schema (market_analysis table):
        time        TIMESTAMPTZ  (primary key part)
        symbol      TEXT         (primary key part)
        conflict_score  INT
        price       NUMERIC
        contradictions  JSONB
        llm_analysis    TEXT
        fear_greed  JSONB
    """
    client = _get_client()
    if client is None:
        return False

    try:
        row = {
            "time": datetime.now(timezone.utc).isoformat(),
            "symbol": analysis.asset,
            "conflict_score": analysis.conflict_score,
            "price": analysis.current_price,
            "contradictions": json.dumps([
                {
                    "name": c.name,
                    "triggered": c.triggered,
                    "score": c.score,
                    "description": c.description,
                    "details": c.details,
                }
                for c in analysis.contradictions
            ]),
            "llm_analysis": llm_analysis,
            "fear_greed": json.dumps(analysis.fear_greed),
        }
        client.table("market_analysis").insert(row).execute()
        logger.info(f"Persisted analysis for {analysis.asset} (score={analysis.conflict_score})")
        return True
    except Exception as e:
        logger.error(f"Failed to persist analysis: {e}")
        return False


def load_recent_analyses(symbol: str = None, limit: int = 50) -> list:
    """
    Load recent analysis records from Supabase.
    Returns list of dicts, most recent first.
    """
    client = _get_client()
    if client is None:
        return []

    try:
        query = client.table("market_analysis").select("*").order("time", desc=True).limit(limit)
        if symbol:
            query = query.eq("symbol", symbol)
        result = query.execute()
        return result.data if result.data else []
    except Exception as e:
        logger.error(f"Failed to load analyses: {e}")
        return []
