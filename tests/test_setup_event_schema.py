from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_versioned_setup_event_migration_tracks_candidate_setups_separately() -> None:
    sql = (
        REPO_ROOT / "databases" / "supabase" / "migrations" / "007_setup_events.sql"
    ).read_text(encoding="utf-8")

    assert "CREATE TABLE IF NOT EXISTS setup_events" in sql
    assert "linked_trade_id TEXT REFERENCES live_trades(trade_id)" in sql
    assert "setup_context JSONB NOT NULL DEFAULT '{}'::jsonb" in sql
    assert "reason_code TEXT NOT NULL" in sql
    assert "Allow service role read" in sql
    assert "Allow service role insert" in sql
    assert "Candidate setup occurrences recorded independently from live trade executions" in sql


def test_consolidated_supabase_schema_includes_setup_events() -> None:
    sql = (REPO_ROOT / "supabase_schema.sql").read_text(encoding="utf-8")

    assert "CREATE TABLE IF NOT EXISTS setup_events" in sql
    assert "linked_trade_id TEXT REFERENCES strategy_trades(trade_id)" in sql
    assert "setup_timestamp TIMESTAMPTZ NOT NULL" in sql
    assert "reason_code TEXT NOT NULL" in sql
