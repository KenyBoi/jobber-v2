from pathlib import Path


MIGRATION_PATH = Path("databases/backend/database/migrations/002_create_setup01_trade_journal_schema.sql")
TYPES_PATH = Path("databases/backend/database/schemas/setup01_trade_journal.ts")


def test_setup01_trade_journal_migration_contains_required_columns():
    content = MIGRATION_PATH.read_text(encoding="utf-8")

    required_snippets = [
        "CREATE TABLE IF NOT EXISTS setup01_trade_journal",
        "trade_id VARCHAR(128) NOT NULL UNIQUE",
        "setup_code VARCHAR(32) NOT NULL DEFAULT 'SETUP_01'",
        "invalidation_price NUMERIC(18,8) NOT NULL",
        "invalidation_basis VARCHAR(32) NOT NULL",
        "planned_risk_usd NUMERIC(12,4) NOT NULL",
        "trade_status VARCHAR(16) NOT NULL DEFAULT 'OPEN'",
        "outcome_code VARCHAR(16) NOT NULL DEFAULT 'OPEN'",
        "setup_context_json JSONB NOT NULL DEFAULT '{}'::jsonb",
        "outcome_context_json JSONB NOT NULL DEFAULT '{}'::jsonb",
        "ALTER TABLE setup01_trade_journal ENABLE ROW LEVEL SECURITY;",
    ]

    for snippet in required_snippets:
        assert snippet in content


def test_setup01_trade_journal_types_match_core_schema_contract():
    content = TYPES_PATH.read_text(encoding="utf-8")

    required_tokens = [
        "export type Setup01InvalidationBasis",
        "export type Setup01TradeStatus",
        "export type Setup01ExitReason",
        "export type Setup01OutcomeCode",
        "export interface Setup01TradeJournalRecord",
        "trade_id: string;",
        "invalidation_price: number;",
        "planned_risk_usd: number;",
        "outcome_context_json: Setup01OutcomeContext;",
    ]

    for token in required_tokens:
        assert token in content
