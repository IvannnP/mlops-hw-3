"""PostgreSQL: диалоги, сообщения, запросы, память (источник истины), предложения, журнал инструментов, трассы.

Векторные данные тут не лежат — они в Qdrant. Таблицы kb_* — это исходный текст документов и фрагментов,
по ним Qdrant можно пересобрать.
"""
import json

import asyncpg

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations(
    id UUID PRIMARY KEY, user_id TEXT NOT NULL, tenant_id TEXT NOT NULL, space TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS requests(
    id UUID PRIMARY KEY, conversation_id UUID NOT NULL REFERENCES conversations(id),
    user_id TEXT NOT NULL, space TEXT NOT NULL, idempotency_key TEXT NOT NULL, body_hash TEXT NOT NULL,
    state TEXT NOT NULL, stop_reason TEXT, error JSONB, config_name TEXT, config_version TEXT,
    index_version TEXT, trace_id TEXT, user_text TEXT, final_text TEXT, result JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(), finished_at TIMESTAMPTZ,
    ttft_ms DOUBLE PRECISION, duration_ms DOUBLE PRECISION,
    llm_calls INT DEFAULT 0, llm_retries INT DEFAULT 0, tool_calls INT DEFAULT 0,
    input_tokens INT DEFAULT 0, output_tokens INT DEFAULT 0, cost_usd DOUBLE PRECISION, cost_source TEXT,
    UNIQUE(user_id, space, idempotency_key));
-- политика параллельных сообщений: в одном диалоге максимум один выполняющийся запрос
CREATE UNIQUE INDEX IF NOT EXISTS one_running_per_conversation ON requests(conversation_id) WHERE state = 'running';
CREATE TABLE IF NOT EXISTS messages(
    id BIGSERIAL PRIMARY KEY, conversation_id UUID NOT NULL REFERENCES conversations(id),
    request_id UUID NOT NULL REFERENCES requests(id), role TEXT NOT NULL, content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS memories(
    id UUID PRIMARY KEY, user_id TEXT NOT NULL, space TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
    version INT NOT NULL DEFAULT 1, indexed_version INT NOT NULL DEFAULT 0, deleted_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(), updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE(user_id, space, key));
CREATE TABLE IF NOT EXISTS proposals(
    id UUID PRIMARY KEY, conversation_id UUID NOT NULL REFERENCES conversations(id), request_id UUID,
    user_id TEXT NOT NULL, tenant_id TEXT NOT NULL, space TEXT NOT NULL, payload JSONB NOT NULL,
    content_hash TEXT NOT NULL, status TEXT NOT NULL, ticket_id TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(), updated_at TIMESTAMPTZ NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS confirmations(
    user_id TEXT NOT NULL, space TEXT NOT NULL, idempotency_key TEXT NOT NULL, proposal_id UUID NOT NULL,
    status TEXT NOT NULL, result JSONB, attempts INT NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(), updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY(user_id, space, idempotency_key));
CREATE TABLE IF NOT EXISTS tool_log(
    id BIGSERIAL PRIMARY KEY, request_id UUID, user_id TEXT NOT NULL, space TEXT NOT NULL, tool TEXT NOT NULL,
    args JSONB, ok BOOLEAN NOT NULL, error_code TEXT, result JSONB, duration_ms DOUBLE PRECISION,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS traces(
    request_id UUID PRIMARY KEY, trace_id TEXT, spans JSONB NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS kb_documents(
    document_id TEXT NOT NULL, version INT NOT NULL, title TEXT NOT NULL, text TEXT NOT NULL, scope TEXT NOT NULL,
    tenant_id TEXT, status TEXT NOT NULL, source_kind TEXT NOT NULL, content_hash TEXT NOT NULL,
    is_current BOOLEAN NOT NULL, indexed_params TEXT, updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY(document_id, version));
CREATE TABLE IF NOT EXISTS kb_chunks(
    chunk_id TEXT PRIMARY KEY, document_id TEXT NOT NULL, version INT NOT NULL, ord INT NOT NULL,
    text TEXT NOT NULL, start_char INT NOT NULL, end_char INT NOT NULL,
    FOREIGN KEY(document_id, version) REFERENCES kb_documents(document_id, version) ON DELETE CASCADE);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value JSONB NOT NULL);
"""


async def _init(conn):
    await conn.set_type_codec("jsonb", encoder=lambda v: json.dumps(v, ensure_ascii=False),
                              decoder=json.loads, schema="pg_catalog")


async def create_pool(url: str) -> asyncpg.Pool:
    pool = await asyncpg.create_pool(url, min_size=1, max_size=12, init=_init, command_timeout=15)
    async with pool.acquire() as conn:
        # одна блокировка на DDL, чтобы два процесса на старте не подрались
        async with conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock(424242)")
            await conn.execute(SCHEMA)
    return pool


async def ensure_database(url: str):
    """Создаёт базу из URL, если её ещё нет (нужно для отдельной тестовой базы)."""
    base, name = url.rsplit("/", 1)
    conn = await asyncpg.connect(base + "/postgres")
    try:
        if not await conn.fetchval("SELECT 1 FROM pg_database WHERE datname=$1", name):
            await conn.execute(f'CREATE DATABASE "{name}"')
    finally:
        await conn.close()
