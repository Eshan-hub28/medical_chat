-- Copied verbatim from services/ingestion/db.py (SCHEMA_SQL, lines 14-77).
-- Must remain 100% identical to local Docker PostgreSQL (pgvector/pgvector:pg16) schema.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    source_org TEXT NOT NULL,
    title TEXT NOT NULL,
    specialty TEXT NOT NULL,
    region TEXT NOT NULL,
    year INTEGER NOT NULL,
    evidence_grade TEXT NOT NULL,
    evidence_tier SMALLINT NOT NULL,
    license TEXT NOT NULL,
    commercial_use BOOLEAN NOT NULL,
    license_status TEXT NOT NULL,
    refresh_schedule TEXT NOT NULL,
    owner TEXT NOT NULL,
    source_url TEXT NOT NULL,
    retrieved_date DATE NOT NULL,
    review_by_date DATE NOT NULL,
    sha256 TEXT NOT NULL,
    index_version TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    source_id TEXT NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    source_org TEXT NOT NULL,
    title TEXT NOT NULL,
    specialty TEXT NOT NULL,
    region TEXT NOT NULL,
    year INTEGER NOT NULL,
    evidence_tier SMALLINT NOT NULL,
    evidence_grade TEXT NOT NULL,
    topic_key TEXT NOT NULL,
    direction TEXT NOT NULL,
    license TEXT NOT NULL,
    commercial_use BOOLEAN NOT NULL,
    source_url TEXT NOT NULL,
    parent_section TEXT NOT NULL,
    section_type TEXT NOT NULL,
    review_by_date DATE NOT NULL,
    needs_freshness_review BOOLEAN NOT NULL,
    is_expired BOOLEAN NOT NULL,
    index_version TEXT NOT NULL,
    text TEXT NOT NULL,
    search_tsv tsvector GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(parent_section, '') || ' ' || text)
    ) STORED,
    embedding vector(512) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_chunks_search_tsv
    ON chunks USING gin (search_tsv);

CREATE INDEX IF NOT EXISTS idx_chunks_source_org
    ON chunks (source_org);

CREATE INDEX IF NOT EXISTS idx_chunks_content_hash
    ON chunks (content_hash);
