"""PostgreSQL pgvector + tsvector schema, upsert, and hybrid retrieval queries."""

from __future__ import annotations

import os
from typing import Any

from ingestion.manifest import ManifestSource
from ingestion.models import ChunkRecord

DEFAULT_DATABASE_URL = "postgresql://docpedia:docpedia_local_dev@localhost:5433/docpedia"

SCHEMA_SQL = """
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
"""

HYBRID_CANDIDATE_SQL = """
WITH vec_candidates AS (
    SELECT
        chunk_id,
        (1.0 - (embedding <=> %s::vector)) AS vector_score,
        ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector ASC) AS vec_rank
    FROM chunks
    ORDER BY embedding <=> %s::vector ASC
    LIMIT %s
),
bm25_candidates AS (
    SELECT
        chunk_id,
        ts_rank_cd(search_tsv, websearch_to_tsquery('english', %s)) AS bm25_score,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('english', %s)) DESC
        ) AS bm25_rank
    FROM chunks
    WHERE search_tsv @@ websearch_to_tsquery('english', %s)
    ORDER BY bm25_score DESC
    LIMIT %s
),
fused AS (
    SELECT
        COALESCE(v.chunk_id, b.chunk_id) AS chunk_id,
        COALESCE(v.vector_score, 0.0) AS vector_score,
        COALESCE(b.bm25_score, 0.0) AS bm25_score,
        (
            COALESCE(1.0 / (60.0 + v.vec_rank), 0.0)
            + COALESCE(1.0 / (60.0 + b.bm25_rank), 0.0)
        ) AS rrf_score
    FROM vec_candidates v
    FULL OUTER JOIN bm25_candidates b ON v.chunk_id = b.chunk_id
)
SELECT
    c.chunk_id,
    c.source_id,
    c.source_org,
    c.title,
    c.specialty,
    c.region,
    c.year,
    c.evidence_tier,
    c.evidence_grade,
    c.topic_key,
    c.direction,
    c.license,
    c.commercial_use,
    c.source_url,
    c.parent_section,
    c.section_type,
    c.review_by_date::text,
    c.needs_freshness_review,
    c.is_expired,
    c.index_version,
    c.text,
    f.vector_score,
    f.bm25_score,
    f.rrf_score
FROM fused f
JOIN chunks c ON c.chunk_id = f.chunk_id
ORDER BY f.rrf_score DESC
LIMIT %s;
"""


def resolve_database_url(explicit: str | None = None) -> str:
    """Resolve PostgreSQL connection URI from flag, env var, or local Docker default."""
    raw = (explicit or os.getenv("DATABASE_URL") or DEFAULT_DATABASE_URL).strip()
    # Normalize SQLAlchemy-style driver prefix for psycopg3
    if raw.startswith("postgresql+psycopg://"):
        return "postgresql://" + raw[len("postgresql+psycopg://") :]
    return raw


def connect_pg(database_url: str):
    """Open a psycopg3 connection with pgvector support registered."""
    import psycopg
    from pgvector.psycopg import register_vector

    conn = psycopg.connect(database_url)
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    conn.commit()
    register_vector(conn)
    return conn


def ensure_schema(conn: Any) -> None:
    """Apply idempotent PostgreSQL + pgvector schema migration."""
    with conn.cursor() as cur:
        cur.execute(SCHEMA_SQL)
    conn.commit()


def upsert_sources_and_chunks(
    conn: Any,
    *,
    sources: list[ManifestSource],
    chunks: list[ChunkRecord],
    embeddings: list[list[float]],
    index_version: str,
) -> tuple[int, int]:
    """Upsert manifest sources and replace/upsert their Gold chunks + embeddings."""
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings lengths must match")

    with conn.cursor() as cur:
        for src in sources:
            cur.execute(
                """
                INSERT INTO sources (
                    source_id, source_org, title, specialty, region, year,
                    evidence_grade, evidence_tier, license, commercial_use,
                    license_status, refresh_schedule, owner, source_url,
                    retrieved_date, review_by_date, sha256, index_version, updated_at
                ) VALUES (
                    %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s, %s, NOW()
                )
                ON CONFLICT (source_id) DO UPDATE SET
                    source_org = EXCLUDED.source_org,
                    title = EXCLUDED.title,
                    specialty = EXCLUDED.specialty,
                    region = EXCLUDED.region,
                    year = EXCLUDED.year,
                    evidence_grade = EXCLUDED.evidence_grade,
                    evidence_tier = EXCLUDED.evidence_tier,
                    license = EXCLUDED.license,
                    commercial_use = EXCLUDED.commercial_use,
                    license_status = EXCLUDED.license_status,
                    refresh_schedule = EXCLUDED.refresh_schedule,
                    owner = EXCLUDED.owner,
                    source_url = EXCLUDED.source_url,
                    retrieved_date = EXCLUDED.retrieved_date,
                    review_by_date = EXCLUDED.review_by_date,
                    sha256 = EXCLUDED.sha256,
                    index_version = EXCLUDED.index_version,
                    updated_at = NOW();
                """,
                (
                    src.source_id,
                    src.source_org,
                    src.title,
                    src.specialty,
                    src.region,
                    src.year,
                    src.evidence_grade,
                    src.evidence_tier,
                    src.license,
                    src.commercial_use,
                    src.license_status,
                    src.refresh_schedule,
                    src.owner,
                    src.source_url,
                    src.retrieved_date,
                    src.review_by_date,
                    src.sha256,
                    index_version,
                ),
            )
            cur.execute("DELETE FROM chunks WHERE source_id = %s;", (src.source_id,))

        for chunk, vec in zip(chunks, embeddings, strict=True):
            cur.execute(
                """
                INSERT INTO chunks (
                    chunk_id, content_hash, source_id, source_org, title, specialty,
                    region, year, evidence_tier, evidence_grade, topic_key, direction,
                    license, commercial_use, source_url, parent_section, section_type,
                    review_by_date, needs_freshness_review, is_expired, index_version,
                    text, embedding
                ) VALUES (
                    %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s
                )
                ON CONFLICT (chunk_id) DO UPDATE SET
                    text = EXCLUDED.text,
                    embedding = EXCLUDED.embedding,
                    index_version = EXCLUDED.index_version;
                """,
                (
                    chunk.chunk_id,
                    chunk.content_hash,
                    chunk.source_id,
                    chunk.source_org,
                    chunk.title,
                    chunk.specialty,
                    chunk.region,
                    chunk.year,
                    chunk.evidence_tier,
                    chunk.evidence_grade,
                    chunk.topic_key,
                    chunk.direction,
                    chunk.license,
                    chunk.commercial_use,
                    chunk.source_url,
                    chunk.parent_section,
                    chunk.section_type,
                    chunk.review_by_date,
                    chunk.needs_freshness_review,
                    chunk.is_expired,
                    chunk.index_version,
                    chunk.text,
                    vec,
                ),
            )

    conn.commit()
    return len(sources), len(chunks)


def query_hybrid_candidates(
    conn: Any,
    *,
    query_text: str,
    query_embedding: list[float],
    candidate_limit: int = 25,
) -> list[dict[str, Any]]:
    """Retrieve top 20-25 hybrid pgvector + tsvector candidates using RRF."""
    vec_literal = "[" + ",".join(f"{x:.8f}" for x in query_embedding) + "]"
    with conn.cursor() as cur:
        cur.execute(
            HYBRID_CANDIDATE_SQL,
            (
                vec_literal,
                vec_literal,
                vec_literal,
                candidate_limit,
                query_text,
                query_text,
                query_text,
                candidate_limit,
                candidate_limit,
            ),
        )
        cols = [desc.name for desc in cur.description]
        return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]
