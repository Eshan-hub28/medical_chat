"""Unified hybrid (vector + keyword RRF) retrieval backends for local Postgres & Aurora Data API."""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

logger = logging.getLogger(__name__)

# Single source of truth for non-production environments where dev/non-commercial
# knowledge-base chunks (prod_allowed = FALSE) may be returned for testing.
# Fail-closed: every other normalized ENVIRONMENT value enforces prod_allowed = TRUE.
NON_PROD_ENVIRONMENTS: frozenset[str] = frozenset({"dev", "chat-dev", "local"})

DEFAULT_LOCAL_DATABASE_URL = "postgresql://docpedia:docpedia_local_dev@localhost:5433/docpedia"
DEFAULT_DB_NAME = "docpedia"
DEFAULT_AWS_REGION = "ap-south-1"
DEFAULT_CANDIDATE_POOL = 25
DEFAULT_RESUME_DELAYS: tuple[float, ...] = (1.5, 3.0, 4.5, 6.0)
DEFAULT_MAX_RESUME_WAIT_S = 15.0

_NAMED_PARAM_RE = re.compile(r"(?<!:):([a-z_][a-z0-9_]*)")


class RetrievalConfigError(ValueError):
    """Raised when retrieval configuration (e.g., RETRIEVAL_BACKEND) is missing or invalid."""


class KnowledgeBaseWaking(RuntimeError):
    """Raised when Aurora Serverless v2 is auto-resuming from 0 ACU past the request budget."""

    def __init__(
        self,
        message: str = "Aurora knowledge base is waking from auto-pause",
        *,
        retry_after_s: int = 20,
    ) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


@dataclass(frozen=True)
class Candidate:
    """Single hybrid-retrieval candidate returned identically by local & Aurora backends."""

    chunk_id: str
    source_id: str
    source_org: str
    title: str
    specialty: str | None = None
    region: str | None = None
    year: int | None = None
    evidence_tier: int = 6
    topic_key: str | None = None
    direction: str | None = None
    source_url: str = ""
    parent_section: str = ""
    needs_freshness_review: bool = False
    is_expired: bool = False
    index_version: str = "pgvector-v1"
    text: str = ""
    prod_allowed: bool = False
    vector_score: float = 0.0
    keyword_score: float = 0.0
    rrf_score: float = 0.0


# ONE shared SQL template used identically by both psycopg and RDS Data API backends.
# Keyword search builds an OR tsquery cleanly via plainto_tsquery('english', :q_text),
# handling empty / stop-word-only inputs as NULL::tsquery so no empty to_tsquery() notice fires.
HYBRID_SEARCH_SQL = """
WITH kw_query AS (
    SELECT
        CASE
            WHEN pt.q_txt = '' THEN NULL::tsquery
            ELSE replace(pt.q_txt, ' & ', ' | ')::tsquery
        END AS q
    FROM (
        SELECT plainto_tsquery('english', :q_text)::text AS q_txt
    ) pt
),
vec AS (
    SELECT
        c.chunk_id,
        (1.0 - (c.embedding <=> CAST(:q_emb AS vector)))::double precision AS vector_score,
        ROW_NUMBER() OVER (
            ORDER BY c.embedding <=> CAST(:q_emb AS vector) ASC, c.chunk_id ASC
        ) AS vector_rank
    FROM chunks c
    JOIN sources s ON s.source_id = c.source_id
    WHERE c.is_expired = FALSE
      AND (
          CAST(:require_prod AS boolean) = FALSE
          OR (c.prod_allowed = TRUE AND s.prod_allowed = TRUE)
      )
    ORDER BY c.embedding <=> CAST(:q_emb AS vector) ASC, c.chunk_id ASC
    LIMIT :n_candidates
),
kw AS (
    SELECT
        c.chunk_id,
        ts_rank_cd(c.search_tsv, kq.q, 32)::double precision AS keyword_score,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(c.search_tsv, kq.q, 32) DESC, c.chunk_id ASC
        ) AS keyword_rank
    FROM chunks c
    JOIN sources s ON s.source_id = c.source_id
    CROSS JOIN kw_query kq
    WHERE kq.q IS NOT NULL
      AND c.is_expired = FALSE
      AND (
          CAST(:require_prod AS boolean) = FALSE
          OR (c.prod_allowed = TRUE AND s.prod_allowed = TRUE)
      )
      AND c.search_tsv @@ kq.q
    ORDER BY ts_rank_cd(c.search_tsv, kq.q, 32) DESC, c.chunk_id ASC
    LIMIT :n_candidates
),
fused AS (
    SELECT
        COALESCE(v.chunk_id, kw.chunk_id) AS chunk_id,
        COALESCE(v.vector_score, 0.0)::double precision AS vector_score,
        COALESCE(kw.keyword_score, 0.0)::double precision AS keyword_score,
        (
            COALESCE(1.0 / (60.0 + v.vector_rank), 0.0)
            + COALESCE(1.0 / (60.0 + kw.keyword_rank), 0.0)
        )::double precision AS rrf_score
    FROM vec v
    FULL OUTER JOIN kw ON v.chunk_id = kw.chunk_id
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
    c.topic_key,
    c.direction,
    c.source_url,
    c.parent_section,
    c.needs_freshness_review,
    c.is_expired,
    c.index_version,
    c.text,
    c.prod_allowed,
    f.vector_score,
    f.keyword_score,
    f.rrf_score
FROM fused f
JOIN chunks c ON c.chunk_id = f.chunk_id
ORDER BY f.rrf_score DESC, c.chunk_id ASC
LIMIT :k;
""".strip()


def sql_for_psycopg(sql: str = HYBRID_SEARCH_SQL) -> str:
    """Convert RDS Data API `:name` binds into psycopg `%(name)s` without breaking `::casts`."""
    parts = sql.split("'")
    for idx in range(0, len(parts), 2):
        parts[idx] = _NAMED_PARAM_RE.sub(r"%(\1)s", parts[idx])
    return "'".join(parts)


def format_vector(values: Sequence[float]) -> str:
    """Format an embedding vector identically for pgvector text casting on local & Aurora."""
    return "[" + ",".join(repr(float(v)) for v in values) + "]"


def resolve_database_url(explicit: str | None = None) -> str:
    raw = (explicit or os.getenv("DATABASE_URL") or DEFAULT_LOCAL_DATABASE_URL).strip()
    if raw.startswith("postgresql+psycopg://"):
        return "postgresql://" + raw[len("postgresql+psycopg://") :]
    return raw


def resolve_require_prod(environment: str | None = None) -> tuple[bool, str]:
    """Fail-closed licence gate: allow non-prod rows ONLY for explicit dev/chat-dev/local."""
    raw_env = os.getenv("ENVIRONMENT") if environment is None else environment
    raw_str = "" if raw_env is None else str(raw_env)
    normalized = raw_str.strip().lower()
    require_prod = normalized not in NON_PROD_ENVIRONMENTS
    return require_prod, raw_str


@dataclass(frozen=True)
class RetrievalConfig:
    """Validated startup configuration for unified hybrid retrieval."""

    backend: Literal["local", "aurora"]
    require_prod: bool
    environment: str
    database_url: str = DEFAULT_LOCAL_DATABASE_URL
    db_cluster_arn: str = ""
    db_secret_arn: str = ""
    db_name: str = DEFAULT_DB_NAME
    aws_region: str = DEFAULT_AWS_REGION

    @classmethod
    def from_env(
        cls,
        *,
        backend: str | None = None,
        database_url: str | None = None,
        db_cluster_arn: str | None = None,
        db_secret_arn: str | None = None,
        db_name: str | None = None,
        aws_region: str | None = None,
        environment: str | None = None,
    ) -> RetrievalConfig:
        raw_backend = os.getenv("RETRIEVAL_BACKEND") if backend is None else backend
        normalized_backend = (raw_backend or "").strip().lower()
        if normalized_backend not in {"local", "aurora"}:
            raise RetrievalConfigError(
                "RETRIEVAL_BACKEND must be set to 'local' or 'aurora' "
                f"(got {raw_backend!r})"
            )

        require_prod, raw_env = resolve_require_prod(environment)
        resolved_region = (aws_region or os.getenv("AWS_REGION") or DEFAULT_AWS_REGION).strip()

        if normalized_backend == "local":
            resolved_db_url = resolve_database_url(database_url)
            return cls(
                backend="local",
                require_prod=require_prod,
                environment=raw_env,
                database_url=resolved_db_url,
                aws_region=resolved_region,
            )

        resolved_cluster = (
            db_cluster_arn if db_cluster_arn is not None else os.getenv("DB_CLUSTER_ARN", "")
        ).strip()
        resolved_secret = (
            db_secret_arn if db_secret_arn is not None else os.getenv("DB_SECRET_ARN", "")
        ).strip()
        resolved_db_name = (
            (db_name if db_name is not None else os.getenv("DB_NAME", DEFAULT_DB_NAME)).strip()
            or DEFAULT_DB_NAME
        )
        if not resolved_cluster or not resolved_secret:
            raise RetrievalConfigError(
                "RETRIEVAL_BACKEND='aurora' requires DB_CLUSTER_ARN and DB_SECRET_ARN"
            )
        return cls(
            backend="aurora",
            require_prod=require_prod,
            environment=raw_env,
            db_cluster_arn=resolved_cluster,
            db_secret_arn=resolved_secret,
            db_name=resolved_db_name,
            aws_region=resolved_region,
        )


def _row_to_candidate(row: Sequence[Any]) -> Candidate:
    (
        chunk_id,
        source_id,
        source_org,
        title,
        specialty,
        region,
        year,
        evidence_tier,
        topic_key,
        direction,
        source_url,
        parent_section,
        needs_freshness_review,
        is_expired,
        index_version,
        text,
        prod_allowed,
        vector_score,
        keyword_score,
        rrf_score,
    ) = row
    return Candidate(
        chunk_id=str(chunk_id),
        source_id=str(source_id or ""),
        source_org=str(source_org or ""),
        title=str(title or ""),
        specialty=str(specialty) if specialty else None,
        region=str(region) if region else None,
        year=int(year) if year is not None else None,
        evidence_tier=int(evidence_tier) if evidence_tier is not None else 6,
        topic_key=str(topic_key) if topic_key else None,
        direction=str(direction) if direction else None,
        source_url=str(source_url or ""),
        parent_section=str(parent_section or ""),
        needs_freshness_review=bool(needs_freshness_review),
        is_expired=bool(is_expired),
        index_version=str(index_version or "pgvector-v1"),
        text=str(text or ""),
        prod_allowed=bool(prod_allowed),
        vector_score=float(vector_score or 0.0),
        keyword_score=float(keyword_score or 0.0),
        rrf_score=float(rrf_score or 0.0),
    )


def _data_api_param(name: str, value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"name": name, "value": {"booleanValue": value}}
    if isinstance(value, int):
        return {"name": name, "value": {"longValue": value}}
    if isinstance(value, float):
        return {"name": name, "value": {"doubleValue": value}}
    return {"name": name, "value": {"stringValue": str(value)}}


def _decode_data_api_cell(cell: dict[str, Any]) -> Any:
    if cell.get("isNull"):
        return None
    if "stringValue" in cell:
        return cell["stringValue"]
    if "longValue" in cell:
        return int(cell["longValue"])
    if "doubleValue" in cell:
        return float(cell["doubleValue"])
    if "booleanValue" in cell:
        return bool(cell["booleanValue"])
    return None


def _is_database_resuming_error(exc: Exception) -> bool:
    parts = [type(exc).__name__, str(exc)]
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        err = response.get("Error", {})
        if isinstance(err, dict):
            parts.append(str(err.get("Code", "")))
            parts.append(str(err.get("Message", "")))
    text = " ".join(parts).lower()
    return (
        "databaseresumingexception" in text
        or "databaseresuming" in text
        or ("resuming" in text and "aurora" in text)
        or "database is resuming" in text
        or "cluster is resuming" in text
    )


def is_database_resuming_error(exc: Exception) -> bool:
    """Return True if an exception indicates Aurora is resuming from 0 ACU."""
    return _is_database_resuming_error(exc)


class RetrievalBackend(Protocol):
    """Protocol implemented by both LocalBackend and AuroraBackend."""

    config: RetrievalConfig

    def search(
        self,
        query_text: str,
        query_embedding: Sequence[float],
        k: int,
        *,
        n_candidates: int | None = None,
        retry_delays: Sequence[float] | None = None,
    ) -> list[Candidate]: ...


class LocalBackend:
    """PostgreSQL + pgvector backend executed via psycopg using the shared SQL query."""

    def __init__(self, config: RetrievalConfig) -> None:
        self.config = config
        self._sql = sql_for_psycopg(HYBRID_SEARCH_SQL)

    def search(
        self,
        query_text: str,
        query_embedding: Sequence[float],
        k: int,
        *,
        n_candidates: int | None = None,
        retry_delays: Sequence[float] | None = None,
    ) -> list[Candidate]:
        if k <= 0:
            return []
        import psycopg

        pool_size = max(
            int(k),
            n_candidates if n_candidates is not None else DEFAULT_CANDIDATE_POOL,
        )
        params = {
            "q_text": query_text,
            "q_emb": format_vector(query_embedding),
            "n_candidates": pool_size,
            "k": int(k),
            "require_prod": self.config.require_prod,
        }
        with psycopg.connect(self.config.database_url, connect_timeout=3) as conn:
            with conn.cursor() as cur:
                cur.execute(self._sql, params)
                rows = cur.fetchall()
        return [_row_to_candidate(row) for row in rows]


class AuroraBackend:
    """Aurora Serverless v2 backend executed via RDS Data API with bounded resume backoff."""

    def __init__(
        self,
        config: RetrievalConfig,
        *,
        rds_client: Any | None = None,
        retry_delays: Sequence[float] = DEFAULT_RESUME_DELAYS,
        max_resume_wait_s: float = DEFAULT_MAX_RESUME_WAIT_S,
        sleep_fn: Callable[[float], Any] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        if rds_client is None:
            import boto3  # type: ignore[import-not-found, import-untyped]

            rds_client = boto3.client("rds-data", region_name=config.aws_region)
        self._client = rds_client
        self._retry_delays = tuple(float(d) for d in retry_delays)
        self._max_resume_wait_s = float(max_resume_wait_s)
        self._sleep_fn = sleep_fn
        self._clock_fn = clock_fn

    def search(
        self,
        query_text: str,
        query_embedding: Sequence[float],
        k: int,
        *,
        n_candidates: int | None = None,
        retry_delays: Sequence[float] | None = None,
    ) -> list[Candidate]:
        if k <= 0:
            return []
        pool_size = max(
            int(k),
            n_candidates if n_candidates is not None else DEFAULT_CANDIDATE_POOL,
        )
        parameters = [
            _data_api_param("q_text", query_text),
            _data_api_param("q_emb", format_vector(query_embedding)),
            _data_api_param("n_candidates", pool_size),
            _data_api_param("k", int(k)),
            _data_api_param("require_prod", self.config.require_prod),
        ]

        delays = (
            self._retry_delays
            if retry_delays is None
            else tuple(float(d) for d in retry_delays)
        )
        started = self._clock_fn()
        attempt = 0
        while True:
            try:
                response = self._client.execute_statement(
                    resourceArn=self.config.db_cluster_arn,
                    secretArn=self.config.db_secret_arn,
                    database=self.config.db_name,
                    sql=HYBRID_SEARCH_SQL,
                    parameters=parameters,
                )
                break
            except Exception as exc:
                if not _is_database_resuming_error(exc):
                    raise
                if attempt >= len(delays):
                    raise KnowledgeBaseWaking() from exc
                elapsed = self._clock_fn() - started
                remaining = self._max_resume_wait_s - elapsed
                if remaining <= 0:
                    raise KnowledgeBaseWaking() from exc
                delay = min(delays[attempt], remaining)
                attempt += 1
                self._sleep_fn(delay)

        records = response.get("records", [])
        candidates: list[Candidate] = []
        for rec in records:
            row = [_decode_data_api_cell(cell) for cell in rec]
            candidates.append(_row_to_candidate(row))
        return candidates


_BACKEND_LOCK = threading.Lock()
_DEFAULT_BACKEND: RetrievalBackend | None = None


def build_backend(
    config: RetrievalConfig | None = None,
    *,
    rds_client: Any | None = None,
    log_warning: bool = True,
) -> RetrievalBackend:
    """Construct a LocalBackend or AuroraBackend from config (or env) and log licence gate."""
    resolved = config or RetrievalConfig.from_env()
    if log_warning and not resolved.require_prod:
        logger.warning(
            "Commercial licence gate disabled (ENVIRONMENT=%r); "
            "returning non-prod chunks where prod_allowed is FALSE.",
            resolved.environment,
        )
    if resolved.backend == "local":
        return LocalBackend(resolved)
    return AuroraBackend(resolved, rds_client=rds_client)


def get_backend() -> RetrievalBackend:
    """Return the process-cached retrieval backend, validating config on first access."""
    global _DEFAULT_BACKEND
    if _DEFAULT_BACKEND is None:
        with _BACKEND_LOCK:
            if _DEFAULT_BACKEND is None:
                _DEFAULT_BACKEND = build_backend()
    return _DEFAULT_BACKEND


def reset_backend_cache() -> None:
    """Clear the cached default retrieval backend (intended for tests)."""
    global _DEFAULT_BACKEND
    with _BACKEND_LOCK:
        _DEFAULT_BACKEND = None


def search(
    query_text: str,
    query_embedding: Sequence[float],
    k: int,
    *,
    backend: RetrievalBackend | None = None,
    n_candidates: int | None = None,
) -> list[Candidate]:
    """Run unified hybrid retrieval against the configured backend."""
    active_backend = backend if backend is not None else get_backend()
    return active_backend.search(
        query_text,
        query_embedding,
        k,
        n_candidates=n_candidates,
    )
