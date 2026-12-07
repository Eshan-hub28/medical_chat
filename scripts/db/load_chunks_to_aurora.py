"""Copy local Docker pgvector sources and chunks into Aurora via RDS Data API."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from common import (
    DEFAULT_DB_NAME,
    DEFAULT_PROFILE,
    DEFAULT_REGION,
    DEFAULT_STACK_NAME,
    call_with_resume_retry,
    format_vector,
    is_payload_size_error,
    make_boto3_session,
    parse_vector,
    resolve_aurora_targets,
    resolve_local_database_url,
    to_data_api_param,
)

UPSERT_SOURCE_SQL = """
INSERT INTO sources (
    source_id, source_org, title, specialty, region, year,
    evidence_grade, evidence_tier, license, commercial_use,
    license_status, refresh_schedule, owner, source_url,
    retrieved_date, review_by_date, sha256, index_version, updated_at,
    license_id, prod_allowed, permission_ref, attribution_text,
    ingestion_version, embedding_model
) VALUES (
    :source_id, :source_org, :title, :specialty, :region, :year,
    :evidence_grade, :evidence_tier, :license, :commercial_use,
    :license_status, :refresh_schedule, :owner, :source_url,
    :retrieved_date::date, :review_by_date::date, :sha256, :index_version, NOW(),
    :license_id, :prod_allowed, :permission_ref, :attribution_text,
    :ingestion_version, :embedding_model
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
    updated_at = NOW(),
    license_id = EXCLUDED.license_id,
    prod_allowed = FALSE,
    permission_ref = EXCLUDED.permission_ref,
    attribution_text = EXCLUDED.attribution_text,
    ingestion_version = EXCLUDED.ingestion_version,
    embedding_model = EXCLUDED.embedding_model
WHERE sources.sha256 IS DISTINCT FROM EXCLUDED.sha256
   OR sources.prod_allowed IS DISTINCT FROM FALSE;
""".strip()

UPSERT_CHUNK_SQL = """
INSERT INTO chunks (
    chunk_id, content_hash, source_id, source_org, title, specialty,
    region, year, evidence_tier, evidence_grade, topic_key, direction,
    license, commercial_use, source_url, parent_section, section_type,
    review_by_date, needs_freshness_review, is_expired, index_version,
    text, embedding,
    license_id, license_status, prod_allowed, permission_ref,
    attribution_text, ingestion_version, embedding_model
) VALUES (
    :chunk_id, :content_hash, :source_id, :source_org, :title, :specialty,
    :region, :year, :evidence_tier, :evidence_grade, :topic_key, :direction,
    :license, :commercial_use, :source_url, :parent_section, :section_type,
    :review_by_date::date, :needs_freshness_review, :is_expired, :index_version,
    :text, :embedding::vector,
    :license_id, :license_status, :prod_allowed, :permission_ref,
    :attribution_text, :ingestion_version, :embedding_model
)
ON CONFLICT (chunk_id) DO UPDATE SET
    content_hash = EXCLUDED.content_hash,
    source_id = EXCLUDED.source_id,
    source_org = EXCLUDED.source_org,
    title = EXCLUDED.title,
    specialty = EXCLUDED.specialty,
    region = EXCLUDED.region,
    year = EXCLUDED.year,
    evidence_tier = EXCLUDED.evidence_tier,
    evidence_grade = EXCLUDED.evidence_grade,
    topic_key = EXCLUDED.topic_key,
    direction = EXCLUDED.direction,
    license = EXCLUDED.license,
    commercial_use = EXCLUDED.commercial_use,
    source_url = EXCLUDED.source_url,
    parent_section = EXCLUDED.parent_section,
    section_type = EXCLUDED.section_type,
    review_by_date = EXCLUDED.review_by_date,
    needs_freshness_review = EXCLUDED.needs_freshness_review,
    is_expired = EXCLUDED.is_expired,
    index_version = EXCLUDED.index_version,
    text = EXCLUDED.text,
    embedding = EXCLUDED.embedding,
    license_id = EXCLUDED.license_id,
    license_status = EXCLUDED.license_status,
    prod_allowed = FALSE,
    permission_ref = EXCLUDED.permission_ref,
    attribution_text = EXCLUDED.attribution_text,
    ingestion_version = EXCLUDED.ingestion_version,
    embedding_model = EXCLUDED.embedding_model
WHERE chunks.content_hash IS DISTINCT FROM EXCLUDED.content_hash;
""".strip()

_OPTIONAL_LICENCE_COLS = (
    "license_id",
    "license_status",
    "permission_ref",
    "attribution_text",
    "ingestion_version",
    "embedding_model",
)


def _table_columns(conn: Any, table_name: str) -> set[str]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = %s;
            """,
            (table_name,),
        )
        return {str(r[0]) for r in cur.fetchall()}


def fetch_local_sources(conn: Any) -> list[dict[str, Any]]:
    cols_in_db = _table_columns(conn, "sources")
    base_cols = [
        "source_id",
        "source_org",
        "title",
        "specialty",
        "region",
        "year",
        "evidence_grade",
        "evidence_tier",
        "license",
        "commercial_use",
        "license_status",
        "refresh_schedule",
        "owner",
        "source_url",
        "retrieved_date::text",
        "review_by_date::text",
        "sha256",
        "index_version",
    ]
    extra_cols = [c for c in ("license_id", "permission_ref", "attribution_text", "ingestion_version", "embedding_model") if c in cols_in_db]
    select_cols = base_cols + extra_cols
    sql = f"SELECT {', '.join(select_cols)} FROM sources ORDER BY source_id ASC;"

    with conn.cursor() as cur:
        cur.execute(sql)
        rows = cur.fetchall()

    names = [c.split("::")[0] for c in select_cols]
    out: list[dict[str, Any]] = []
    for row in rows:
        item = dict(zip(names, row, strict=True))
        for opt in ("license_id", "permission_ref", "attribution_text", "ingestion_version", "embedding_model"):
            item.setdefault(opt, None)
        # Safety gate: never enable prod_allowed automatically during loader copy.
        item["prod_allowed"] = False
        out.append(item)
    return out


def fetch_local_chunks(conn: Any) -> list[dict[str, Any]]:
    cols_in_db = _table_columns(conn, "chunks")
    base_cols = [
        "chunk_id",
        "content_hash",
        "source_id",
        "source_org",
        "title",
        "specialty",
        "region",
        "year",
        "evidence_tier",
        "evidence_grade",
        "topic_key",
        "direction",
        "license",
        "commercial_use",
        "source_url",
        "parent_section",
        "section_type",
        "review_by_date::text",
        "needs_freshness_review",
        "is_expired",
        "index_version",
        "text",
        "embedding::text",
    ]
    extra_cols = [c for c in _OPTIONAL_LICENCE_COLS if c in cols_in_db]
    select_cols = base_cols + extra_cols
    sql = f"SELECT {', '.join(select_cols)} FROM chunks ORDER BY chunk_id ASC;"

    with conn.cursor() as cur:
        cur.execute(sql)
        rows = cur.fetchall()

    names = [c.split("::")[0] for c in select_cols]
    out: list[dict[str, Any]] = []
    for row in rows:
        item = dict(zip(names, row, strict=True))
        vec = parse_vector(item["embedding"])
        item["embedding"] = format_vector(vec)
        for opt in _OPTIONAL_LICENCE_COLS:
            item.setdefault(opt, None)
        item["prod_allowed"] = False
        out.append(item)
    return out


def build_source_param_set(src: dict[str, Any]) -> list[dict[str, Any]]:
    fields = (
        "source_id",
        "source_org",
        "title",
        "specialty",
        "region",
        "year",
        "evidence_grade",
        "evidence_tier",
        "license",
        "commercial_use",
        "license_status",
        "refresh_schedule",
        "owner",
        "source_url",
        "retrieved_date",
        "review_by_date",
        "sha256",
        "index_version",
        "license_id",
        "permission_ref",
        "attribution_text",
        "ingestion_version",
        "embedding_model",
    )
    params = [to_data_api_param(k, src.get(k)) for k in fields]
    params.append(to_data_api_param("prod_allowed", False))
    return params


def build_chunk_param_set(chunk: dict[str, Any]) -> list[dict[str, Any]]:
    fields = (
        "chunk_id",
        "content_hash",
        "source_id",
        "source_org",
        "title",
        "specialty",
        "region",
        "year",
        "evidence_tier",
        "evidence_grade",
        "topic_key",
        "direction",
        "license",
        "commercial_use",
        "source_url",
        "parent_section",
        "section_type",
        "review_by_date",
        "needs_freshness_review",
        "is_expired",
        "index_version",
        "text",
        "embedding",
        "license_id",
        "license_status",
        "permission_ref",
        "attribution_text",
        "ingestion_version",
        "embedding_model",
    )
    params = [to_data_api_param(k, chunk.get(k)) for k in fields]
    params.append(to_data_api_param("prod_allowed", False))
    return params


def batch_execute_adaptive(
    *,
    rds_client: Any,
    cluster_arn: str,
    secret_arn: str,
    database: str,
    sql: str,
    param_sets: list[list[dict[str, Any]]],
    batch_size: int = 5,
) -> int:
    """Execute batch_execute_statement, halving batch size if payload limits trigger."""
    if not param_sets:
        return 0
    batch_size = max(1, batch_size)
    total_written = 0

    def _send_slice(items: list[list[dict[str, Any]]]) -> None:
        nonlocal total_written
        try:
            call_with_resume_retry(
                lambda: rds_client.batch_execute_statement(
                    resourceArn=cluster_arn,
                    secretArn=secret_arn,
                    database=database,
                    sql=sql,
                    parameterSets=items,
                )
            )
            total_written += len(items)
        except Exception as exc:
            if len(items) > 1 and is_payload_size_error(exc):
                mid = len(items) // 2
                _send_slice(items[:mid])
                _send_slice(items[mid:])
            else:
                raise

    for idx in range(0, len(param_sets), batch_size):
        _send_slice(param_sets[idx : idx + batch_size])

    return total_written


def _scalar_value(field: dict[str, Any]) -> Any:
    if field.get("isNull"):
        return None
    if "stringValue" in field:
        return field["stringValue"]
    if "booleanValue" in field:
        return field["booleanValue"]
    if "longValue" in field:
        return field["longValue"]
    if "doubleValue" in field:
        return field["doubleValue"]
    return None


def query_aurora_summary(
    *,
    rds_client: Any,
    cluster_arn: str,
    secret_arn: str,
    database: str,
) -> tuple[int, int, list[dict[str, Any]]]:
    """Fetch Aurora counts and non-text source summary table (never selects vector)."""
    counts_resp = call_with_resume_retry(
        lambda: rds_client.execute_statement(
            resourceArn=cluster_arn,
            secretArn=secret_arn,
            database=database,
            sql="SELECT (SELECT COUNT(*) FROM sources), (SELECT COUNT(*) FROM chunks);",
        )
    )
    cnt_row = counts_resp["records"][0]
    cloud_sources = int(_scalar_value(cnt_row[0]) or 0)
    cloud_chunks = int(_scalar_value(cnt_row[1]) or 0)

    table_resp = call_with_resume_retry(
        lambda: rds_client.execute_statement(
            resourceArn=cluster_arn,
            secretArn=secret_arn,
            database=database,
            sql=(
                "SELECT s.source_org, LEFT(s.title, 60), COUNT(c.chunk_id), "
                "s.license_status, s.commercial_use, s.prod_allowed "
                "FROM sources s "
                "LEFT JOIN chunks c ON c.source_id = s.source_id "
                "GROUP BY s.source_id, s.source_org, s.title, s.license_status, "
                "s.commercial_use, s.prod_allowed "
                "ORDER BY s.source_org ASC, s.title ASC;"
            ),
        )
    )
    rows: list[dict[str, Any]] = []
    for rec in table_resp.get("records", []):
        rows.append(
            {
                "source_org": _scalar_value(rec[0]),
                "title": _scalar_value(rec[1]),
                "chunk_count": int(_scalar_value(rec[2]) or 0),
                "license_status": _scalar_value(rec[3]),
                "commercial_use": bool(_scalar_value(rec[4])),
                "prod_allowed": bool(_scalar_value(rec[5])),
            }
        )
    return cloud_sources, cloud_chunks, rows


def load_local_to_aurora(
    *,
    local_conn: Any,
    rds_client: Any,
    cluster_arn: str,
    secret_arn: str,
    database: str = DEFAULT_DB_NAME,
    batch_size: int = 5,
    dry_run: bool = False,
) -> tuple[int, int]:
    """Read local sources & chunks and load them into Aurora via RDS Data API."""
    sources = fetch_local_sources(local_conn)
    chunks = fetch_local_chunks(local_conn)

    if dry_run:
        print(
            f"[DRY-RUN] Local counts: {len(sources)} sources, {len(chunks)} chunks "
            "(all would be written with prod_allowed=false)."
        )
        return len(sources), len(chunks)

    src_params = [build_source_param_set(s) for s in sources]
    chk_params = [build_chunk_param_set(c) for c in chunks]

    batch_execute_adaptive(
        rds_client=rds_client,
        cluster_arn=cluster_arn,
        secret_arn=secret_arn,
        database=database,
        sql=UPSERT_SOURCE_SQL,
        param_sets=src_params,
        batch_size=batch_size,
    )
    batch_execute_adaptive(
        rds_client=rds_client,
        cluster_arn=cluster_arn,
        secret_arn=secret_arn,
        database=database,
        sql=UPSERT_CHUNK_SQL,
        param_sets=chk_params,
        batch_size=batch_size,
    )

    cloud_sources, cloud_chunks, summary_rows = query_aurora_summary(
        rds_client=rds_client,
        cluster_arn=cluster_arn,
        secret_arn=secret_arn,
        database=database,
    )
    print(f"Row counts — Local: {len(sources)} sources, {len(chunks)} chunks")
    print(f"Row counts — Aurora: {cloud_sources} sources, {cloud_chunks} chunks")
    print(
        "source_org | title (60) | chunk_count | license_status | commercial_use | prod_allowed"
    )
    for row in summary_rows:
        print(
            f"{row['source_org']} | {row['title']} | {row['chunk_count']} | "
            f"{row['license_status']} | {row['commercial_use']} | {row['prod_allowed']}"
        )
    return cloud_sources, cloud_chunks


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Load local pgvector sources & chunks into Aurora via RDS Data API"
    )
    parser.add_argument("--profile", default=DEFAULT_PROFILE, help="AWS profile (default chat-dev)")
    parser.add_argument("--region", default=DEFAULT_REGION, help="AWS region (default ap-south-1)")
    parser.add_argument("--stack-name", default=DEFAULT_STACK_NAME, help="CloudFormation stack")
    parser.add_argument("--database", default=DEFAULT_DB_NAME, help="Aurora database name")
    parser.add_argument("--batch-size", type=int, default=5, help="Initial batch size (default 5)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Read local counts only without writing to Aurora",
    )
    args = parser.parse_args(argv)

    import psycopg

    db_url = resolve_local_database_url()
    with psycopg.connect(db_url) as conn:
        if args.dry_run:
            load_local_to_aurora(
                local_conn=conn,
                rds_client=None,
                cluster_arn="",
                secret_arn="",
                database=args.database,
                batch_size=args.batch_size,
                dry_run=True,
            )
            return 0

        session = make_boto3_session(profile=args.profile, region=args.region)
        cfn_client = session.client("cloudformation")
        rds_client = session.client("rds-data")
        cluster_arn, secret_arn = resolve_aurora_targets(cfn_client, stack_name=args.stack_name)
        load_local_to_aurora(
            local_conn=conn,
            rds_client=rds_client,
            cluster_arn=cluster_arn,
            secret_arn=secret_arn,
            database=args.database,
            batch_size=args.batch_size,
            dry_run=False,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
