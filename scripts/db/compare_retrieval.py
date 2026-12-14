"""Compare Top-5 vector & keyword retrieval parity between local Docker DB and Aurora."""

from __future__ import annotations

import argparse
import json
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
    REPO_ROOT,
    call_with_resume_retry,
    format_vector,
    make_boto3_session,
    parse_vector,
    resolve_aurora_targets,
    resolve_local_database_url,
    to_data_api_param,
)

_SERVICES_ROOT = REPO_ROOT / "services"
if str(_SERVICES_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVICES_ROOT))

from orchestrator.retrieval import (
    AuroraBackend,
    Candidate,
    RetrievalBackend,
    RetrievalConfig,
    build_backend,
)
from orchestrator.retrieval import (
    search as retrieval_search,
)

TITAN_MODEL_ID = "amazon.titan-embed-text-v2:0"
EMBEDDING_DIMENSIONS = 512
ROUNDTRIP_TOLERANCE = 1e-6

DEFAULT_GOLDEN_PATH = REPO_ROOT / "evals" / "golden_set.json"
DEFAULT_CACHE_PATH = REPO_ROOT / "evals" / "cache" / "compare_query_embeddings.json"

LOCAL_VECTOR_SQL = """
SELECT chunk_id
FROM chunks
ORDER BY embedding <=> %s::vector ASC, chunk_id ASC
LIMIT 5;
""".strip()

AURORA_VECTOR_SQL = """
SELECT chunk_id
FROM chunks
ORDER BY embedding <=> :q::vector ASC, chunk_id ASC
LIMIT 5;
""".strip()

LOCAL_KEYWORD_SQL = """
SELECT chunk_id
FROM chunks
WHERE search_tsv @@ websearch_to_tsquery('english', %s)
ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('english', %s)) DESC, chunk_id ASC
LIMIT 5;
""".strip()

AURORA_KEYWORD_SQL = """
SELECT chunk_id
FROM chunks
WHERE search_tsv @@ websearch_to_tsquery('english', :q)
ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('english', :q)) DESC, chunk_id ASC
LIMIT 5;
""".strip()


def load_first_10_questions(golden_path: Path = DEFAULT_GOLDEN_PATH) -> list[dict[str, str]]:
    """Deterministically load the first 10 questions from evals/golden_set.json."""
    payload = json.loads(golden_path.read_text(encoding="utf-8"))
    cases = payload.get("cases", [])[:10]
    if len(cases) < 10:
        raise ValueError(f"Expected at least 10 questions in {golden_path}, found {len(cases)}")
    return [{"id": str(c["id"]), "query": str(c["query"])} for c in cases]


def embed_with_titan(bedrock_client: Any, text: str) -> list[float]:
    """Invoke Bedrock Titan Text Embeddings v2 matching services/ingestion/embedder.py."""
    body = json.dumps(
        {
            "inputText": text[:8000],
            "dimensions": EMBEDDING_DIMENSIONS,
            "normalize": True,
        }
    )
    resp = bedrock_client.invoke_model(modelId=TITAN_MODEL_ID, body=body)
    vec = [float(x) for x in json.loads(resp["body"].read())["embedding"]]
    if len(vec) != EMBEDDING_DIMENSIONS:
        raise ValueError(f"Expected {EMBEDDING_DIMENSIONS}-dim vector, got {len(vec)}")
    return vec


def get_or_create_query_embeddings(
    *,
    questions: list[dict[str, str]],
    cache_path: Path = DEFAULT_CACHE_PATH,
    bedrock_client: Any | None = None,
) -> dict[str, list[float]]:
    """Load cached query embeddings if present & valid, else embed once via Bedrock Titan."""
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            cached.get("model_id") == TITAN_MODEL_ID
            and cached.get("dimensions") == EMBEDDING_DIMENSIONS
        ):
            by_query = {
                str(item["query"]): [float(x) for x in item["embedding"]]
                for item in cached.get("items", [])
                if "query" in item and "embedding" in item
            }
            if all(q["query"] in by_query for q in questions):
                return by_query

    if bedrock_client is None:
        raise RuntimeError("Bedrock client required when embedding cache is missing or incomplete")

    items: list[dict[str, Any]] = []
    by_query: dict[str, list[float]] = {}
    for q in questions:
        vec = embed_with_titan(bedrock_client, q["query"])
        by_query[q["query"]] = vec
        items.append({"id": q["id"], "query": q["query"], "embedding": vec})

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(
            {
                "model_id": TITAN_MODEL_ID,
                "dimensions": EMBEDDING_DIMENSIONS,
                "items": items,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return by_query


def _aurora_ids(
    rds_client: Any,
    cluster_arn: str,
    secret_arn: str,
    database: str,
    sql: str,
    q_value: str,
) -> list[str]:
    resp = call_with_resume_retry(
        lambda: rds_client.execute_statement(
            resourceArn=cluster_arn,
            secretArn=secret_arn,
            database=database,
            sql=sql,
            parameters=[to_data_api_param("q", q_value)],
        )
    )
    return [str(rec[0]["stringValue"]) for rec in resp.get("records", [])]


def compare_local_and_aurora(
    *,
    local_conn: Any,
    rds_client: Any,
    cluster_arn: str,
    secret_arn: str,
    database: str = DEFAULT_DB_NAME,
    questions: list[dict[str, str]],
    embeddings_by_query: dict[str, list[float]],
) -> tuple[int, int, bool]:
    """Compare Top-5 vector/keyword chunk_ids and verify 3 embedding round-trips."""
    vec_pass = 0
    kw_pass = 0

    for idx, item in enumerate(questions, start=1):
        qid = item["id"]
        query = item["query"]
        vec_str = format_vector(embeddings_by_query[query])

        with local_conn.cursor() as cur:
            cur.execute(LOCAL_VECTOR_SQL, (vec_str,))
            local_vec_ids = [str(r[0]) for r in cur.fetchall()]
            cur.execute(LOCAL_KEYWORD_SQL, (query, query))
            local_kw_ids = [str(r[0]) for r in cur.fetchall()]

        aurora_vec_ids = _aurora_ids(
            rds_client, cluster_arn, secret_arn, database, AURORA_VECTOR_SQL, vec_str
        )
        aurora_kw_ids = _aurora_ids(
            rds_client, cluster_arn, secret_arn, database, AURORA_KEYWORD_SQL, query
        )

        v_ok = local_vec_ids == aurora_vec_ids
        k_ok = local_kw_ids == aurora_kw_ids
        if v_ok:
            vec_pass += 1
        if k_ok:
            kw_pass += 1

        print(
            f"[{idx}/10 {qid}] vector={'PASS' if v_ok else 'FAIL'} "
            f"(local={local_vec_ids}, aurora={aurora_vec_ids}) | "
            f"keyword={'PASS' if k_ok else 'FAIL'} "
            f"(local={local_kw_ids}, aurora={aurora_kw_ids})"
        )

    # Embedding round-trip fidelity check for 3 chunks
    with local_conn.cursor() as cur:
        cur.execute("SELECT chunk_id, embedding::text FROM chunks ORDER BY chunk_id ASC LIMIT 3;")
        sample_rows = cur.fetchall()

    if len(sample_rows) == 0:
        print("Round-trip check FAIL: no local chunks found.")
        round_trip_ok = False
    else:
        round_trip_ok = True
        for chunk_id, raw_emb in sample_rows:
            vec = parse_vector(raw_emb)
            vec_str = format_vector(vec)
            resp = call_with_resume_retry(
                lambda cid=str(chunk_id), v=vec_str: rds_client.execute_statement(
                    resourceArn=cluster_arn,
                    secretArn=secret_arn,
                    database=database,
                    sql=(
                        "SELECT (embedding <=> :e::vector) AS dist "
                        "FROM chunks WHERE chunk_id = :cid;"
                    ),
                    parameters=[
                        to_data_api_param("e", v),
                        to_data_api_param("cid", cid),
                    ],
                )
            )
            records = resp.get("records", [])
            if not records:
                print(f"Round-trip {chunk_id}: MISSING in Aurora (FAIL)")
                round_trip_ok = False
                continue
            cell = records[0][0]
            dist = float(cell["doubleValue"] if "doubleValue" in cell else cell["stringValue"])
            ok = dist < ROUNDTRIP_TOLERANCE
            if not ok:
                round_trip_ok = False
            print(f"Round-trip {chunk_id}: distance={dist:.3e} ({'PASS' if ok else 'FAIL'})")

    status_str = "OK" if round_trip_ok else "FAIL"
    print(f"COMPARE: {vec_pass}/{len(questions)} vector, {kw_pass}/{len(questions)} keyword, round-trip {status_str}")
    return vec_pass, kw_pass, round_trip_ok


def compare_hybrid_local_and_aurora(
    *,
    questions: list[dict[str, str]],
    embeddings_by_query: dict[str, list[float]],
    local_backend: RetrievalBackend | None = None,
    aurora_backend: RetrievalBackend | None = None,
    local_db_url: str | None = None,
    rds_client: Any | None = None,
    cluster_arn: str = "",
    secret_arn: str = "",
    database: str = DEFAULT_DB_NAME,
    aws_region: str = DEFAULT_REGION,
) -> tuple[int, int, int]:
    """Compare unified retrieval module (`require_prod=False`) across local & Aurora."""
    if local_backend is None:
        local_cfg = RetrievalConfig.from_env(
            backend="local",
            database_url=local_db_url or resolve_local_database_url(),
            aws_region=aws_region,
            environment="local",
        )
        local_backend = build_backend(local_cfg, log_warning=False)

    if aurora_backend is None:
        aurora_cfg = RetrievalConfig.from_env(
            backend="aurora",
            db_cluster_arn=cluster_arn,
            db_secret_arn=secret_arn,
            db_name=database,
            aws_region=aws_region,
            environment="local",
        )
        aurora_backend = AuroraBackend(
            aurora_cfg,
            rds_client=rds_client,
            retry_delays=(10.0, 10.0, 10.0, 10.0, 10.0),
            max_resume_wait_s=60.0,
        )

    local_kw_nonempty = 0
    aurora_kw_nonempty = 0
    hybrid_identical = 0
    total = len(questions)

    for idx, item in enumerate(questions, start=1):
        qid = item["id"]
        query = item["query"]
        emb = embeddings_by_query[query]

        local_hits: list[Candidate] = retrieval_search(query, emb, 5, backend=local_backend)
        aurora_hits: list[Candidate] = retrieval_search(query, emb, 5, backend=aurora_backend)

        local_kw_hits = sum(1 for c in local_hits if c.keyword_score > 0.0)
        aurora_kw_hits = sum(1 for c in aurora_hits if c.keyword_score > 0.0)
        if local_kw_hits > 0:
            local_kw_nonempty += 1
        if aurora_kw_hits > 0:
            aurora_kw_nonempty += 1

        local_top5 = [c.chunk_id for c in local_hits]
        aurora_top5 = [c.chunk_id for c in aurora_hits]
        h_ok = local_top5 == aurora_top5
        if h_ok:
            hybrid_identical += 1

        print(
            f"[{idx}/{total} {qid}] kw_hits(local={local_kw_hits}, aurora={aurora_kw_hits}) | "
            f"hybrid_top5={'PASS' if h_ok else 'FAIL'} "
            f"(local={local_top5}, aurora={aurora_top5})"
        )

    print(
        f"COMPARE2: keyword non-empty {local_kw_nonempty}/{total} local, "
        f"{aurora_kw_nonempty}/{total} aurora; "
        f"hybrid top-5 identical {hybrid_identical}/{total}"
    )
    return local_kw_nonempty, aurora_kw_nonempty, hybrid_identical


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare local vs Aurora pgvector retrieval and round-trip distance"
    )
    parser.add_argument("--profile", default=DEFAULT_PROFILE, help="AWS profile (default chat-dev)")
    parser.add_argument("--region", default=DEFAULT_REGION, help="AWS region (default ap-south-1)")
    parser.add_argument("--stack-name", default=DEFAULT_STACK_NAME, help="CloudFormation stack")
    parser.add_argument("--database", default=DEFAULT_DB_NAME, help="Aurora database name")
    parser.add_argument("--golden-set", type=Path, default=DEFAULT_GOLDEN_PATH)
    parser.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Run legacy websearch_to_tsquery parity comparison instead of unified retrieval",
    )
    args = parser.parse_args(argv)

    questions = load_first_10_questions(args.golden_set)
    session = make_boto3_session(profile=args.profile, region=args.region)
    cfn_client = session.client("cloudformation")
    rds_client = session.client("rds-data")
    bedrock_client = session.client("bedrock-runtime")

    embeddings_by_query = get_or_create_query_embeddings(
        questions=questions,
        cache_path=args.cache_path,
        bedrock_client=bedrock_client,
    )
    cluster_arn, secret_arn = resolve_aurora_targets(cfn_client, stack_name=args.stack_name)

    if args.legacy:
        import psycopg

        db_url = resolve_local_database_url()
        with psycopg.connect(db_url) as conn:
            vec_pass, kw_pass, rt_ok = compare_local_and_aurora(
                local_conn=conn,
                rds_client=rds_client,
                cluster_arn=cluster_arn,
                secret_arn=secret_arn,
                database=args.database,
                questions=questions,
                embeddings_by_query=embeddings_by_query,
            )

        if vec_pass != len(questions) or kw_pass != len(questions) or not rt_ok:
            return 1
        return 0

    local_kw_ne, aurora_kw_ne, hybrid_id = compare_hybrid_local_and_aurora(
        questions=questions,
        embeddings_by_query=embeddings_by_query,
        local_db_url=resolve_local_database_url(),
        rds_client=rds_client,
        cluster_arn=cluster_arn,
        secret_arn=secret_arn,
        database=args.database,
        aws_region=args.region,
    )
    total = len(questions)
    if (total - local_kw_ne) > 2 or (total - aurora_kw_ne) > 2 or hybrid_id != total:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
