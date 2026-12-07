"""Apply SQL migrations in db/migrations/ to Aurora (RDS Data API) or local pgvector."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import re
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
    make_boto3_session,
    resolve_aurora_targets,
    resolve_local_database_url,
    to_data_api_param,
)

DEFAULT_MIGRATIONS_DIR = REPO_ROOT / "db" / "migrations"

_SCHEMA_MIGRATIONS_BOOTSTRAP_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    checksum TEXT NOT NULL
);
""".strip()

_DOLLAR_TAG_RE = re.compile(r"\$[A-Za-z_][A-Za-z0-9_]*\$|\$\$")


def compute_checksum(sql_text: str) -> str:
    """Compute SHA-256 hex digest with normalized LF newlines across OS platforms."""
    normalized = sql_text.replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _strip_leading_comments_and_space(stmt: str) -> str:
    """Verify whether a SQL fragment contains any non-comment SQL tokens."""
    i = 0
    n = len(stmt)
    while i < n:
        ch = stmt[i]
        if ch.isspace():
            i += 1
        elif ch == "-" and i + 1 < n and stmt[i + 1] == "-":
            newline = stmt.find("\n", i + 2)
            i = n if newline == -1 else newline + 1
        elif ch == "/" and i + 1 < n and stmt[i + 1] == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if stmt[i : i + 2] == "/*":
                    depth += 1
                    i += 2
                elif stmt[i : i + 2] == "*/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
        else:
            break
    return stmt[i:].strip()


def split_sql_statements(sql: str) -> list[str]:
    """Split PostgreSQL SQL text into top-level statements safely.

    Handles single-quoted strings (including '' and E'...' escapes), double-quoted
    identifiers, -- line comments, nested /* ... */ block comments, and $$ / $tag$
    dollar-quoted bodies without splitting on internal semicolons.
    """
    statements: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(sql)

    state = "normal"  # normal | single | single_escape | double | line_comment | block_comment | dollar
    dollar_tag = ""
    block_depth = 0

    while i < n:
        ch = sql[i]

        if state == "line_comment":
            buf.append(ch)
            if ch == "\n":
                state = "normal"
            i += 1
            continue

        if state == "block_comment":
            if sql[i : i + 2] == "/*":
                buf.append("/*")
                block_depth += 1
                i += 2
            elif sql[i : i + 2] == "*/":
                buf.append("*/")
                block_depth -= 1
                i += 2
                if block_depth == 0:
                    state = "normal"
            else:
                buf.append(ch)
                i += 1
            continue

        if state in {"single", "single_escape"}:
            if state == "single_escape" and ch == "\\":
                buf.append(sql[i : i + 2])
                i += 2
                continue
            if ch == "'":
                if i + 1 < n and sql[i + 1] == "'":
                    buf.append("''")
                    i += 2
                else:
                    buf.append("'")
                    state = "normal"
                    i += 1
                continue
            buf.append(ch)
            i += 1
            continue

        if state == "double":
            if ch == '"':
                if i + 1 < n and sql[i + 1] == '"':
                    buf.append('""')
                    i += 2
                else:
                    buf.append('"')
                    state = "normal"
                    i += 1
                continue
            buf.append(ch)
            i += 1
            continue

        if state == "dollar":
            if sql.startswith(dollar_tag, i):
                buf.append(dollar_tag)
                i += len(dollar_tag)
                dollar_tag = ""
                state = "normal"
            else:
                buf.append(ch)
                i += 1
            continue

        # Normal state
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            buf.append("--")
            state = "line_comment"
            i += 2
        elif ch == "/" and i + 1 < n and sql[i + 1] == "*":
            buf.append("/*")
            state = "block_comment"
            block_depth = 1
            i += 2
        elif ch in ("e", "E") and i + 1 < n and sql[i + 1] == "'":
            buf.append(sql[i : i + 2])
            state = "single_escape"
            i += 2
        elif ch == "'":
            buf.append("'")
            state = "single"
            i += 1
        elif ch == '"':
            buf.append('"')
            state = "double"
            i += 1
        elif ch == "$":
            m = _DOLLAR_TAG_RE.match(sql, i)
            if m:
                dollar_tag = m.group(0)
                buf.append(dollar_tag)
                state = "dollar"
                i += len(dollar_tag)
            else:
                buf.append(ch)
                i += 1
        elif ch == ";":
            cleaned = _strip_leading_comments_and_space("".join(buf))
            if cleaned:
                statements.append(cleaned)
            buf = []
            i += 1
        else:
            buf.append(ch)
            i += 1

    cleaned_trailing = _strip_leading_comments_and_space("".join(buf))
    if cleaned_trailing:
        statements.append(cleaned_trailing)

    return statements


def discover_migrations(migrations_dir: Path) -> list[tuple[str, Path, str, list[str]]]:
    """Load sorted *.sql files returning (version, path, sha256, statements)."""
    files = sorted(migrations_dir.glob("*.sql"))
    migrations: list[tuple[str, Path, str, list[str]]] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        checksum = compute_checksum(text)
        stmts = split_sql_statements(text)
        migrations.append((path.stem, path, checksum, stmts))
    return migrations


def apply_migrations_aurora(
    *,
    rds_client: Any,
    cluster_arn: str,
    secret_arn: str,
    database: str = DEFAULT_DB_NAME,
    migrations_dir: Path = DEFAULT_MIGRATIONS_DIR,
    dry_run: bool = False,
) -> list[str]:
    """Apply pending migrations to Aurora via RDS Data API inside per-file transactions."""
    migrations = discover_migrations(migrations_dir)

    if dry_run:
        for version, path, checksum, stmts in migrations:
            print(f"[DRY-RUN] {version} ({path.name}, sha256={checksum[:12]}...):")
            for idx, stmt in enumerate(stmts, start=1):
                print(f"  [{idx}] {stmt}")
        return []

    call_with_resume_retry(
        lambda: rds_client.execute_statement(
            resourceArn=cluster_arn,
            secretArn=secret_arn,
            database=database,
            sql=_SCHEMA_MIGRATIONS_BOOTSTRAP_SQL,
        )
    )

    existing_resp = call_with_resume_retry(
        lambda: rds_client.execute_statement(
            resourceArn=cluster_arn,
            secretArn=secret_arn,
            database=database,
            sql="SELECT version, checksum FROM schema_migrations ORDER BY version;",
        )
    )
    applied_map: dict[str, str] = {}
    for row in existing_resp.get("records", []):
        ver = row[0].get("stringValue")
        chk = row[1].get("stringValue")
        if ver is not None and chk is not None:
            applied_map[str(ver)] = str(chk)

    newly_applied: list[str] = []
    for version, _path, checksum, stmts in migrations:
        if version in applied_map:
            if applied_map[version] != checksum:
                raise RuntimeError(
                    f"Checksum mismatch for applied migration '{version}': "
                    f"db={applied_map[version]} file={checksum}"
                )
            print(f"Skipping already-applied migration: {version}")
            continue

        tx = call_with_resume_retry(
            lambda: rds_client.begin_transaction(
                resourceArn=cluster_arn,
                secretArn=secret_arn,
                database=database,
            )
        )
        tx_id = tx["transactionId"]
        try:
            for stmt in stmts:
                call_with_resume_retry(
                    lambda s=stmt, t=tx_id: rds_client.execute_statement(
                        resourceArn=cluster_arn,
                        secretArn=secret_arn,
                        database=database,
                        transactionId=t,
                        sql=s,
                    )
                )
            call_with_resume_retry(
                lambda v=version, c=checksum, t=tx_id: rds_client.execute_statement(
                    resourceArn=cluster_arn,
                    secretArn=secret_arn,
                    database=database,
                    transactionId=t,
                    sql=(
                        "INSERT INTO schema_migrations (version, checksum) "
                        "VALUES (:version, :checksum) "
                        "ON CONFLICT (version) DO NOTHING;"
                    ),
                    parameters=[
                        to_data_api_param("version", v),
                        to_data_api_param("checksum", c),
                    ],
                )
            )
            call_with_resume_retry(
                lambda t=tx_id: rds_client.commit_transaction(
                    resourceArn=cluster_arn,
                    secretArn=secret_arn,
                    transactionId=t,
                )
            )
        except Exception:
            with contextlib.suppress(Exception):
                rds_client.rollback_transaction(
                    resourceArn=cluster_arn,
                    secretArn=secret_arn,
                    transactionId=tx_id,
                )
            raise

        newly_applied.append(version)
        print(f"Applied migration: {version} ({len(stmts)} statement(s))")

    return newly_applied


def apply_migrations_local(
    *,
    conn: Any,
    migrations_dir: Path = DEFAULT_MIGRATIONS_DIR,
    dry_run: bool = False,
) -> list[str]:
    """Apply the same db/migrations/*.sql files to local Docker PostgreSQL via psycopg."""
    migrations = discover_migrations(migrations_dir)

    if dry_run:
        for version, path, checksum, stmts in migrations:
            print(f"[DRY-RUN local] {version} ({path.name}, sha256={checksum[:12]}...):")
            for idx, stmt in enumerate(stmts, start=1):
                print(f"  [{idx}] {stmt}")
        return []

    with conn.cursor() as cur:
        cur.execute(_SCHEMA_MIGRATIONS_BOOTSTRAP_SQL)
    conn.commit()

    with conn.cursor() as cur:
        cur.execute("SELECT version, checksum FROM schema_migrations ORDER BY version;")
        applied_map = {str(r[0]): str(r[1]) for r in cur.fetchall()}

    newly_applied: list[str] = []
    for version, _path, checksum, stmts in migrations:
        if version in applied_map:
            if applied_map[version] != checksum:
                raise RuntimeError(
                    f"Checksum mismatch for applied local migration '{version}': "
                    f"db={applied_map[version]} file={checksum}"
                )
            print(f"Skipping already-applied local migration: {version}")
            continue

        with conn.transaction(), conn.cursor() as cur:
            for stmt in stmts:
                cur.execute(stmt)
            cur.execute(
                "INSERT INTO schema_migrations (version, checksum) VALUES (%s, %s) "
                "ON CONFLICT (version) DO NOTHING;",
                (version, checksum),
            )
        newly_applied.append(version)
        print(f"Applied local migration: {version} ({len(stmts)} statement(s))")

    return newly_applied


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Apply db/migrations/*.sql to Aurora (RDS Data API) or local pgvector DB"
    )
    parser.add_argument(
        "--target",
        choices=["aurora", "local"],
        default="aurora",
        help="Target database (aurora via RDS Data API or local Docker PostgreSQL)",
    )
    parser.add_argument("--profile", default=DEFAULT_PROFILE, help="AWS profile (default chat-dev)")
    parser.add_argument("--region", default=DEFAULT_REGION, help="AWS region (default ap-south-1)")
    parser.add_argument("--stack-name", default=DEFAULT_STACK_NAME, help="CloudFormation stack")
    parser.add_argument("--database", default=DEFAULT_DB_NAME, help="Database name")
    parser.add_argument(
        "--migrations-dir",
        type=Path,
        default=DEFAULT_MIGRATIONS_DIR,
        help="Directory containing *.sql migration files",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print statements without executing")
    args = parser.parse_args(argv)

    if args.target == "local":
        if args.dry_run:
            apply_migrations_local(conn=None, migrations_dir=args.migrations_dir, dry_run=True)
            return 0
        import psycopg

        db_url = resolve_local_database_url()
        with psycopg.connect(db_url) as conn:
            apply_migrations_local(conn=conn, migrations_dir=args.migrations_dir, dry_run=False)
        return 0

    if args.dry_run:
        apply_migrations_aurora(
            rds_client=None,
            cluster_arn="",
            secret_arn="",
            database=args.database,
            migrations_dir=args.migrations_dir,
            dry_run=True,
        )
        return 0

    session = make_boto3_session(profile=args.profile, region=args.region)
    cfn_client = session.client("cloudformation")
    rds_client = session.client("rds-data")
    cluster_arn, secret_arn = resolve_aurora_targets(cfn_client, stack_name=args.stack_name)

    apply_migrations_aurora(
        rds_client=rds_client,
        cluster_arn=cluster_arn,
        secret_arn=secret_arn,
        database=args.database,
        migrations_dir=args.migrations_dir,
        dry_run=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
