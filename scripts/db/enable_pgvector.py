"""Enable the pgvector extension in Aurora PostgreSQL over the RDS Data API."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from common import (
    DEFAULT_DB_NAME,
    DEFAULT_PROFILE,
    DEFAULT_REGION,
    DEFAULT_STACK_NAME,
    call_with_resume_retry,
    format_sso_expired_message,
    is_aws_auth_or_sso_error,
    make_boto3_session,
    resolve_aurora_targets,
)


def enable_pgvector(
    *,
    profile: str = DEFAULT_PROFILE,
    region: str = DEFAULT_REGION,
    stack_name: str = DEFAULT_STACK_NAME,
    database: str = DEFAULT_DB_NAME,
    session_factory=make_boto3_session,
) -> tuple[int, str]:
    """Enable pgvector on Aurora via RDS Data API and return `(exit_code, message)`."""
    try:
        session = session_factory(profile=profile, region=region)
        cfn_client = session.client("cloudformation")
        rds_client = session.client("rds-data")
        cluster_arn, secret_arn = resolve_aurora_targets(cfn_client, stack_name=stack_name)

        call_with_resume_retry(
            lambda: rds_client.execute_statement(
                resourceArn=cluster_arn,
                secretArn=secret_arn,
                database=database,
                sql="CREATE EXTENSION IF NOT EXISTS vector;",
            )
        )
        resp = call_with_resume_retry(
            lambda: rds_client.execute_statement(
                resourceArn=cluster_arn,
                secretArn=secret_arn,
                database=database,
                sql="SELECT extversion FROM pg_extension WHERE extname = 'vector';",
            )
        )
    except Exception as exc:  # noqa: BLE001
        if is_aws_auth_or_sso_error(exc):
            return 2, format_sso_expired_message(profile)
        return 1, f"RDS Data API execution failed ({type(exc).__name__})."

    records = resp.get("records") or []
    version = ""
    if records and records[0] and isinstance(records[0][0], dict):
        version = str(records[0][0].get("stringValue") or "").strip()

    if not version or version == "None":
        return 1, "pgvector extension version query returned empty result."

    return 0, f"pgvector version: {version}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Enable pgvector extension in DocPedia Aurora PostgreSQL via RDS Data API"
    )
    parser.add_argument("--profile", default=DEFAULT_PROFILE, help="AWS profile (default chat-dev)")
    parser.add_argument("--region", default=DEFAULT_REGION, help="AWS region (default ap-south-1)")
    parser.add_argument("--stack-name", default=DEFAULT_STACK_NAME, help="CloudFormation stack")
    parser.add_argument("--database", default=DEFAULT_DB_NAME, help="Aurora database name")
    args = parser.parse_args(argv)

    exit_code, message = enable_pgvector(
        profile=args.profile,
        region=args.region,
        stack_name=args.stack_name,
        database=args.database,
    )
    stream = sys.stdout if exit_code == 0 else sys.stderr
    print(message, file=stream)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
