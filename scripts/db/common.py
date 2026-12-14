"""Shared helpers for Aurora RDS Data API and local Docker pgvector DB scripts."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STACK_NAME = "DocPediaDataStack"
DEFAULT_DB_NAME = "docpedia"
DEFAULT_REGION = "ap-south-1"
DEFAULT_PROFILE = "chat-dev"


def load_local_env(repo_root: Path = REPO_ROOT) -> None:
    """Populate os.environ from local .env if present (without overriding existing env)."""
    env_file = repo_root / ".env"
    if not env_file.is_file():
        return
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


def resolve_local_database_url(repo_root: Path = REPO_ROOT) -> str:
    """Resolve local PostgreSQL URI using existing env vars without logging secrets."""
    load_local_env(repo_root)
    explicit = os.getenv("DATABASE_URL", "").strip()
    if explicit:
        if explicit.startswith("postgresql+psycopg://"):
            return "postgresql://" + explicit[len("postgresql+psycopg://") :]
        return explicit

    user = os.getenv("POSTGRES_USER", "docpedia").strip()
    password = os.getenv("POSTGRES_PASSWORD", "docpedia_local_dev").strip()
    host = os.getenv("POSTGRES_HOST", "localhost").strip()
    port = os.getenv("POSTGRES_PORT", "5433").strip()
    db = os.getenv("POSTGRES_DB", DEFAULT_DB_NAME).strip()
    return f"postgresql://{user}:{password}@{host}:{port}/{db}"


def make_boto3_session(
    *,
    profile: str = DEFAULT_PROFILE,
    region: str = DEFAULT_REGION,
) -> Any:
    import boto3

    return boto3.Session(profile_name=profile, region_name=region)


def resolve_aurora_targets(
    cfn_client: Any,
    *,
    stack_name: str = DEFAULT_STACK_NAME,
) -> tuple[str, str]:
    """Read cluster ARN and secret ARN from CloudFormation stack outputs."""
    resp = cfn_client.describe_stacks(StackName=stack_name)
    stacks = resp.get("Stacks") or []
    if not stacks:
        raise RuntimeError(f"CloudFormation stack '{stack_name}' not found")
    outputs = {
        o["OutputKey"]: o["OutputValue"]
        for o in stacks[0].get("Outputs", [])
        if "OutputKey" in o and "OutputValue" in o
    }
    cluster_arn = outputs.get("DocPediaDataClusterArn")
    secret_arn = outputs.get("DocPediaDataSecretArn")
    if not cluster_arn or not secret_arn:
        raise RuntimeError(
            f"Stack '{stack_name}' missing DocPediaDataClusterArn or DocPediaDataSecretArn outputs"
        )
    return str(cluster_arn), str(secret_arn)


def _error_text(exc: Exception) -> str:
    parts = [type(exc).__name__, str(exc)]
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        err = response.get("Error", {})
        if isinstance(err, dict):
            parts.append(str(err.get("Code", "")))
            parts.append(str(err.get("Message", "")))
    return " ".join(parts).lower()


def is_aws_auth_or_sso_error(exc: Exception) -> bool:
    """Return True if exception reflects expired AWS SSO session or missing credentials."""
    sso_error_names = {
        "UnauthorizedSSOTokenError",
        "TokenRetrievalError",
        "SSOTokenLoadError",
        "NoCredentialsError",
    }
    if type(exc).__name__ in sso_error_names:
        return True
    try:
        from botocore.exceptions import (
            NoCredentialsError,
            SSOTokenLoadError,
            TokenRetrievalError,
            UnauthorizedSSOTokenError,
        )

        if isinstance(
            exc,
            (
                UnauthorizedSSOTokenError,
                TokenRetrievalError,
                SSOTokenLoadError,
                NoCredentialsError,
            ),
        ):
            return True
    except ImportError:
        pass
    return False


def format_sso_expired_message(profile: str = DEFAULT_PROFILE) -> str:
    """Return actionable single-line SSO relogin hint."""
    clean_profile = (profile or DEFAULT_PROFILE).strip() or DEFAULT_PROFILE
    return f"AWS SSO session expired. Run: aws sso login --profile {clean_profile}"


def is_resuming_error(exc: Exception) -> bool:
    text = _error_text(exc)
    return "databaseresumingexception" in text or "resuming" in text


def is_payload_size_error(exc: Exception) -> bool:
    text = _error_text(exc)
    markers = (
        "size",
        "too large",
        "exceed",
        "413",
        "maximum",
        "length limit",
        "payload",
    )
    return any(m in text for m in markers)


def call_with_resume_retry(
    fn: Callable[[], T],
    *,
    max_tries: int = 6,
    sleep_seconds: float = 10.0,
    sleep_fn: Callable[[float], Any] = time.sleep,
) -> T:
    """Retry Aurora RDS Data API calls while a 0-ACU cluster is auto-resuming."""
    attempt = 1
    while True:
        try:
            return fn()
        except Exception as exc:
            if not is_resuming_error(exc) or attempt >= max_tries:
                raise
            print(f"Cluster resuming, retry {attempt}/{max_tries}", flush=True)
            attempt += 1
            sleep_fn(sleep_seconds)


def format_vector(values: Sequence[float]) -> str:
    """Format float vector with full Python repr precision for SQL :emb::vector casting."""
    return "[" + ",".join(repr(float(v)) for v in values) + "]"


def parse_vector(raw: str | Sequence[float]) -> list[float]:
    """Parse pgvector text '[a,b,c]' or sequence into list[float]."""
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            stripped = stripped[1:-1].strip()
        if not stripped:
            return []
        return [float(part.strip()) for part in stripped.split(",")]
    return [float(x) for x in raw]


def to_data_api_param(name: str, value: Any) -> dict[str, Any]:
    """Convert Python scalar into an RDS Data API SqlParameter dict."""
    if value is None:
        return {"name": name, "value": {"isNull": True}}
    # Check bool before int because bool is a subclass of int in Python.
    if isinstance(value, bool):
        return {"name": name, "value": {"booleanValue": value}}
    if isinstance(value, int):
        return {"name": name, "value": {"longValue": value}}
    if isinstance(value, float):
        return {"name": name, "value": {"doubleValue": value}}
    if isinstance(value, datetime | date):
        return {"name": name, "value": {"stringValue": value.isoformat()}}
    return {"name": name, "value": {"stringValue": str(value)}}
