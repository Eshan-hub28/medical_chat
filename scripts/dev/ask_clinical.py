"""Dev CLI to smoke-test deployed /clinical/chat using Cognito USER_PASSWORD_AUTH + TOTP MFA."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import boto3

_SCRIPTS_DEV_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DEV_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DEV_DIR))

from cognito_login import (
    DEFAULT_PROFILE,
    DEFAULT_REGION,
    DEFAULT_STACK_NAME,
    CognitoLoginError,
    extract_http_error_code,
    http_json_request,
    prompt_mfa_code,
    resolve_dev_stack_outputs,
    sign_in_cognito,
)

DEFAULT_RETRY_AFTER_S = 20


class ClinicalHttpError(RuntimeError):
    """Raised when /clinical/chat returns an unexpected HTTP status."""

    def __init__(self, status_code: int, error_code: str) -> None:
        self.status_code = status_code
        self.error_code = error_code
        super().__init__(f"HTTP {status_code}: {error_code}")


def _default_post_json(url: str, payload: dict[str, Any], token: str) -> tuple[int, dict[str, str], str]:
    return http_json_request(method="POST", url=url, token=token, payload=payload)


def _parse_retry_after(headers: dict[str, str], raw_body: str) -> int:
    try:
        parsed = json.loads(raw_body)
        if isinstance(parsed, dict) and parsed.get("retry_after_s") is not None:
            return max(1, int(parsed["retry_after_s"]))
    except (ValueError, TypeError):
        pass
    header_val = headers.get("retry-after")
    if header_val and header_val.isdigit():
        return max(1, int(header_val))
    return DEFAULT_RETRY_AFTER_S


def ask_clinical(
    *,
    api_url: str,
    id_token: str,
    question: str,
    specialty: str | None = None,
    expect_status: int | None = None,
    post_fn: Callable[[str, dict[str, Any], str], tuple[int, dict[str, str], str]] = (
        _default_post_json
    ),
    sleep_fn: Callable[[float], Any] = time.sleep,
) -> tuple[int, dict[str, Any] | None, str]:
    """Call /clinical/chat with optional 503 retry, returning `(status, body_dict, error_code)`."""
    endpoint = f"{api_url.rstrip('/')}/clinical/chat"
    payload: dict[str, Any] = {"query": question, "stream": False}
    if specialty:
        payload["specialty"] = specialty

    status_code, headers, raw_body = post_fn(endpoint, payload, id_token)
    if status_code == 503 and expect_status != 503:
        delay = _parse_retry_after(headers, raw_body)
        sleep_fn(delay)
        status_code, headers, raw_body = post_fn(endpoint, payload, id_token)

    parsed: dict[str, Any] | None = None
    try:
        obj = json.loads(raw_body)
        if isinstance(obj, dict):
            parsed = obj
    except ValueError:
        parsed = None

    err_code = "" if status_code == 200 else extract_http_error_code(raw_body)
    return status_code, parsed, err_code


def _format_summary(response: dict[str, Any]) -> str:
    lines: list[str] = []
    answer = str(response.get("answer", "")).strip()
    citations = response.get("citations") or []
    cited_ids = [str(c.get("chunk_id", "")) for c in citations if isinstance(c, dict)]
    flags = response.get("honesty_flags") or []
    index_version = str(response.get("index_version", "unknown"))
    latency_ms = response.get("latency_ms", "?")

    lines.append(f"Answer ({index_version}, {latency_ms} ms):")
    lines.append(answer)
    lines.append("")
    lines.append(f"Cited chunk IDs ({len(cited_ids)}): {', '.join(cited_ids) or 'none'}")
    if flags:
        flag_desc = [
            f"{f.get('flag_type')}: {f.get('explanation', '')}"
            for f in flags
            if isinstance(f, dict)
        ]
        lines.append(f"Honesty flags ({len(flag_desc)}): " + " | ".join(flag_desc))
    else:
        lines.append("Honesty flags: none")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ask one clinical question against the deployed DocPedia /clinical/chat API"
    )
    parser.add_argument("--question", "-q", default=os.getenv("DOCPEDIA_QUESTION"))
    parser.add_argument("--specialty", default=os.getenv("DOCPEDIA_SPECIALTY"))
    parser.add_argument("--email", default=os.getenv("DOCPEDIA_EMAIL"))
    parser.add_argument("--password", default=os.getenv("DOCPEDIA_PASSWORD"))
    parser.add_argument("--totp-secret", default=os.getenv("DOCPEDIA_TOTP_SECRET"))
    parser.add_argument("--mfa-code", default=os.getenv("DOCPEDIA_MFA_CODE"))
    parser.add_argument("--expect", type=int, default=None, help="Expected HTTP status code")
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--stack-name", default=DEFAULT_STACK_NAME)
    args = parser.parse_args(argv)

    if not args.question:
        parser.error("--question (or DOCPEDIA_QUESTION) is required")
    email = (args.email or "").strip()
    if not email:
        parser.error("--email (or DOCPEDIA_EMAIL) is required")
    password = args.password or getpass.getpass("Cognito password: ")
    if not password:
        parser.error("--password (or DOCPEDIA_PASSWORD) is required")

    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    cfn_client = session.client("cloudformation")
    cognito_client = session.client("cognito-idp")

    api_url, client_id = resolve_dev_stack_outputs(cfn_client, stack_name=args.stack_name)

    try:
        id_token = sign_in_cognito(
            cognito_client,
            client_id=client_id,
            email=email,
            password=password,
            mfa_code_provider=lambda: prompt_mfa_code(
                totp_secret=args.totp_secret,
                mfa_code=args.mfa_code,
            ),
        )
    except CognitoLoginError as exc:
        print(f"LOGIN FAILED: {exc.code}")
        return 2

    status_code, body_dict, err_code = ask_clinical(
        api_url=api_url,
        id_token=id_token,
        question=str(args.question),
        specialty=args.specialty,
        expect_status=args.expect,
    )

    if args.expect is not None:
        if status_code == args.expect:
            if status_code == 200 and body_dict is not None:
                print(_format_summary(body_dict))
            else:
                print(f"HTTP {status_code}: {err_code or 'ok'}")
            return 0
        print(f"HTTP {status_code}: {err_code or 'unexpected_status'}")
        return 1

    if status_code != 200 or body_dict is None:
        print(f"HTTP {status_code}: {err_code or 'http_error'}")
        return 1

    print(_format_summary(body_dict))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
