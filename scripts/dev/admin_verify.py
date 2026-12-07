"""Dev CLI for PlatformAdmin verification queue operations against deployed /admin/doctors."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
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


def _find_sub_by_email(
    *,
    api_url: str,
    id_token: str,
    target_email: str,
    request_fn: Callable[..., tuple[int, dict[str, str], str]] = http_json_request,
) -> tuple[str | None, int, str]:
    status_code, _headers, raw_body = request_fn(
        method="GET",
        url=f"{api_url.rstrip('/')}/admin/doctors",
        token=id_token,
    )
    if status_code != 200:
        return None, status_code, extract_http_error_code(raw_body)
    profiles = json.loads(raw_body)
    needle = target_email.strip().lower()
    for profile in profiles:
        if isinstance(profile, dict) and str(profile.get("email", "")).strip().lower() == needle:
            return str(profile["sub"]), 200, ""
    return None, 404, "doctor_email_not_found"


def run_admin_command(
    *,
    command: str,
    api_url: str,
    id_token: str,
    target_email: str | None = None,
    reason: str | None = None,
    request_fn: Callable[..., tuple[int, dict[str, str], str]] = http_json_request,
) -> tuple[int, list[str]]:
    """Execute one admin verification subcommand and return `(exit_code, output_lines)`."""
    base = api_url.rstrip("/")
    if command == "list-pending":
        status_code, _headers, raw_body = request_fn(
            method="GET",
            url=f"{base}/admin/doctors?status=PENDING",
            token=id_token,
        )
        if status_code != 200:
            return 1, [f"HTTP {status_code}: {extract_http_error_code(raw_body)}"]
        items = json.loads(raw_body)
        if not items:
            return 0, ["PENDING: 0 doctors"]
        lines = [
            f"{p.get('sub')} | {p.get('email')} | {p.get('verification_status')} | "
            f"{p.get('nmc_registration_no') or '-'} | {p.get('specialty') or '-'}"
            for p in items
            if isinstance(p, dict)
        ]
        return 0, lines

    if not target_email:
        return 1, ["HTTP 400: missing_target_email"]

    target_sub, lookup_status, lookup_err = _find_sub_by_email(
        api_url=base,
        id_token=id_token,
        target_email=target_email,
        request_fn=request_fn,
    )
    if target_sub is None:
        return 1, [f"HTTP {lookup_status}: {lookup_err}"]

    decision_map = {
        "approve": "VERIFIED",
        "reject": "REJECTED",
        "revoke": "REVOKE",
    }
    decision = decision_map[command]
    payload: dict[str, Any] = {"decision": decision}
    if reason and reason.strip():
        payload["reason"] = reason.strip()

    status_code, _headers, raw_body = request_fn(
        method="POST",
        url=f"{base}/admin/doctors/{target_sub}/decision",
        token=id_token,
        payload=payload,
    )
    if status_code != 200:
        return 1, [f"HTTP {status_code}: {extract_http_error_code(raw_body)}"]

    updated = json.loads(raw_body)
    return 0, [
        (
            f"{decision}: {updated.get('email')} ({updated.get('sub')}) -> "
            f"{updated.get('verification_status')}"
        )
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="PlatformAdmin verification CLI for /admin/doctors"
    )
    parser.add_argument("--email", default=os.getenv("DOCPEDIA_ADMIN_EMAIL"))
    parser.add_argument("--password", default=os.getenv("DOCPEDIA_ADMIN_PASSWORD"))
    parser.add_argument("--totp-secret", default=os.getenv("DOCPEDIA_ADMIN_TOTP_SECRET"))
    parser.add_argument("--mfa-code", default=os.getenv("DOCPEDIA_ADMIN_MFA_CODE"))
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--stack-name", default=DEFAULT_STACK_NAME)

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list-pending", help="List PENDING doctor verification profiles")

    p_approve = subparsers.add_parser("approve", help="Approve a PENDING doctor profile")
    p_approve.add_argument("--email", dest="target_email", required=True)
    p_approve.add_argument("--reason", default="Verified against NMC/SMC register")

    p_reject = subparsers.add_parser("reject", help="Reject a PENDING doctor profile")
    p_reject.add_argument("--email", dest="target_email", required=True)
    p_reject.add_argument("--reason", required=True)

    p_revoke = subparsers.add_parser("revoke", help="Revoke a VERIFIED doctor profile")
    p_revoke.add_argument("--email", dest="target_email", required=True)
    p_revoke.add_argument("--reason", required=True)

    args = parser.parse_args(argv)
    admin_email = (args.email or input("Admin email: ")).strip()
    admin_password = args.password or getpass.getpass("Admin Cognito password: ")
    if not admin_email or not admin_password:
        print("LOGIN FAILED: MissingCredentials")
        return 2

    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    cfn_client = session.client("cloudformation")
    cognito_client = session.client("cognito-idp")

    api_url, client_id = resolve_dev_stack_outputs(cfn_client, stack_name=args.stack_name)

    try:
        id_token = sign_in_cognito(
            cognito_client,
            client_id=client_id,
            email=admin_email,
            password=admin_password,
            mfa_code_provider=lambda: prompt_mfa_code(
                totp_secret=args.totp_secret,
                mfa_code=args.mfa_code,
            ),
        )
    except CognitoLoginError as exc:
        print(f"LOGIN FAILED: {exc.code}")
        return 2

    exit_code, lines = run_admin_command(
        command=str(args.command),
        api_url=api_url,
        id_token=id_token,
        target_email=getattr(args, "target_email", None),
        reason=getattr(args, "reason", None),
    )
    for line in lines:
        print(line)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
