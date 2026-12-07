"""Dev CLI to smoke-test deployed /clinical/chat using Cognito USER_PASSWORD_AUTH + TOTP MFA."""

from __future__ import annotations

import argparse
import base64
import getpass
import hashlib
import hmac
import json
import os
import struct
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any

import boto3

DEFAULT_PROFILE = "chat-dev"
DEFAULT_REGION = "ap-south-1"
DEFAULT_STACK_NAME = "DocPediaDevStack"
DEFAULT_RETRY_AFTER_S = 20


def compute_totp(secret_b32: str, *, timestamp: float | None = None, step_s: int = 30) -> str:
    """Compute a 6-digit RFC 6238 TOTP code from a Base32 shared secret."""
    cleaned = "".join(secret_b32.strip().upper().split())
    padding = "=" * ((8 - len(cleaned) % 8) % 8)
    key = base64.b32decode(cleaned + padding, casefold=True)
    counter = int((time.time() if timestamp is None else timestamp) // step_s)
    msg = struct.pack(">Q", counter)
    digest = hmac.new(key, msg, hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code_int = (struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF) % 1_000_000
    return f"{code_int:06d}"


def resolve_dev_stack_outputs(
    cfn_client: Any,
    *,
    stack_name: str = DEFAULT_STACK_NAME,
) -> tuple[str, str]:
    """Return (http_api_url, cognito_client_id) from DocPediaDevStack CloudFormation outputs."""
    resp = cfn_client.describe_stacks(StackName=stack_name)
    stacks = resp.get("Stacks") or []
    if not stacks:
        raise RuntimeError(f"CloudFormation stack '{stack_name}' not found")
    outputs = {
        o["OutputKey"]: o["OutputValue"]
        for o in stacks[0].get("Outputs", [])
        if "OutputKey" in o and "OutputValue" in o
    }
    api_url = outputs.get("HttpApiUrl")
    client_id = outputs.get("CognitoClientId")
    if not api_url or not client_id:
        raise RuntimeError(
            f"Stack '{stack_name}' missing HttpApiUrl or CognitoClientId outputs"
        )
    return str(api_url).rstrip("/"), str(client_id)


def sign_in_cognito(
    cognito_client: Any,
    *,
    client_id: str,
    email: str,
    password: str,
    mfa_code_provider: Callable[[], str],
) -> str:
    """Authenticate via USER_PASSWORD_AUTH + SOFTWARE_TOKEN_MFA and return IdToken."""
    auth_resp = cognito_client.initiate_auth(
        ClientId=client_id,
        AuthFlow="USER_PASSWORD_AUTH",
        AuthParameters={"USERNAME": email, "PASSWORD": password},
    )
    challenge = auth_resp.get("ChallengeName")
    if challenge == "SOFTWARE_TOKEN_MFA":
        code = mfa_code_provider().strip()
        if not code:
            raise RuntimeError("Empty SOFTWARE_TOKEN_MFA code")
        auth_resp = cognito_client.respond_to_auth_challenge(
            ClientId=client_id,
            ChallengeName="SOFTWARE_TOKEN_MFA",
            Session=auth_resp["Session"],
            ChallengeResponses={
                "USERNAME": email,
                "SOFTWARE_TOKEN_MFA_CODE": code,
            },
        )
    elif challenge:
        raise RuntimeError(f"Unsupported Cognito challenge: {challenge}")

    result = auth_resp.get("AuthenticationResult") or {}
    id_token = result.get("IdToken")
    if not id_token:
        raise RuntimeError("Cognito authentication succeeded without an IdToken")
    return str(id_token)


def _post_json(url: str, payload: dict[str, Any], token: str) -> tuple[int, dict[str, str], str]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {token}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), headers, resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        return int(exc.code), headers, err_body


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
    post_fn: Callable[[str, dict[str, Any], str], tuple[int, dict[str, str], str]] = _post_json,
    sleep_fn: Callable[[float], Any] = time.sleep,
) -> dict[str, Any]:
    """Call /clinical/chat with one automatic 503 retry after retry_after_s."""
    endpoint = f"{api_url.rstrip('/')}/clinical/chat"
    payload: dict[str, Any] = {"query": question, "stream": False}
    if specialty:
        payload["specialty"] = specialty

    status_code, headers, raw_body = post_fn(endpoint, payload, id_token)
    if status_code == 503:
        delay = _parse_retry_after(headers, raw_body)
        print(f"Knowledge base waking (503); retrying once in {delay}s...", flush=True)
        sleep_fn(delay)
        status_code, headers, raw_body = post_fn(endpoint, payload, id_token)

    if status_code != 200:
        raise RuntimeError(f"/clinical/chat returned HTTP {status_code}: {raw_body}")

    return dict(json.loads(raw_body))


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

    def _mfa_provider() -> str:
        if args.mfa_code:
            return str(args.mfa_code)
        if args.totp_secret:
            return compute_totp(str(args.totp_secret))
        return getpass.getpass("6-digit TOTP MFA code: ")

    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    cfn_client = session.client("cloudformation")
    cognito_client = session.client("cognito-idp")

    api_url, client_id = resolve_dev_stack_outputs(cfn_client, stack_name=args.stack_name)
    id_token = sign_in_cognito(
        cognito_client,
        client_id=client_id,
        email=email,
        password=password,
        mfa_code_provider=_mfa_provider,
    )
    response = ask_clinical(
        api_url=api_url,
        id_token=id_token,
        question=str(args.question),
        specialty=args.specialty,
    )
    print(_format_summary(response))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
