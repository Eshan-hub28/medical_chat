"""Shared Cognito USER_PASSWORD_AUTH + SOFTWARE_TOKEN_MFA login helper for dev CLIs."""

from __future__ import annotations

import base64
import getpass
import hashlib
import hmac
import struct
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

DEFAULT_PROFILE = "chat-dev"
DEFAULT_REGION = "ap-south-1"
DEFAULT_STACK_NAME = "DocPediaDevStack"


class CognitoLoginError(RuntimeError):
    """Raised when Cognito authentication fails cleanly with a machine error code."""

    def __init__(self, code: str, message: str = "") -> None:
        self.code = code
        super().__init__(message or code)


def extract_cognito_error_code(exc: Exception) -> str:
    """Extract AWS Cognito ClientError code without leaking tokens or credentials."""
    if isinstance(exc, CognitoLoginError):
        return exc.code
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        code = response.get("Error", {}).get("Code")
        if code:
            return str(code)
    return type(exc).__name__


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


def is_aws_auth_or_sso_error(exc: Exception) -> bool:
    """Return True if exception indicates expired AWS SSO session or missing credentials."""
    sso_names = {
        "UnauthorizedSSOTokenError",
        "TokenRetrievalError",
        "SSOTokenLoadError",
        "NoCredentialsError",
    }
    if type(exc).__name__ in sso_names:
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
    clean_profile = (profile or DEFAULT_PROFILE).strip() or DEFAULT_PROFILE
    return f"AWS SSO session expired. Run: aws sso login --profile {clean_profile}"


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


def prompt_mfa_code() -> str:
    return getpass.getpass("6-digit TOTP MFA code: ").strip()


@dataclass(frozen=True)
class CognitoSessionTokens:
    """Short-lived Cognito ID token + refresh token with monotonic expiry tracking."""

    id_token: str
    refresh_token: str
    expires_in_s: int
    expires_at_monotonic: float


def _authenticate_cognito_raw(
    cognito_client: Any,
    *,
    client_id: str,
    email: str,
    password: str,
    mfa_code_provider: Callable[[], str],
) -> dict[str, Any]:
    """Run USER_PASSWORD_AUTH + optional SOFTWARE_TOKEN_MFA and return AuthenticationResult."""
    try:
        auth_resp = cognito_client.initiate_auth(
            ClientId=client_id,
            AuthFlow="USER_PASSWORD_AUTH",
            AuthParameters={"USERNAME": email, "PASSWORD": password},
        )
    except Exception as exc:
        raise CognitoLoginError(extract_cognito_error_code(exc)) from exc

    challenge = auth_resp.get("ChallengeName")
    if challenge == "SOFTWARE_TOKEN_MFA":
        code = mfa_code_provider().strip()
        if not code:
            raise CognitoLoginError("EmptyMfaCode")
        try:
            auth_resp = cognito_client.respond_to_auth_challenge(
                ClientId=client_id,
                ChallengeName="SOFTWARE_TOKEN_MFA",
                Session=auth_resp["Session"],
                ChallengeResponses={
                    "USERNAME": email,
                    "SOFTWARE_TOKEN_MFA_CODE": code,
                },
            )
        except Exception as exc:
            raise CognitoLoginError(extract_cognito_error_code(exc)) from exc
    elif challenge:
        raise CognitoLoginError(f"UnsupportedChallenge_{challenge}")

    result = auth_resp.get("AuthenticationResult") or {}
    if not result.get("IdToken"):
        raise CognitoLoginError("MissingIdToken")
    return dict(result)


def sign_in_cognito(
    cognito_client: Any,
    *,
    client_id: str,
    email: str,
    password: str,
    mfa_code_provider: Callable[[], str],
) -> str:
    """Authenticate via USER_PASSWORD_AUTH + SOFTWARE_TOKEN_MFA and return IdToken."""
    result = _authenticate_cognito_raw(
        cognito_client,
        client_id=client_id,
        email=email,
        password=password,
        mfa_code_provider=mfa_code_provider,
    )
    return str(result["IdToken"])


def sign_in_cognito_session(
    cognito_client: Any,
    *,
    client_id: str,
    email: str,
    password: str,
    mfa_code_provider: Callable[[], str],
    clock_fn: Callable[[], float] = time.monotonic,
) -> CognitoSessionTokens:
    """Authenticate via Cognito and return IdToken, RefreshToken, and monotonic expiry."""
    result = _authenticate_cognito_raw(
        cognito_client,
        client_id=client_id,
        email=email,
        password=password,
        mfa_code_provider=mfa_code_provider,
    )
    id_token = str(result["IdToken"])
    refresh_token = str(result.get("RefreshToken") or "")
    if not refresh_token:
        raise CognitoLoginError("MissingRefreshToken")
    expires_in_s = int(result.get("ExpiresIn") or 900)
    return CognitoSessionTokens(
        id_token=id_token,
        refresh_token=refresh_token,
        expires_in_s=expires_in_s,
        expires_at_monotonic=clock_fn() + expires_in_s,
    )


def refresh_cognito_session(
    cognito_client: Any,
    *,
    client_id: str,
    refresh_token: str,
    clock_fn: Callable[[], float] = time.monotonic,
) -> CognitoSessionTokens:
    """Refresh Cognito tokens via REFRESH_TOKEN_AUTH without re-prompting credentials."""
    if not refresh_token:
        raise CognitoLoginError("MissingRefreshToken")
    try:
        auth_resp = cognito_client.initiate_auth(
            ClientId=client_id,
            AuthFlow="REFRESH_TOKEN_AUTH",
            AuthParameters={"REFRESH_TOKEN": refresh_token},
        )
    except Exception as exc:
        raise CognitoLoginError(extract_cognito_error_code(exc)) from exc

    result = auth_resp.get("AuthenticationResult") or {}
    id_token = result.get("IdToken")
    if not id_token:
        raise CognitoLoginError("MissingIdToken")
    expires_in_s = int(result.get("ExpiresIn") or 900)
    next_refresh = str(result.get("RefreshToken") or refresh_token)
    return CognitoSessionTokens(
        id_token=str(id_token),
        refresh_token=next_refresh,
        expires_in_s=expires_in_s,
        expires_at_monotonic=clock_fn() + expires_in_s,
    )


def should_refresh_session(
    tokens: CognitoSessionTokens,
    *,
    min_remaining_s: float = 120.0,
    clock_fn: Callable[[], float] = time.monotonic,
) -> bool:
    """Return True when the active IdToken expires within `min_remaining_s` seconds."""
    return (tokens.expires_at_monotonic - clock_fn()) <= min_remaining_s


def http_json_request(
    *,
    method: str,
    url: str,
    token: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], str]:
    """Perform an HTTP JSON request with Bearer IdToken returning `(status, headers, body)`."""
    import json

    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {token}",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, method=method.upper(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), resp_headers, resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        return int(exc.code), resp_headers, err_body


def extract_http_error_code(raw_body: str, fallback: str = "http_error") -> str:
    """Extract concise machine error code from API JSON error payload."""
    import json

    try:
        parsed = json.loads(raw_body)
        if isinstance(parsed, dict):
            if isinstance(parsed.get("error"), str) and parsed["error"]:
                return str(parsed["error"])
            detail = parsed.get("detail")
            if isinstance(detail, dict) and isinstance(detail.get("error"), str):
                return str(detail["error"])
            if isinstance(detail, str) and detail:
                return detail
    except ValueError:
        pass
    return fallback
