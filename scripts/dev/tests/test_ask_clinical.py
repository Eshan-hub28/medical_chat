"""Offline unit tests for scripts/dev/cognito_login.py, ask_clinical.py, and admin_verify.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_SCRIPTS_DEV_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DEV_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DEV_DIR))

import ask_clinical as ask_mod
from admin_verify import run_admin_command
from cognito_login import (
    CognitoLoginError,
    compute_totp,
    resolve_dev_stack_outputs,
    sign_in_cognito,
)


def test_compute_totp_rfc6238_vector() -> None:
    secret = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ"
    assert compute_totp(secret, timestamp=59) == "287082"


def test_resolve_outputs_cognito_mfa_and_503_retry(capsys: Any) -> None:
    class _FakeCfn:
        def describe_stacks(self, StackName: str) -> dict[str, Any]:
            assert StackName == "DocPediaDevStack"
            return {
                "Stacks": [
                    {
                        "Outputs": [
                            {"OutputKey": "HttpApiUrl", "OutputValue": "https://api.example.com/"},
                            {"OutputKey": "CognitoClientId", "OutputValue": "client-123"},
                        ]
                    }
                ]
            }

    api_url, client_id = resolve_dev_stack_outputs(_FakeCfn())
    assert api_url == "https://api.example.com"
    assert client_id == "client-123"

    class _FakeCognito:
        def initiate_auth(self, **kwargs: Any) -> dict[str, Any]:
            assert kwargs["AuthFlow"] == "USER_PASSWORD_AUTH"
            return {"ChallengeName": "SOFTWARE_TOKEN_MFA", "Session": "sess-secret-1"}

        def respond_to_auth_challenge(self, **kwargs: Any) -> dict[str, Any]:
            assert kwargs["ChallengeName"] == "SOFTWARE_TOKEN_MFA"
            assert kwargs["ChallengeResponses"]["SOFTWARE_TOKEN_MFA_CODE"] == "287082"
            return {"AuthenticationResult": {"IdToken": "id-token-never-log"}}

    token = sign_in_cognito(
        _FakeCognito(),
        client_id="client-123",
        email="doc@hospital.in",
        password="super-secret-password",
        mfa_code_provider=lambda: "287082",
    )
    assert token == "id-token-never-log"

    calls: list[int] = []
    sleeps: list[float] = []

    def _fake_post(url: str, payload: dict[str, Any], bearer: str) -> tuple[int, dict[str, str], str]:
        assert url == "https://api.example.com/clinical/chat"
        assert bearer == "id-token-never-log"
        calls.append(1)
        if len(calls) == 1:
            return (
                503,
                {"retry-after": "20"},
                json.dumps({"error": "knowledge_base_waking", "retry_after_s": 20}),
            )
        return (
            200,
            {},
            json.dumps(
                {
                    "answer": "Give metformin 500 mg [c1].",
                    "citations": [{"chunk_id": "c1"}],
                    "honesty_flags": [],
                    "index_version": "pgvector-v1",
                    "latency_ms": 420,
                }
            ),
        )

    status_code, result, err_code = ask_mod.ask_clinical(
        api_url=api_url,
        id_token=token,
        question="First-line metformin dose",
        post_fn=_fake_post,
        sleep_fn=sleeps.append,
    )
    assert status_code == 200
    assert err_code == ""
    assert len(calls) == 2
    assert sleeps == [20]
    assert result is not None and result["answer"] == "Give metformin 500 mg [c1]."

    out = capsys.readouterr().out
    assert "super-secret-password" not in out
    assert "id-token-never-log" not in out
    assert "287082" not in out


def test_ask_clinical_exit_codes_and_expect_flag(monkeypatch: Any, capsys: Any) -> None:
    class _FakeSession:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def client(self, name: str) -> Any:
            if name == "cloudformation":
                return _Cfn()
            return _CognitoFail()

    class _Cfn:
        def describe_stacks(self, StackName: str) -> dict[str, Any]:
            return {
                "Stacks": [
                    {
                        "Outputs": [
                            {"OutputKey": "HttpApiUrl", "OutputValue": "https://api.example.com"},
                            {"OutputKey": "CognitoClientId", "OutputValue": "client-123"},
                        ]
                    }
                ]
            }

    class _CognitoFail:
        def initiate_auth(self, **_kwargs: Any) -> dict[str, Any]:
            err = RuntimeError("bad creds")
            err.response = {"Error": {"Code": "NotAuthorizedException"}}  # type: ignore[attr-defined]
            raise err

    monkeypatch.setattr(ask_mod.boto3, "Session", _FakeSession)
    monkeypatch.setattr(ask_mod.getpass, "getpass", lambda _prompt="": "wrong")
    monkeypatch.setattr(ask_mod, "prompt_mfa_code", lambda: "123456")

    # --password and --totp-secret flags must be rejected (removed in B6)
    for forbidden_flag in ("--password", "--totp-secret"):
        try:
            ask_mod.main(
                ["--question", "Metformin", "--email", "doc@hospital.in", forbidden_flag, "x"]
            )
            raise AssertionError(f"Expected SystemExit for {forbidden_flag}")
        except SystemExit as exc:
            assert exc.code == 2

    exit_login = ask_mod.main(
        [
            "--question",
            "Metformin dosing",
            "--email",
            "doc@hospital.in",
        ]
    )
    assert exit_login == 2
    assert capsys.readouterr().out.strip() == "LOGIN FAILED: NotAuthorizedException"

    # Now test HTTP 403 error formatting + --expect 403
    monkeypatch.setattr(ask_mod, "sign_in_cognito", lambda *a, **k: "id-tok-secret")
    monkeypatch.setattr(
        ask_mod,
        "ask_clinical",
        lambda **_k: (403, {"error": "group_missing"}, "group_missing"),
    )
    exit_unexpected = ask_mod.main(
        [
            "--question",
            "Metformin dosing",
            "--email",
            "doc@hospital.in",
        ]
    )
    assert exit_unexpected == 1
    assert capsys.readouterr().out.strip() == "HTTP 403: group_missing"

    exit_expected = ask_mod.main(
        [
            "--question",
            "Metformin dosing",
            "--email",
            "doc@hospital.in",
            "--expect",
            "403",
        ]
    )
    assert exit_expected == 0
    out = capsys.readouterr().out
    assert out.strip() == "HTTP 403: group_missing"
    assert "id-tok-secret" not in out


def test_admin_verify_and_ask_clinical_sso_expired_and_flags_removed(
    monkeypatch: Any, capsys: Any
) -> None:
    import admin_verify as admin_mod
    from botocore.exceptions import UnauthorizedSSOTokenError

    # Removed flags on admin_verify
    for forbidden_flag in ("--password", "--totp-secret"):
        try:
            admin_mod.main(["--email", "admin@h.in", forbidden_flag, "x", "list-pending"])
            raise AssertionError(f"Expected SystemExit for {forbidden_flag}")
        except SystemExit as exc:
            assert exc.code == 2

    class _SsoExpiredSession:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def client(self, _name: str) -> Any:
            raise UnauthorizedSSOTokenError()

    monkeypatch.setattr(admin_mod.boto3, "Session", _SsoExpiredSession)
    monkeypatch.setattr(admin_mod.getpass, "getpass", lambda _prompt="": "pw")
    rc_admin = admin_mod.main(["--email", "admin@h.in", "list-pending"])
    assert rc_admin == 2
    assert (
        capsys.readouterr().out.strip()
        == "AWS SSO session expired. Run: aws sso login --profile chat-dev"
    )

    monkeypatch.setattr(ask_mod.boto3, "Session", _SsoExpiredSession)
    monkeypatch.setattr(ask_mod.getpass, "getpass", lambda _prompt="": "pw")
    rc_ask = ask_mod.main(["--question", "Metformin?", "--email", "doc@h.in"])
    assert rc_ask == 2
    assert (
        capsys.readouterr().out.strip()
        == "AWS SSO session expired. Run: aws sso login --profile chat-dev"
    )


def test_cognito_login_error_on_challenge_failure() -> None:
    class _FakeCognito:
        def initiate_auth(self, **_k: Any) -> dict[str, Any]:
            return {"ChallengeName": "SOFTWARE_TOKEN_MFA", "Session": "s"}

        def respond_to_auth_challenge(self, **_k: Any) -> dict[str, Any]:
            err = RuntimeError("bad code")
            err.response = {"Error": {"Code": "CodeMismatchException"}}  # type: ignore[attr-defined]
            raise err

    try:
        sign_in_cognito(
            _FakeCognito(),
            client_id="c",
            email="e",
            password="p",
            mfa_code_provider=lambda: "000000",
        )
        raise AssertionError("Expected CognitoLoginError")
    except CognitoLoginError as exc:
        assert exc.code == "CodeMismatchException"


def test_admin_verify_subcommands_resolve_email_and_post_decision() -> None:
    seen_calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def _fake_request(
        *,
        method: str,
        url: str,
        token: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, str], str]:
        assert token == "admin-token-never-log"
        seen_calls.append((method, url, payload))
        if method == "GET" and "status=PENDING" in url:
            return (
                200,
                {},
                json.dumps(
                    [
                        {
                            "sub": "doc-sub-1",
                            "email": "dr.asha@hospital.in",
                            "verification_status": "PENDING",
                            "nmc_registration_no": "KMC-1001",
                            "specialty": "Cardiology",
                        }
                    ]
                ),
            )
        if method == "GET":
            return (
                200,
                {},
                json.dumps(
                    [
                        {
                            "sub": "doc-sub-1",
                            "email": "dr.asha@hospital.in",
                            "verification_status": "PENDING",
                        }
                    ]
                ),
            )
        assert payload is not None
        new_status = "VERIFIED" if payload["decision"] == "VERIFIED" else "REJECTED"
        return (
            200,
            {},
            json.dumps(
                {
                    "sub": "doc-sub-1",
                    "email": "dr.asha@hospital.in",
                    "verification_status": new_status,
                }
            ),
        )

    ec_list, lines_list = run_admin_command(
        command="list-pending",
        api_url="https://api.example.com",
        id_token="admin-token-never-log",
        request_fn=_fake_request,
    )
    assert ec_list == 0
    assert len(lines_list) == 1 and "dr.asha@hospital.in" in lines_list[0]

    for cmd, expected_decision, expected_status in (
        ("approve", "VERIFIED", "VERIFIED"),
        ("reject", "REJECTED", "REJECTED"),
        ("revoke", "REVOKE", "REJECTED"),
    ):
        ec, lines = run_admin_command(
            command=cmd,
            api_url="https://api.example.com",
            id_token="admin-token-never-log",
            target_email="dr.asha@hospital.in",
            reason="audit_check",
            request_fn=_fake_request,
        )
        assert ec == 0
        assert len(lines) == 1 and f"-> {expected_status}" in lines[0]
        assert seen_calls[-1][2] == {"decision": expected_decision, "reason": "audit_check"}
