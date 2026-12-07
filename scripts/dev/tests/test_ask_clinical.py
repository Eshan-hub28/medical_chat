"""Offline unit tests for scripts/dev/ask_clinical.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_SCRIPTS_DEV_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DEV_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DEV_DIR))

from ask_clinical import (
    ask_clinical,
    compute_totp,
    resolve_dev_stack_outputs,
    sign_in_cognito,
)


def test_compute_totp_rfc6238_vector() -> None:
    # RFC 6238 SHA-1 test seed "12345678901234567890" -> base32 GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ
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

    result = ask_clinical(
        api_url=api_url,
        id_token=token,
        question="First-line metformin dose",
        post_fn=_fake_post,
        sleep_fn=sleeps.append,
    )
    assert len(calls) == 2
    assert sleeps == [20]
    assert result["answer"] == "Give metformin 500 mg [c1]."

    out = capsys.readouterr().out
    assert "super-secret-password" not in out
    assert "id-token-never-log" not in out
    assert "287082" not in out
