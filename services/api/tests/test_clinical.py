"""Integration tests for SR-11 clinical endpoints, 14 calculators, SSE chat, and audit."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any

import anyio
import pytest
from fastapi.testclient import TestClient

from app.auth import get_current_doctor
from app.config import Settings
from app.main import create_app
from app.models import DoctorIdentity
from app.repository import SqliteDoctorAuthRepository

_SERVICES_ROOT = Path(__file__).resolve().parents[2]
if str(_SERVICES_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVICES_ROOT))

from orchestrator.honesty_flags import REMOVED_UNCITED_DOSE_TEXT  # noqa: E402
from orchestrator.models import (  # noqa: E402
    MODEL_UNAVAILABLE_TEXT,
    RETRIEVAL_UNAVAILABLE_TEXT,
    CitationMetadata,
)
from orchestrator.pipeline import ClinicalOrchestrator  # noqa: E402
from orchestrator.retriever import HybridRetriever  # noqa: E402


class _MockBedrock:
    def __init__(self, answer_text: str) -> None:
        self.answer_text = answer_text

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        if "system" not in kwargs:
            return {
                "output": {
                    "message": {
                        "content": [
                            {
                                "text": (
                                    '{"intent": "clinical_qa", "specialty": "cardiology", '
                                    '"entities": ["aspirin"]}'
                                )
                            }
                        ]
                    }
                }
            }
        return {"output": {"message": {"content": [{"text": self.answer_text}]}}}

    def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
        mid = len(self.answer_text) // 2
        return {
            "stream": [
                {"contentBlockDelta": {"delta": {"text": self.answer_text[:mid]}}},
                {"contentBlockDelta": {"delta": {"text": self.answer_text[mid:]}}},
            ]
        }


def _seed_verified_doctor(
    tmp_path: Path,
    *,
    verified: bool = True,
    answer_text: str = "Bottom line: Aspirin 325 mg loading is indicated [c_icmr_1].",
    chunks: list[CitationMetadata] | None = None,
) -> tuple[TestClient, SqliteDoctorAuthRepository, str]:
    repo = SqliteDoctorAuthRepository(str(tmp_path / "clinical_test.db"))
    sub = "doc-verified-1" if verified else "doc-unverified-1"
    identity = DoctorIdentity(
        sub=sub,
        email=f"{sub}@hospital.in",
        full_name="Dr. Priya Nair",
        groups=["VerifiedDoctor"] if verified else [],
    )
    if verified:
        repo.submit_verification(
            sub=sub,
            email=identity.email,
            full_name="Dr. Priya Nair",
            nmc_registration_no="KMC-99881",
            state_medical_council="Karnataka Medical Council",
            specialty="Internal Medicine",
        )
        repo.apply_decision(
            target_sub=sub,
            reviewer_sub="reviewer-1",
            decision="VERIFIED",
            reason="Verified against NMC register",
        )

    default_chunks = chunks or [
        CitationMetadata(
            chunk_id="c_icmr_1",
            source_id="src_icmr_acs",
            source_org="ICMR",
            title="ICMR Acute Coronary Syndrome Guidelines",
            year=2024,
            evidence_tier=1,
            source_url="https://icmr.gov.in/acs",
            parent_section="Emergency Management",
            needs_freshness_review=False,
            is_expired=False,
            text="Give chewable aspirin 300-325 mg immediately in suspected ACS.",
            region="India",
            score=0.045,
        )
    ]
    orch = ClinicalOrchestrator(
        retriever=HybridRetriever(
            candidate_fetcher=lambda _q, _limit: (default_chunks, "idx-2026-12-06")
        ),
        bedrock_client=_MockBedrock(answer_text),
        enable_diagnosis_cds=False,
    )
    app = create_app(Settings(), repository=repo, orchestrator=orch)
    app.dependency_overrides[get_current_doctor] = lambda: identity
    return TestClient(app), repo, sub


def test_unverified_doctor_gets_403_on_all_clinical_routes(tmp_path: Path) -> None:
    client, _, _ = _seed_verified_doctor(tmp_path, verified=False)

    assert client.get("/clinical/calculators").status_code == 403
    assert (
        client.post(
            "/clinical/calculators/bmi", json={"weight_kg": 70, "height_cm": 175}
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/clinical/chat", json={"query": "Metformin dosing", "stream": False}
        ).status_code
        == 403
    )


def test_verified_doctor_can_list_and_run_all_14_calculators(tmp_path: Path) -> None:
    client, repo, sub = _seed_verified_doctor(tmp_path, verified=True)

    list_resp = client.get("/clinical/calculators")
    assert list_resp.status_code == 200
    calculators = list_resp.json()
    assert len(calculators) == 14

    sample_inputs: dict[str, dict[str, Any]] = {
        "bmi": {"weight_kg": 70, "height_cm": 175},
        "bsa": {"weight_kg": 70, "height_cm": 170},
        "egfr": {"serum_creatinine_mg_dl": 0.9, "age_years": 55, "sex": "female"},
        "crcl": {"age_years": 65, "weight_kg": 60, "serum_creatinine_mg_dl": 1.2, "sex": "female"},
        "map": {"systolic_bp_mmhg": 120, "diastolic_bp_mmhg": 80},
        "anion_gap": {"sodium_meq_l": 140, "chloride_meq_l": 102, "bicarbonate_meq_l": 24},
        "corrected_calcium": {"measured_calcium_mg_dl": 7.6, "serum_albumin_g_dl": 2.5},
        "gcs": {"eye_response": 4, "verbal_response": 5, "motor_response": 6},
        "apgar": {"appearance": 2, "pulse": 2, "grimace": 2, "activity": 2, "respiration": 2},
        "glasgow_blatchford": {
            "urea_mmol_l": 5.0,
            "hemoglobin_g_dl": 14.0,
            "systolic_bp_mmhg": 120,
            "heart_rate_bpm": 76,
            "sex": "male",
        },
        "cha2ds2_vasc": {"age_years": 70, "sex": "female", "hypertension": True},
        "has_bled": {"age_over_65": True, "antiplatelet_or_nsaid": True},
        "child_pugh": {
            "total_bilirubin_mg_dl": 1.5,
            "serum_albumin_g_dl": 3.8,
            "inr": 1.2,
            "ascites": "none",
            "encephalopathy": "none",
        },
        "meld": {"total_bilirubin_mg_dl": 2.0, "inr": 1.3, "serum_creatinine_mg_dl": 1.4},
    }
    assert set(sample_inputs.keys()) == {c["calculator_id"] for c in calculators}

    for calc_id, body in sample_inputs.items():
        resp = client.post(f"/clinical/calculators/{calc_id}", json=body)
        assert resp.status_code == 200, f"{calc_id} failed: {resp.text}"
        data = resp.json()
        assert data["calculator_id"] == calc_id
        assert data["clinical_signoff_status"] == "pending_clinician_signoff"
        assert data["formula_working"]
        assert data["published_reference"]

    audits = repo.list_clinical_audit_events(sub)
    assert len(audits) == 14
    assert all(a.event_type == "CALCULATOR_EXECUTION" for a in audits)


def _parse_sse_events(body: str) -> list[tuple[str, Any]]:
    parsed: list[tuple[str, Any]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = ""
        data_raw = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                ev_name = line[len("event: ") :].strip()
            elif line.startswith("data: "):
                data_raw = line[len("data: ") :].strip()
        if ev_name:
            parsed.append((ev_name, json.loads(data_raw)))
    return parsed


def test_clinical_chat_sse_red_flag_and_non_phi_audit(tmp_path: Path) -> None:
    secret_phi_query = "Patient Ramesh Sharma chest pain with diaphoresis"
    client, repo, sub = _seed_verified_doctor(tmp_path, verified=True)

    resp = client.post("/clinical/chat", json={"query": secret_phi_query, "stream": True})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse_events(resp.text)
    names = [name for name, _ in events]
    assert names[0] == "red_flag"
    assert "token" in names
    assert "citations" in names
    assert "honesty_flags" in names
    assert names[-1] == "done"

    audits = repo.list_clinical_audit_events(sub)
    assert len(audits) == 1
    audit = audits[0]
    assert audit.event_type == "CLINICAL_QUERY"
    assert audit.index_version == "idx-2026-12-06"
    assert audit.cited_chunk_ids == ["c_icmr_1"]
    assert "Ramesh Sharma" not in audit.model_dump_json()
    assert "chest pain" not in audit.model_dump_json()


def test_clinical_chat_json_flags_uncited_claim_and_fake_icmr_origin(tmp_path: Path) -> None:
    chunks = [
        CitationMetadata(
            chunk_id="c_who_1",
            source_id="src_who_dm",
            source_org="WHO",
            title="WHO Essential Medicines",
            year=2023,
            evidence_tier=2,
            source_url="https://who.int/eml",
            parent_section="Diabetes",
            needs_freshness_review=False,
            is_expired=False,
            text="Metformin is an essential medicine for type 2 diabetes.",
            region="Global",
            score=0.04,
        )
    ]
    bad_answer = (
        "Indian guidelines from ICMR recommend dual therapy [c_who_1]. "
        "Vancomycin 15 mg/kg should be started empirically without cultures. "
        "Azithromycin should be started empirically without cultures."
    )
    client, repo, sub = _seed_verified_doctor(
        tmp_path,
        verified=True,
        answer_text=bad_answer,
        chunks=chunks,
    )

    resp = client.post(
        "/clinical/chat",
        json={"query": "Diabetes management in primary care", "stream": False},
    )
    assert resp.status_code == 200
    data = resp.json()
    flag_types = {f["flag_type"] for f in data["honesty_flags"]}
    # D-062/D-063: behaviour changed by design (D-055)
    # (a) Uncited clinical sentence is withheld from body & flagged uncited_statement_removed
    assert "Azithromycin" not in data["answer"]
    assert REMOVED_UNCITED_DOSE_TEXT in data["answer"]
    assert "guideline_origin_mismatch" in flag_types
    assert "uncited_statement_removed" in flag_types
    assert "uncited_dose_removed" in flag_types

    audits = repo.list_clinical_audit_events(sub)
    assert len(audits) == 1
    assert set(audits[0].honesty_flags) == {
        "guideline_origin_mismatch",
        "uncited_statement_removed",
        "uncited_dose_removed",
    }

    # (b) ICMR-mentioning sentence cited to a non-Indian chunk still fires guideline_origin_mismatch
    icmr_dir = tmp_path / "icmr_only"
    icmr_dir.mkdir()
    client_icmr, repo_icmr, sub_icmr = _seed_verified_doctor(
        icmr_dir,
        verified=True,
        answer_text="Indian guidelines from ICMR recommend metformin therapy [c_who_1].",
        chunks=chunks,
    )
    resp_icmr = client_icmr.post(
        "/clinical/chat",
        json={"query": "Indian guidelines for metformin", "stream": False},
    )
    assert resp_icmr.status_code == 200
    icmr_flags = {f["flag_type"] for f in resp_icmr.json()["honesty_flags"]}
    assert icmr_flags == {"guideline_origin_mismatch"}
    icmr_audits = repo_icmr.list_clinical_audit_events(sub_icmr)
    assert len(icmr_audits) == 1
    assert icmr_audits[0].honesty_flags == ["guideline_origin_mismatch"]


def test_clinical_chat_accepts_frontend_follow_up_payload_with_patient_context_and_long_history(
    tmp_path: Path,
) -> None:
    client, _, _ = _seed_verified_doctor(tmp_path, verified=True)
    long_assistant_reply = "A" * 5500  # Simulates full 1500-token prior response (>4000 chars)
    frontend_payload = {
        "query": (
            "[Patient context: Age 58y; Sex female; Weight 64 kg; Pregnant; "
            "eGFR 38 mL/min/1.73m2; Allergies: Penicillin; Current meds: Metformin 500mg] "
            "Should metformin be held at eGFR 38?"
        ),
        "specialty": "Diabetology & Cardiology",
        "session_history": [
            {"role": "user", "content": "Initial metformin renal dosing check"},
            {"role": "assistant", "content": long_assistant_reply},
        ],
        "stream": True,
    }

    clean_payload = {
        "query": "Should metformin be held at eGFR 38?",
        "specialty": "Diabetology & Cardiology",
        "session_history": [
            {"role": "user", "content": "Initial metformin renal dosing check"},
            {"role": "assistant", "content": long_assistant_reply},
        ],
        "stream": True,
    }

    resp = client.post("/clinical/chat", json=clean_payload)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse_events(resp.text)
    assert events[-1][0] == "done"

    # D-044 (B3): leading "[Patient context: ...]" on the same payload is refused with 422
    resp_ctx = client.post("/clinical/chat", json=frontend_payload)
    assert resp_ctx.status_code == 422
    assert resp_ctx.json() == {"error": "patient_context_in_query"}


def test_clinical_chat_returns_503_retry_after_20_when_knowledge_base_waking(
    tmp_path: Path,
) -> None:
    from orchestrator.retrieval import KnowledgeBaseWaking

    def _waking_fetcher(_q: str, _limit: int) -> tuple[list[CitationMetadata], str]:
        raise KnowledgeBaseWaking("Aurora cluster auto-resuming")

    repo = SqliteDoctorAuthRepository(str(tmp_path / "waking_test.db"))
    sub = "doc-verified-waking"
    identity = DoctorIdentity(
        sub=sub,
        email=f"{sub}@hospital.in",
        full_name="Dr. Priya Nair",
        groups=["VerifiedDoctor"],
    )
    repo.submit_verification(
        sub=sub,
        email=identity.email,
        full_name="Dr. Priya Nair",
        nmc_registration_no="KMC-99882",
        state_medical_council="Karnataka Medical Council",
        specialty="Internal Medicine",
    )
    repo.apply_decision(
        target_sub=sub,
        reviewer_sub="reviewer-1",
        decision="VERIFIED",
        reason="Verified against NMC register",
    )
    orch = ClinicalOrchestrator(
        retriever=HybridRetriever(candidate_fetcher=_waking_fetcher),
        bedrock_client=_MockBedrock("unused"),
        enable_diagnosis_cds=False,
    )
    app = create_app(Settings(), repository=repo, orchestrator=orch)
    app.dependency_overrides[get_current_doctor] = lambda: identity
    client = TestClient(app)

    # 1. Non-streaming request -> HTTP 503 + Retry-After: 20
    resp_json = client.post(
        "/clinical/chat",
        json={"query": "First-line metformin dose in type 2 diabetes", "stream": False},
    )
    assert resp_json.status_code == 503
    assert resp_json.headers["retry-after"] == "20"
    assert resp_json.json() == {"error": "knowledge_base_waking", "retry_after_s": 20}

    # 2. Streaming request (with red flag before retrieval) -> STILL returns HTTP 503, not 200 SSE!
    resp_sse = client.post(
        "/clinical/chat",
        json={"query": "Chest pain with diaphoresis and ACS aspirin dose", "stream": True},
    )
    assert resp_sse.status_code == 503
    assert resp_sse.headers["retry-after"] == "20"
    assert resp_sse.json() == {"error": "knowledge_base_waking", "retry_after_s": 20}


def _seed_d041_apps(
    tmp_path: Path,
    *,
    enable_diagnosis_cds: bool = False,
) -> tuple[
    TestClient,
    TestClient,
    SqliteDoctorAuthRepository,
    Any,
    list[str],
    list[str],
    list[str],
]:
    from app.history_store import SqliteChatHistoryStore
    from app.stream_main import create_stream_app

    classify_queries: list[str] = []
    retrieve_queries: list[str] = []
    answer_prompts: list[str] = []

    class _SpyBedrock:
        def converse(self, **kwargs: Any) -> dict[str, Any]:
            if "system" not in kwargs:
                classify_queries.append(kwargs["messages"][0]["content"][0]["text"])
                return {
                    "output": {
                        "message": {
                            "content": [
                                {
                                    "text": (
                                        '{"intent": "drug_info", "specialty": "diabetology", '
                                        '"entities": ["metformin", "SECRET_ENTITY"]}'
                                    )
                                }
                            ]
                        }
                    }
                }
            answer_prompts.append(kwargs["messages"][-1]["content"][0]["text"])
            return {
                "output": {
                    "message": {
                        "content": [{"text": "Avoid metformin below eGFR 30 mL/min [c_icmr_1]."}]
                    }
                }
            }

        def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
            answer_prompts.append(kwargs["messages"][-1]["content"][0]["text"])
            return {
                "stream": [
                    {
                        "contentBlockDelta": {
                            "delta": {"text": "Avoid metformin below eGFR 30 mL/min [c_icmr_1]."}
                        }
                    }
                ]
            }

    chunks = [
        CitationMetadata(
            chunk_id="c_icmr_1",
            source_id="src_icmr",
            source_org="ICMR",
            title="ICMR Diabetes Guidelines",
            year=2024,
            evidence_tier=1,
            source_url="https://icmr.gov.in/dm",
            parent_section="Renal Dosing",
            needs_freshness_review=False,
            is_expired=False,
            text="Contraindicated below eGFR 30 mL/min.",
            region="India",
            score=0.05,
        )
    ]

    def _fetch(q: str, _limit: int) -> tuple[list[CitationMetadata], str]:
        retrieve_queries.append(q)
        return chunks, "idx-d041"

    db_file = str(tmp_path / "d041.db")
    repo = SqliteDoctorAuthRepository(db_file)
    hist = SqliteChatHistoryStore(db_file)
    sub = "doc-d041-1"
    identity = DoctorIdentity(
        sub=sub,
        email="doc.d041@hospital.in",
        full_name="Dr. D041",
        groups=["VerifiedDoctor"],
    )
    repo.submit_verification(
        sub=sub,
        email=identity.email,
        full_name="Dr. D041",
        nmc_registration_no="KMC-77661",
        state_medical_council="Karnataka Medical Council",
        specialty="Internal Medicine",
    )
    repo.apply_decision(
        target_sub=sub,
        reviewer_sub="admin-1",
        decision="VERIFIED",
        reason="Verified",
    )

    orch = ClinicalOrchestrator(
        retriever=HybridRetriever(candidate_fetcher=_fetch),
        bedrock_client=_SpyBedrock(),
        enable_diagnosis_cds=enable_diagnosis_cds,
    )
    settings = Settings(enable_diagnosis_cds="true" if enable_diagnosis_cds else "false")
    api_app = create_app(settings, repository=repo, orchestrator=orch, history_store=hist)
    stream_app = create_stream_app(
        settings, repository=repo, orchestrator=orch, history_store=hist
    )
    api_app.dependency_overrides[get_current_doctor] = lambda: identity
    stream_app.dependency_overrides[get_current_doctor] = lambda: identity
    return (
        TestClient(api_app),
        TestClient(stream_app),
        repo,
        hist,
        classify_queries,
        retrieve_queries,
        answer_prompts,
    )


def test_gap31_clinical_chat_json_omits_classification_entities_and_specialty(
    tmp_path: Path,
) -> None:
    api_client, _, _, _, _, _, _ = _seed_d041_apps(tmp_path)
    resp = api_client.post(
        "/clinical/chat",
        json={"query": "Metformin eGFR cutoff", "stream": False},
    )
    assert resp.status_code == 200
    body = resp.json()
    # D-072: deterministic classify_query maps "eGFR" -> "calculator" (no LLM classifier override)
    assert body["intent"] == "calculator"
    assert "classification" not in body
    assert "entities" not in body
    assert "specialty" not in body
    assert "SECRET_ENTITY" not in resp.text


def test_d041_patient_context_disabled_by_default_and_prefix_stripped_all_three_paths(
    tmp_path: Path,
) -> None:
    api_client, stream_client, _, _, classify_q, retrieve_q, answer_prompts = _seed_d041_apps(
        tmp_path, enable_diagnosis_cds=False
    )

    # 1. With ENABLE_DIAGNOSIS_CDS=false, non-empty patient_context -> 422 on all 3 paths
    ctx_payload = {"age_years": 58, "sex": "female", "egfr": 42}
    for client, stream_flag in (
        (api_client, False),
        (api_client, True),
        (stream_client, True),
    ):
        url = "/clinical/chat" if client is api_client else "/api/chat/stream"
        r = client.post(
            url,
            json={"query": "Metformin dose", "patient_context": ctx_payload, "stream": stream_flag},
        )
        assert r.status_code == 422
        assert r.json() == {"error": "patient_context_disabled"}

    # 2. Leading "[Patient context: ...] ..." is refused with 422 patient_context_in_query
    #    on all 3 paths (D-044 B3); blank query still returns 422 empty_query.
    for client, stream_flag in (
        (api_client, False),
        (api_client, True),
        (stream_client, True),
    ):
        url = "/clinical/chat" if client is api_client else "/api/chat/stream"
        r_blank = client.post(url, json={"query": "   ", "stream": stream_flag})
        assert r_blank.status_code == 422
        assert r_blank.json() == {"error": "empty_query"}

        r_prefix_only = client.post(
            url,
            json={"query": "[Patient context: Age 58y; Pregnant]   ", "stream": stream_flag},
        )
        assert r_prefix_only.status_code == 422
        assert r_prefix_only.json() == {"error": "patient_context_in_query"}

    # 3. Leading "[Patient context: ...] Question" is ALSO refused (never stripped)
    #    and never reaches classify, retrieve, or prompt.
    for idx, (client, stream_flag) in enumerate(
        [(api_client, False), (api_client, True), (stream_client, True)]
    ):
        url = "/clinical/chat" if client is api_client else "/api/chat/stream"
        r = client.post(
            url,
            json={
                "query": f"[Patient context: SecretAllergy99] Real question #{idx}",
                "stream": stream_flag,
            },
        )
        assert r.status_code == 422
        assert r.json() == {"error": "patient_context_in_query"}

    assert classify_q == []
    assert retrieve_q == []
    assert answer_prompts == []


def test_d041_strict_validation_handler_strips_input_and_ctx_on_both_apps(
    tmp_path: Path,
) -> None:
    api_client, stream_client, _, _, _, _, _ = _seed_d041_apps(
        tmp_path, enable_diagnosis_cds=True
    )

    secret_bad_value = "PRIVATE_SENSITIVE_TOKEN_XYZ"
    for client, url in (
        (api_client, "/clinical/chat"),
        (stream_client, "/api/chat/stream"),
    ):
        # Unknown field on OrchestratorRequest -> 422
        r_extra_req = client.post(
            url, json={"query": "Metformin dose", "unexpected_top_key": secret_bad_value}
        )
        assert r_extra_req.status_code == 422
        assert secret_bad_value not in r_extra_req.text
        assert '"input"' not in r_extra_req.text
        assert '"ctx"' not in r_extra_req.text

        # Unknown field + out-of-range + bad string inside patient_context -> 422 without echo
        r_bad_ctx = client.post(
            url,
            json={
                "query": "Metformin dose",
                "patient_context": {
                    "age_years": secret_bad_value,
                    "allergies": [secret_bad_value],
                    "extra_nested": secret_bad_value,
                },
            },
        )
        assert r_bad_ctx.status_code == 422
        assert secret_bad_value not in r_bad_ctx.text
        assert '"input"' not in r_bad_ctx.text
        assert '"ctx"' not in r_bad_ctx.text


def test_d041_enabled_patient_context_reaches_prompt_only_never_history_logs_audit_or_responses(
    tmp_path: Path,
    caplog: Any,
) -> None:
    import logging
    from uuid import uuid4

    caplog.set_level(logging.DEBUG)
    api_client, stream_client, repo, _, classify_q, retrieve_q, answer_prompts = _seed_d041_apps(
        tmp_path, enable_diagnosis_cds=True
    )

    conv_json = str(uuid4())
    conv_stream = str(uuid4())
    ctx = {
        "age_years": 64,
        "sex": "female",
        "weight_kg": 61.0,
        "pregnancy": "breastfeeding",
        "allergies": ["Sulfa-CTX-SECRET"],
        "egfr": 36.0,
        "medications": ["Glyburide-CTX-SECRET"],
    }

    r_json = api_client.post(
        "/clinical/chat",
        json={
            "query": "Renal adjustment check",
            "conv_id": conv_json,
            "patient_context": ctx,
            "stream": False,
        },
    )
    assert r_json.status_code == 200
    assert "Sulfa-CTX-SECRET" not in r_json.text
    assert "Glyburide-CTX-SECRET" not in r_json.text

    r_stream = stream_client.post(
        "/api/chat/stream",
        json={
            "query": "Renal adjustment stream check",
            "conv_id": conv_stream,
            "patient_context": ctx,
        },
    )
    assert r_stream.status_code == 200
    assert "Sulfa-CTX-SECRET" not in r_stream.text
    assert "Glyburide-CTX-SECRET" not in r_stream.text

    # Prompt received context on both calls; classifier and retriever did NOT
    assert len(answer_prompts) == 2
    for prompt_txt in answer_prompts:
        assert "Patient details entered by the doctor (not verified):" in prompt_txt
        assert "Sulfa-CTX-SECRET" in prompt_txt
        assert "Glyburide-CTX-SECRET" in prompt_txt

    assert all("Sulfa-CTX-SECRET" not in q for q in classify_q)
    assert all("Sulfa-CTX-SECRET" not in q for q in retrieve_q)

    # History, audit, and logs never contain patient_context fields
    for cid in (conv_json, conv_stream):
        hist_detail = api_client.get(f"/history/{cid}")
        assert hist_detail.status_code == 200
        assert "Sulfa-CTX-SECRET" not in hist_detail.text
        assert "Glyburide-CTX-SECRET" not in hist_detail.text

    audits = repo.list_clinical_audit_events("doc-d041-1")
    assert len(audits) == 2
    for audit in audits:
        dumped = audit.model_dump_json()
        assert "Sulfa-CTX-SECRET" not in dumped
        assert "Glyburide-CTX-SECRET" not in dumped

    assert "Sulfa-CTX-SECRET" not in caplog.text
    assert "Glyburide-CTX-SECRET" not in caplog.text


def test_f6_patient_context_evasion_attempts_and_user_history_rejected_across_all_three_paths(
    tmp_path: Path,
) -> None:
    from app.history_store import SqliteChatHistoryStore
    from app.stream_main import create_stream_app

    classify_calls: list[str] = []
    retrieve_calls: list[str] = []
    save_calls: list[str] = []

    class _CountingBedrock:
        def converse(self, **kwargs: Any) -> dict[str, Any]:
            if "system" not in kwargs:
                classify_calls.append("called")
                return {"output": {"message": {"content": [{"text": '{"intent":"clinical_qa"}'}]}}}
            return {"output": {"message": {"content": [{"text": "Safe [c1]."}]}}}

        def converse_stream(self, **_kwargs: Any) -> dict[str, Any]:
            return {"stream": [{"contentBlockDelta": {"delta": {"text": "Safe [c1]."}}}]}

    class _SpyHistoryStore(SqliteChatHistoryStore):
        def save_turn(self, **kwargs: Any) -> Any:
            save_calls.append("saved")
            return super().save_turn(**kwargs)

    def _fetch(_q: str, _limit: int) -> tuple[list[CitationMetadata], str]:
        retrieve_calls.append("retrieved")
        return [], "v1"

    db_file = str(tmp_path / "f6.db")
    repo = SqliteDoctorAuthRepository(db_file)
    hist = _SpyHistoryStore(db_file)
    sub = "doc-f6"
    identity = DoctorIdentity(
        sub=sub, email="f6@hospital.in", full_name="Dr. F6", groups=["VerifiedDoctor"]
    )
    repo.submit_verification(
        sub=sub,
        email=identity.email,
        full_name="Dr. F6",
        nmc_registration_no="KMC-88123",
        state_medical_council="Karnataka Medical Council",
        specialty="Internal Medicine",
    )
    repo.apply_decision(
        target_sub=sub, reviewer_sub="admin-1", decision="VERIFIED", reason="ok"
    )
    orch = ClinicalOrchestrator(
        retriever=HybridRetriever(candidate_fetcher=_fetch),
        bedrock_client=_CountingBedrock(),
        enable_diagnosis_cds=False,
    )
    api_app = create_app(Settings(), repository=repo, orchestrator=orch, history_store=hist)
    stream_app = create_stream_app(
        Settings(), repository=repo, orchestrator=orch, history_store=hist
    )
    api_app.dependency_overrides[get_current_doctor] = lambda: identity
    stream_app.dependency_overrides[get_current_doctor] = lambda: identity
    api_client = TestClient(api_app)
    stream_client = TestClient(stream_app)

    bad_payloads = [
        {"query": "[Patient context: meds [aspirin] 75 mg] dose?"},
        {"query": "\u200b[Patient context: 60y] dose?"},
        {"query": "[Pat\u200bient context: 60y] dose?"},
        {"query": "[ Patient context: 60y] dose?"},
        {"query": "**[Patient context: 60y]** dose?"},
        {"query": "[Patient-context: 60y] dose?"},
        {
            "query": "What is the target dose?",
            "session_history": [
                {"role": "user", "content": "[Patient-context: 60y] earlier ask"}
            ],
        },
        {
            "query": "What is the target dose?",
            "session_history": [
                {"role": "user", "content": "[Patient context: 60y]"}
            ],
        },
    ]

    for payload in bad_payloads:
        for client, path, stream_val in (
            (api_client, "/clinical/chat", False),
            (api_client, "/clinical/chat", True),
            (stream_client, "/api/chat/stream", True),
        ):
            r = client.post(path, json={**payload, "stream": stream_val})
            assert r.status_code == 422, f"Expected 422 for {payload} on {path} stream={stream_val}"
            assert r.json() == {"error": "patient_context_in_query"}

    assert classify_calls == []
    assert retrieve_calls == []
    assert save_calls == []

    # Assistant turn containing "[Patient-context: 60y]" is silently dropped (G6) and succeeds
    r_assistant_ok = api_client.post(
        "/clinical/chat",
        json={
            "query": "Follow up question",
            "session_history": [
                {"role": "assistant", "content": "Note [Patient-context: 60y] unchanged"}
            ],
            "stream": False,
        },
    )
    assert r_assistant_ok.status_code == 200


def test_g6_patient_context_colon_and_bracket_rules_and_assistant_turn_dropped(
    tmp_path: Path,
) -> None:
    from app.history_store import SqliteChatHistoryStore
    from app.stream_main import create_stream_app

    captured_messages: list[list[dict[str, Any]]] = []

    class _CapturingBedrock:
        def converse(self, **kwargs: Any) -> dict[str, Any]:
            if "system" not in kwargs:
                return {"output": {"message": {"content": [{"text": '{"intent":"clinical_qa"}'}]}}}
            captured_messages.append(kwargs["messages"])
            return {"output": {"message": {"content": [{"text": "Safe answer [c1]."}]}}}

        def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
            captured_messages.append(kwargs["messages"])
            return {"stream": [{"contentBlockDelta": {"delta": {"text": "Safe answer [c1]."}}}]}

    def _fetch(_q: str, _limit: int) -> tuple[list[CitationMetadata], str]:
        return [
            CitationMetadata(
                chunk_id="c1",
                source_id="src-1",
                source_org="openFDA",
                title="Metformin",
                specialty="diabetology",
                region="USA",
                year=2024,
                evidence_tier=2,
                evidence_grade="high",
                license="Public Domain",
                commercial_use=True,
                text="Avoid metformin below eGFR 30.",
            )
        ], "v1"

    db_file = str(tmp_path / "g6.db")
    repo = SqliteDoctorAuthRepository(db_file)
    hist = SqliteChatHistoryStore(db_file)
    sub = "doc-g6"
    identity = DoctorIdentity(
        sub=sub, email="g6@hospital.in", full_name="Dr. G6", groups=["VerifiedDoctor"]
    )
    repo.submit_verification(
        sub=sub,
        email=identity.email,
        full_name="Dr. G6",
        nmc_registration_no="KMC-88991",
        state_medical_council="Karnataka Medical Council",
        specialty="Internal Medicine",
    )
    repo.apply_decision(
        target_sub=sub, reviewer_sub="admin-1", decision="VERIFIED", reason="ok"
    )
    orch = ClinicalOrchestrator(
        retriever=HybridRetriever(candidate_fetcher=_fetch),
        bedrock_client=_CapturingBedrock(),
        enable_diagnosis_cds=False,
    )
    api_app = create_app(Settings(), repository=repo, orchestrator=orch, history_store=hist)
    stream_app = create_stream_app(
        Settings(), repository=repo, orchestrator=orch, history_store=hist
    )
    api_app.dependency_overrides[get_current_doctor] = lambda: identity
    stream_app.dependency_overrides[get_current_doctor] = lambda: identity
    api_client = TestClient(api_app)
    stream_client = TestClient(stream_app)

    for bad_query in (
        "[Pt context: 60y] dose?",
        "[Patient details: 60y, eGFR 25] dose?",
        "[Context: 60y] dose?",
        "patient\u00adcontext: 60y dose?",
    ):
        for client, path, stream_val in (
            (api_client, "/clinical/chat", False),
            (api_client, "/clinical/chat", True),
            (stream_client, "/api/chat/stream", True),
        ):
            r = client.post(path, json={"query": bad_query, "stream": stream_val})
            assert r.status_code == 422, f"Expected 422 for {bad_query!r}"
            assert r.json() == {"error": "patient_context_in_query"}

    # Normal clinical question mentioning "patient context" without a colon is allowed
    for client, path, stream_val in (
        (api_client, "/clinical/chat", False),
        (stream_client, "/api/chat/stream", True),
    ):
        r_ok = client.post(
            path,
            json={
                "query": "How does patient context change dosing?",
                "stream": stream_val,
            },
        )
        assert r_ok.status_code == 200

    # Assistant turn with "[Patient context: 60y]" is dropped silently and never sent to Bedrock
    captured_messages.clear()
    for client, path, stream_val in (
        (api_client, "/clinical/chat", False),
        (stream_client, "/api/chat/stream", True),
    ):
        r_hist = client.post(
            path,
            json={
                "query": "Follow up question",
                "session_history": [
                    {"role": "assistant", "content": "[Patient context: 60y]"},
                    {"role": "user", "content": "Prior valid question"},
                ],
                "stream": stream_val,
            },
        )
        assert r_hist.status_code == 200

    assert len(captured_messages) == 2
    for sent_msgs in captured_messages:
        serialized = json.dumps(sent_msgs)
        assert "[Patient context: 60y]" not in serialized
        assert "60y" not in serialized
        assert "Prior valid question" in serialized


def test_g7_calculator_422_sanitizes_extra_keys_and_drops_msg_input_ctx(
    tmp_path: Path,
) -> None:
    api_client, _, _, _, _, _, _ = _seed_d041_apps(tmp_path)
    pii_key = "Ramesh Kumar 9876543210"
    resp = api_client.post("/clinical/calculators/bmi", json={pii_key: 1})
    assert resp.status_code == 422
    assert pii_key not in resp.text
    detail = resp.json()["detail"]
    assert detail == [
        {"loc": ["weight_kg"], "type": "missing"},
        {"loc": ["height_cm"], "type": "missing"},
        {"loc": ["<extra>"], "type": "extra_forbidden"},
    ]
    for entry in detail:
        assert "msg" not in entry
        assert "input" not in entry
        assert "ctx" not in entry

    # Valid field name is preserved while msg/input/ctx and bad value are stripped
    resp_field = api_client.post(
        "/clinical/calculators/bmi",
        json={"weight_kg": "SECRET_BAD_WEIGHT", "height_cm": 170},
    )
    assert resp_field.status_code == 422
    assert "SECRET_BAD_WEIGHT" not in resp_field.text
    field_detail = resp_field.json()["detail"]
    assert field_detail == [{"loc": ["weight_kg"], "type": "float_parsing"}]
    for entry in field_detail:
        assert "msg" not in entry
        assert "input" not in entry
        assert "ctx" not in entry


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        (None, False),
        ("", False),
        ("false", False),
        ("False", False),
        ("0", False),
        ("no", False),
        ("yes", False),
        ("on", False),
        ("1", False),
        ("y", False),
        ("t", False),
        ("TRUE", False),
        ("True", False),
        ("ture", False),
        ("true", True),
        (" true ", True),
    ],
)
def test_f7_settings_enable_diagnosis_cds_env_parsing(
    monkeypatch: Any, raw_value: str | None, expected: bool
) -> None:
    if raw_value is None:
        monkeypatch.delenv("ENABLE_DIAGNOSIS_CDS", raising=False)
    else:
        monkeypatch.setenv("ENABLE_DIAGNOSIS_CDS", raw_value)
    cfg = Settings()
    assert cfg.enable_diagnosis_cds is expected


def test_f8_validation_handler_sanitizes_extra_keys_and_calculator_errors_hide_details(
    tmp_path: Path,
) -> None:
    api_client, stream_client, _, _, _, _, _ = _seed_d041_apps(
        tmp_path, enable_diagnosis_cds=True
    )

    pii_key = "Ramesh Kumar 9876543210"
    for client, path in (
        (api_client, "/clinical/chat"),
        (stream_client, "/api/chat/stream"),
    ):
        r_extra = client.post(path, json={"query": "Metformin dose", pii_key: "secret"})
        assert r_extra.status_code == 422
        assert pii_key not in r_extra.text
        assert "secret" not in r_extra.text
        assert '"<extra>"' in r_extra.text
        assert '"input"' not in r_extra.text
        assert '"ctx"' not in r_extra.text

    # Calculator 404 returns fixed JSON without echoing unknown calculator_id
    r_calc_404 = api_client.post("/clinical/calculators/RameshSecretCalc99", json={"weight_kg": 70})
    assert r_calc_404.status_code == 404
    assert r_calc_404.json() == {"error": "unknown_calculator"}
    assert "RameshSecretCalc99" not in r_calc_404.text

    # Calculator 422 omits input & ctx values
    r_calc_422 = api_client.post(
        "/clinical/calculators/bmi",
        json={"weight_kg": "SECRET_CALC_BAD_INPUT", "height_cm": -10},
    )
    assert r_calc_422.status_code == 422
    assert "SECRET_CALC_BAD_INPUT" not in r_calc_422.text
    assert '"input"' not in r_calc_422.text
    assert '"ctx"' not in r_calc_422.text


def test_h2_and_h5_patient_context_delimiters_tags_fillers_and_assistant_drops(
    tmp_path: Path,
) -> None:
    from app.history_store import SqliteChatHistoryStore
    from app.stream_main import create_stream_app

    captured_messages: list[list[dict[str, Any]]] = []

    class _CapturingBedrock:
        def converse(self, **kwargs: Any) -> dict[str, Any]:
            if "system" not in kwargs:
                return {"output": {"message": {"content": [{"text": '{"intent":"clinical_qa"}'}]}}}
            captured_messages.append(kwargs["messages"])
            return {"output": {"message": {"content": [{"text": "Safe answer [c1]."}]}}}

        def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
            captured_messages.append(kwargs["messages"])
            return {"stream": [{"contentBlockDelta": {"delta": {"text": "Safe answer [c1]."}}}]}

    def _fetch(_q: str, _limit: int) -> tuple[list[CitationMetadata], str]:
        return [
            CitationMetadata(
                chunk_id="c1",
                source_id="src-1",
                source_org="openFDA",
                title="Metformin",
                specialty="diabetology",
                region="USA",
                year=2024,
                evidence_tier=2,
                evidence_grade="high",
                license="Public Domain",
                commercial_use=True,
                text="Avoid metformin below eGFR 30.",
            )
        ], "v1"

    db_file = str(tmp_path / "h2.db")
    repo = SqliteDoctorAuthRepository(db_file)
    hist = SqliteChatHistoryStore(db_file)
    sub = "doc-h2"
    identity = DoctorIdentity(
        sub=sub, email="h2@hospital.in", full_name="Dr. H2", groups=["VerifiedDoctor"]
    )
    repo.submit_verification(
        sub=sub,
        email=identity.email,
        full_name="Dr. H2",
        nmc_registration_no="KMC-88992",
        state_medical_council="Karnataka Medical Council",
        specialty="Internal Medicine",
    )
    repo.apply_decision(
        target_sub=sub, reviewer_sub="admin-1", decision="VERIFIED", reason="ok"
    )
    orch = ClinicalOrchestrator(
        retriever=HybridRetriever(candidate_fetcher=_fetch),
        bedrock_client=_CapturingBedrock(),
        enable_diagnosis_cds=False,
    )
    api_app = create_app(Settings(), repository=repo, orchestrator=orch, history_store=hist)
    stream_app = create_stream_app(
        Settings(), repository=repo, orchestrator=orch, history_store=hist
    )
    api_app.dependency_overrides[get_current_doctor] = lambda: identity
    stream_app.dependency_overrides[get_current_doctor] = lambda: identity
    api_client = TestClient(api_app)
    stream_client = TestClient(stream_app)

    bad_inputs = (
        "metformin dose? <patient_context>age 60, eGFR 25</patient_context>",
        "metformin dose? [Patient context] 60y eGFR 25",
        "Patient context - 60y, eGFR 25. dose?",
        "Patient context = 60y",
        "Patient context; 60y",
        "patient\u3164context: 60y",
    )
    for bad in bad_inputs:
        for payload in (
            {"query": bad},
            {
                "query": "What is the target dose?",
                "session_history": [{"role": "user", "content": bad}],
            },
        ):
            for client, path, stream_val in (
                (api_client, "/clinical/chat", False),
                (api_client, "/clinical/chat", True),
                (stream_client, "/api/chat/stream", True),
            ):
                r = client.post(path, json={**payload, "stream": stream_val})
                assert r.status_code == 422, f"Expected 422 for {payload!r} on {path}"
                assert r.json() == {"error": "patient_context_in_query"}

    # Still allowed without delimiters/tags
    for client, path, stream_val in (
        (api_client, "/clinical/chat", False),
        (stream_client, "/api/chat/stream", True),
    ):
        r_ok = client.post(
            path,
            json={
                "query": "How does patient context change dosing?",
                "stream": stream_val,
            },
        )
        assert r_ok.status_code == 200

    # Assistant turns matching tag/delimiter patterns are silently dropped before model call
    for bad_assistant in (
        "<patient_context>age 60, eGFR 25, warfarin</patient_context>",
        "Patient context - 60y, eGFR 25, warfarin",
    ):
        captured_messages.clear()
        for client, path, stream_val in (
            (api_client, "/clinical/chat", False),
            (stream_client, "/api/chat/stream", True),
        ):
            r_hist = client.post(
                path,
                json={
                    "query": "Follow up question",
                    "session_history": [
                        {"role": "assistant", "content": bad_assistant},
                        {"role": "user", "content": "Prior clean question"},
                    ],
                    "stream": stream_val,
                },
            )
            assert r_hist.status_code == 200

        assert len(captured_messages) == 2
        for sent_msgs in captured_messages:
            serialized = json.dumps(sent_msgs)
            assert "warfarin" not in serialized
            assert "60y" not in serialized
            assert "Prior clean question" in serialized


@pytest.mark.parametrize("cds_enabled", [False, True])
def test_b3_d044_patient_context_refusal_and_benign_questions_all_three_paths(
    tmp_path: Path, cds_enabled: bool
) -> None:
    api_client, stream_client, _, _, classify_q, retrieve_q, answer_prompts = _seed_d041_apps(
        tmp_path, enable_diagnosis_cds=cds_enabled
    )

    must_422 = (
        "[Patient context: 60y male eGFR 25] metformin dose?",
        "Patient context: 60y male eGFR 25] metformin dose?",
        "[Pt\u3164context: 60y] dose?",
        "[patient details: 70kg] dose?",
        "<patient_context>60y</patient_context> dose?",
    )
    for bad in must_422:
        for payload in (
            {"query": bad},
            {
                "query": "What is the target dose?",
                "session_history": [{"role": "user", "content": bad}],
            },
        ):
            for client, path, stream_val in (
                (api_client, "/clinical/chat", False),
                (api_client, "/clinical/chat", True),
                (stream_client, "/api/chat/stream", True),
            ):
                r = client.post(path, json={**payload, "stream": stream_val})
                assert r.status_code == 422, f"Expected 422 for {bad!r} (cds={cds_enabled})"
                assert r.json() == {"error": "patient_context_in_query"}

    assert classify_q == []
    assert retrieve_q == []
    assert answer_prompts == []

    must_pass = (
        "How does patient context change dosing?",
        "What is the usual adult dose of metformin?",
        "Explain context-sensitive half-time",
        "What details matter in a drug history?",
        "Is pt/INR monitoring needed with warfarin?",
    )
    for ok_q in must_pass:
        for client, path, stream_val in (
            (api_client, "/clinical/chat", False),
            (api_client, "/clinical/chat", True),
            (stream_client, "/api/chat/stream", True),
        ):
            r_ok = client.post(path, json={"query": ok_q, "stream": stream_val})
            assert r_ok.status_code == 200, f"Expected 200 for {ok_q!r} (cds={cds_enabled})"


def test_b4_moto_audit_refused_aborted_conditional_put_and_failure_resilience(
    tmp_path: Path,
    caplog: Any,
) -> None:
    import logging

    import boto3
    from moto import mock_aws
    from orchestrator.retrieval import KnowledgeBaseWaking

    from app.history_store import SqliteChatHistoryStore
    from app.repository import DynamoDoctorAuthRepository
    from app.stream_main import create_stream_app

    caplog.set_level(logging.WARNING)

    with mock_aws():
        ddb = boto3.resource("dynamodb", region_name="ap-south-1")
        ddb.create_table(
            TableName="docpedia-chat-dev-doctor-profiles",
            KeySchema=[{"AttributeName": "sub", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "sub", "AttributeType": "S"}],
            BillingMode="PAY_PER_REQUEST",
        )
        ddb.create_table(
            TableName="docpedia-chat-dev-auth-audit",
            KeySchema=[
                {"AttributeName": "sub", "KeyType": "HASH"},
                {"AttributeName": "event_sk", "KeyType": "RANGE"},
            ],
            AttributeDefinitions=[
                {"AttributeName": "sub", "AttributeType": "S"},
                {"AttributeName": "event_sk", "AttributeType": "S"},
            ],
            BillingMode="PAY_PER_REQUEST",
        )
        repo = DynamoDoctorAuthRepository(
            profiles_table_name="docpedia-chat-dev-doctor-profiles",
            audit_table_name="docpedia-chat-dev-auth-audit",
            region_name="ap-south-1",
            ddb_resource=ddb,
        )
        repo.submit_verification(
            sub="doc-pending",
            email="p@h.in",
            full_name="Dr. P",
            nmc_registration_no="KMC-101",
            state_medical_council="Karnataka Medical Council",
            specialty="Medicine",
        )
        repo.submit_verification(
            sub="doc-ok",
            email="ok@h.in",
            full_name="Dr. Ok",
            nmc_registration_no="KMC-102",
            state_medical_council="Karnataka Medical Council",
            specialty="Medicine",
        )
        repo.apply_decision(
            target_sub="doc-ok", reviewer_sub="admin-1", decision="VERIFIED", reason="ok"
        )

        hist = SqliteChatHistoryStore(str(tmp_path / "b4_hist.db"))
        current_id: dict[str, DoctorIdentity] = {
            "user": DoctorIdentity(sub="doc-pending", email="p@h.in", groups=["VerifiedDoctor"])
        }

        mode = {"behavior": "normal"}

        class _B4Bedrock:
            def converse(self, **kwargs: Any) -> dict[str, Any]:
                if "system" not in kwargs:
                    return {
                        "output": {
                            "message": {"content": [{"text": '{"intent":"clinical_qa"}'}]}
                        }
                    }
                return {"output": {"message": {"content": [{"text": "Safe answer [c1]."}]}}}

            def converse_stream(self, **_kwargs: Any) -> dict[str, Any]:
                if mode["behavior"] == "model_error":
                    def _boom_gen() -> Any:
                        yield {"contentBlockDelta": {"delta": {"text": "First chunk."}}}
                        raise RuntimeError("bedrock_boom")

                    return {"stream": _boom_gen()}
                return {"stream": [{"contentBlockDelta": {"delta": {"text": "Safe [c1]."}}}]}

        def _fetch(_q: str, _limit: int) -> tuple[list[CitationMetadata], str]:
            if mode["behavior"] == "db_waking":
                raise KnowledgeBaseWaking()
            return [
                CitationMetadata(
                    chunk_id="c1",
                    source_id="s1",
                    source_org="openFDA",
                    title="Metformin",
                    year=2024,
                    evidence_tier=1,
                    license="Public Domain",
                    commercial_use=True,
                    text="Metformin guidance.",
                )
            ], "v1"

        class _AbortWakingOrch(ClinicalOrchestrator):
            def stream_chat(self, request: Any, **_kwargs: Any) -> Any:
                if mode["behavior"] == "unhandled_stream_error":
                    yield {"event": "token", "data": {"text": "Partial"}}
                    raise RuntimeError("unexpected_stream_crash")
                yield from super().stream_chat(
                    request,
                    wait_for_waking=bool(_kwargs.get("wait_for_waking", False)),
                    waking_max_wait_s=0.0,
                    waking_interval_s=0.0,
                    waking_sleep_fn=lambda _s: None,
                    waking_clock_fn=lambda: 999.0,
                )

        orch = _AbortWakingOrch(
            retriever=HybridRetriever(candidate_fetcher=_fetch),
            bedrock_client=_B4Bedrock(),
            enable_diagnosis_cds=False,
        )

        # Unauthenticated app (no override) -> 401 writes 0 rows
        unauth_api = create_app(Settings(), repository=repo, orchestrator=orch, history_store=hist)
        unauth_stream = create_stream_app(
            Settings(), repository=repo, orchestrator=orch, history_store=hist
        )
        r_u1 = TestClient(unauth_api).post("/clinical/chat", json={"query": "Dose"})
        assert r_u1.status_code == 401
        r_u2 = TestClient(unauth_api).post("/clinical/chat", json={"bad": 1})
        assert r_u2.status_code == 401
        assert (
            TestClient(unauth_stream)
            .post("/api/chat/stream", json={"query": "Dose"})
            .status_code
            == 401
        )
        audit_tbl = ddb.Table("docpedia-chat-dev-auth-audit")
        # 2 submit_verification + 1 apply_decision = 3 auth events; 0 new events from 401 calls
        assert audit_tbl.scan()["Count"] == 3

        api_app = create_app(Settings(), repository=repo, orchestrator=orch, history_store=hist)
        stream_app = create_stream_app(
            Settings(), repository=repo, orchestrator=orch, history_store=hist
        )
        api_app.dependency_overrides[get_current_doctor] = lambda: current_id["user"]
        stream_app.dependency_overrides[get_current_doctor] = lambda: current_id["user"]
        api_client = TestClient(api_app)
        stream_client = TestClient(stream_app)

        # 1. 403 not_verified (pending) -> CLINICAL_REQUEST_REFUSED(not_verified)
        current_id["user"] = DoctorIdentity(
            sub="doc-pending", email="p@h.in", groups=["VerifiedDoctor"]
        )
        assert api_client.get("/clinical/status").status_code == 403
        assert stream_client.post("/api/chat/stream", json={"query": "Dose"}).status_code == 403
        pending_clin = repo.list_clinical_audit_events("doc-pending")
        assert [(e.event_type, e.reason_code, e.route_code) for e in pending_clin] == [
            ("CLINICAL_REQUEST_REFUSED", "not_verified", "clinical_status"),
            ("CLINICAL_REQUEST_REFUSED", "not_verified", "chat_stream"),
        ]

        # 2. 403 group_missing -> CLINICAL_REQUEST_REFUSED(group_missing)
        current_id["user"] = DoctorIdentity(sub="doc-ok", email="ok@h.in", groups=[])
        r_gm = api_client.post("/clinical/chat", json={"query": "Dose", "stream": False})
        assert r_gm.status_code == 403

        # 3. 422 patient_context, RequestValidationError, and calculator validation -> REFUSED
        current_id["user"] = DoctorIdentity(
            sub="doc-ok", email="ok@h.in", groups=["VerifiedDoctor"]
        )
        assert (
            api_client.post(
                "/clinical/chat",
                json={"query": "[Patient context: 60y] Dose?", "stream": False},
            ).status_code
            == 422
        )
        assert (
            stream_client.post(
                "/api/chat/stream",
                json={"query": "Dose", "unexpected_extra": "SECRET"},
            ).status_code
            == 422
        )
        assert (
            api_client.post(
                "/clinical/calculators/bmi",
                json={"weight_kg": "bad", "height_cm": 170},
            ).status_code
            == 422
        )

        # 4. 503 db_waking on /clinical/chat -> CLINICAL_REQUEST_REFUSED(db_waking)
        mode["behavior"] = "db_waking"
        assert (
            api_client.post("/clinical/chat", json={"query": "Dose", "stream": False}).status_code
            == 503
        )

        # 5. Stream aborted due to waking timeout -> CLINICAL_STREAM_ABORTED(timeout)
        r_wake = stream_client.post("/api/chat/stream", json={"query": "Dose"})
        assert r_wake.status_code == 200
        assert "knowledge_base_waking" in r_wake.text

        # 6. Stream aborted due to unhandled exception -> CLINICAL_STREAM_ABORTED(model_error)
        mode["behavior"] = "unhandled_stream_error"
        with pytest.raises(RuntimeError, match="unexpected_stream_crash"):
            stream_client.post("/api/chat/stream", json={"query": "Dose"})

        # 7. Real ASGI disconnect after first chunk -> CLINICAL_STREAM_ABORTED(client_disconnect)
        mode["behavior"] = "normal"

        async def _asgi_disconnect_after_one_chunk(app: Any, path: str) -> list[bytes]:
            disconnect_ev = anyio.Event()
            req_sent = False
            chunks: list[bytes] = []
            scope = {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.1"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": path,
                "raw_path": path.encode("ascii"),
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
                "client": ("127.0.0.1", 12345),
                "server": ("testserver", 80),
            }
            payload_bytes = json.dumps({"query": "Dose", "stream": True}).encode("utf-8")

            async def receive() -> dict[str, Any]:
                nonlocal req_sent
                if not req_sent:
                    req_sent = True
                    return {"type": "http.request", "body": payload_bytes, "more_body": False}
                await disconnect_ev.wait()
                return {"type": "http.disconnect"}

            async def send(message: dict[str, Any]) -> None:
                if message["type"] == "http.response.body" and message.get("body"):
                    chunks.append(bytes(message["body"]))
                    disconnect_ev.set()
                    await anyio.sleep(0)

            await app(scope, receive, send)
            return chunks

        body_chunks = anyio.run(_asgi_disconnect_after_one_chunk, stream_app, "/api/chat/stream")
        assert len(body_chunks) == 1
        # Verify ABORTED row exists IMMEDIATELY before any gc.collect()
        assert repo.list_clinical_audit_events("doc-ok")[-1].event_type == "CLINICAL_STREAM_ABORTED"

        # 8. Normal completed stream -> CLINICAL_QUERY
        r_done = stream_client.post("/api/chat/stream", json={"query": "Dose"})
        assert r_done.status_code == 200

        ok_events = repo.list_clinical_audit_events("doc-ok")
        summary = [(e.event_type, e.reason_code, e.route_code) for e in ok_events]
        assert summary == [
            ("CLINICAL_REQUEST_REFUSED", "group_missing", "clinical_chat"),
            ("CLINICAL_REQUEST_REFUSED", "patient_context", "clinical_chat"),
            ("CLINICAL_REQUEST_REFUSED", "validation", "chat_stream"),
            ("CLINICAL_REQUEST_REFUSED", "validation", "clinical_calculator_exec"),
            ("CLINICAL_REQUEST_REFUSED", "db_waking", "clinical_chat"),
            ("CLINICAL_STREAM_ABORTED", "timeout", "chat_stream"),
            ("CLINICAL_STREAM_ABORTED", "model_error", "chat_stream"),
            ("CLINICAL_STREAM_ABORTED", "client_disconnect", "chat_stream"),
            ("CLINICAL_QUERY", None, "chat_stream"),
        ]
        # Every event_sk is unique with a random suffix and stores NO query/secret text
        assert len({e.event_sk for e in ok_events}) == len(ok_events)
        assert all("#CLINICAL#" in e.event_sk for e in ok_events)
        assert "SECRET" not in str(ok_events)
        assert "[Patient context:" not in str(ok_events)

        # 9. Conditional PutItem does not overwrite on key collision + logs audit_put_conflict
        item_collision = {
            "sub": "doc-ok",
            "event_sk": "fixed-sk#1",
            "event_type": "CLINICAL_QUERY",
            "actor_sub": "doc-ok",
            "index_version": "v1",
            "cited_chunk_ids": [],
            "honesty_flags": [],
            "latency_ms": 1,
            "created_at": "2026-12-14T00:00:00Z",
        }
        repo._put_audit_item(item_collision)
        repo._put_audit_item({**item_collision, "index_version": "TAMPERED"})
        assert "audit_put_conflict" in caplog.text
        stored_fixed = [
            it for it in audit_tbl.scan()["Items"] if it.get("event_sk") == "fixed-sk#1"
        ]
        assert len(stored_fixed) == 1 and stored_fixed[0]["index_version"] == "v1"

        # 10. Audit write failure never changes HTTP/SSE response
        def _boom_put(*_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("ddb_down")

        repo._put_audit_item = _boom_put  # type: ignore[method-assign]
        r_resilient = api_client.post("/clinical/chat", json={"query": "Dose", "stream": False})
        assert r_resilient.status_code == 200
        assert "clinical_audit_write_failed" in caplog.text


async def _run_asgi_stream_disconnect(
    app: Any,
    *,
    path: str,
    disconnect_after_chunks: int,
    release_block: threading.Event | None = None,
) -> tuple[int, list[bytes]]:
    disconnect_ev = anyio.Event()
    req_sent = False
    status_code = 0
    chunks: list[bytes] = []
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.1"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    payload_bytes = json.dumps({"query": "Dose", "stream": True}).encode("utf-8")

    async def receive() -> dict[str, Any]:
        nonlocal req_sent
        if not req_sent:
            req_sent = True
            return {"type": "http.request", "body": payload_bytes, "more_body": False}
        await disconnect_ev.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            if disconnect_after_chunks == 0:
                disconnect_ev.set()
                if release_block is not None:
                    release_block.set()
                await anyio.sleep(0)
        elif message["type"] == "http.response.body" and message.get("body"):
            chunks.append(bytes(message["body"]))
            if len(chunks) >= disconnect_after_chunks:
                disconnect_ev.set()
                if release_block is not None:
                    release_block.set()
                await anyio.sleep(0)

    await app(scope, receive, send)
    return status_code, chunks


def test_f1_asgi_disconnect_before_and_after_chunk_pre_first_token_error_and_boto_config(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    from app.history_store import SqliteChatHistoryStore
    from app.repository import DynamoDoctorAuthRepository, dynamodb_boto_config
    from app.stream_main import create_stream_app

    # 1. Verify audit DynamoDoctorAuthRepository uses the shared short boto config
    captured: dict[str, Any] = {}

    class _DummyDdbResource:
        def Table(self, name: str) -> str:
            return name

    def _fake_boto3_resource(service: str, **kwargs: Any) -> _DummyDdbResource:
        captured["service"] = service
        captured["kwargs"] = kwargs
        return _DummyDdbResource()

    import boto3

    monkeypatch.setattr(boto3, "resource", _fake_boto3_resource)
    DynamoDoctorAuthRepository(
        profiles_table_name="p",
        audit_table_name="a",
        region_name="ap-south-1",
    )
    assert captured["service"] == "dynamodb"
    cfg = captured["kwargs"]["config"]
    expected_cfg = dynamodb_boto_config()
    assert cfg.retries == expected_cfg.retries == {"max_attempts": 2}
    assert cfg.connect_timeout == expected_cfg.connect_timeout == 2
    assert cfg.read_timeout == expected_cfg.read_timeout == 3

    # 2. Real ASGI disconnect tests on BOTH /api/chat/stream and /clinical/chat SSE
    repo = SqliteDoctorAuthRepository(str(tmp_path / "f1.db"))
    hist = SqliteChatHistoryStore(str(tmp_path / "f1_hist.db"))
    repo.submit_verification(
        sub="doc-f1",
        email="f1@h.in",
        full_name="Dr. F1",
        nmc_registration_no="KMC-9001",
        state_medical_council="Karnataka Medical Council",
        specialty="Medicine",
    )
    repo.apply_decision(
        target_sub="doc-f1", reviewer_sub="admin-1", decision="VERIFIED", reason="ok"
    )

    state_ctrl: dict[str, Any] = {
        "mode": "normal",
        "gate": None,
        "gen_closed": [],
    }

    class _DisconnectOrch:
        enable_diagnosis_cds = False

        def stream_chat(self, _req: Any, **_kw: Any) -> Any:
            if state_ctrl["mode"] == "pre_token_crash":
                raise RuntimeError("pre_first_token_boom")

            def _gen() -> Any:
                try:
                    if state_ctrl["mode"] == "wait_before_first":
                        gate: threading.Event = state_ctrl["gate"]
                        gate.wait(timeout=2.0)
                    yield {"event": "citations", "data": []}
                    yield {"event": "token", "data": {"text": "First sentence."}}
                    if state_ctrl["mode"] == "wait_before_second":
                        gate2: threading.Event = state_ctrl["gate"]
                        gate2.wait(timeout=2.0)
                    yield {"event": "token", "data": {"text": "Second sentence."}}
                    yield {
                        "event": "done",
                        "data": {
                            "cited_chunk_ids": [],
                            "honesty_flags": [],
                            "latency_ms": 5,
                            "index_version": "v1",
                        },
                    }
                finally:
                    state_ctrl["gen_closed"].append(state_ctrl["mode"])

            return _gen()

    orch = _DisconnectOrch()
    api_app = create_app(Settings(), repository=repo, orchestrator=orch, history_store=hist)
    stream_app = create_stream_app(
        Settings(), repository=repo, orchestrator=orch, history_store=hist
    )
    ident = DoctorIdentity(sub="doc-f1", email="f1@h.in", groups=["VerifiedDoctor"])
    api_app.dependency_overrides[get_current_doctor] = lambda: ident
    stream_app.dependency_overrides[get_current_doctor] = lambda: ident

    # (a) Client disconnects BEFORE first chunk (never started vs waiting) on both paths
    for app_obj, path in ((stream_app, "/api/chat/stream"), (api_app, "/clinical/chat")):
        gate_before = threading.Event()
        state_ctrl["mode"] = "wait_before_first" if path == "/api/chat/stream" else "normal"
        state_ctrl["gate"] = gate_before
        before_cnt = len(repo.list_clinical_audit_events("doc-f1"))
        status_code, chunks = anyio.run(
            lambda a=app_obj, p=path, g=gate_before: _run_asgi_stream_disconnect(
                a, path=p, disconnect_after_chunks=0, release_block=g
            )
        )
        assert status_code == 200
        assert chunks == []
        events_now = repo.list_clinical_audit_events("doc-f1")
        assert len(events_now) == before_cnt + 1
        assert (events_now[-1].event_type, events_now[-1].reason_code) == (
            "CLINICAL_STREAM_ABORTED",
            "client_disconnect",
        )

    # (b) Client disconnects AFTER first chunk on both paths
    for app_obj, path in ((stream_app, "/api/chat/stream"), (api_app, "/clinical/chat")):
        gate_after = threading.Event()
        state_ctrl["mode"] = "wait_before_second"
        state_ctrl["gate"] = gate_after
        before_cnt = len(repo.list_clinical_audit_events("doc-f1"))
        status_code, chunks = anyio.run(
            lambda a=app_obj, p=path, g=gate_after: _run_asgi_stream_disconnect(
                a, path=p, disconnect_after_chunks=1, release_block=g
            )
        )
        assert status_code == 200
        assert len(chunks) >= 1
        events_now = repo.list_clinical_audit_events("doc-f1")
        assert len(events_now) == before_cnt + 1
        assert (events_now[-1].event_type, events_now[-1].reason_code) == (
            "CLINICAL_STREAM_ABORTED",
            "client_disconnect",
        )

    # (c) Pre-first-token model error in /clinical/chat SSE pre-buffer loop
    state_ctrl["mode"] = "pre_token_crash"
    before_cnt = len(repo.list_clinical_audit_events("doc-f1"))
    with pytest.raises(RuntimeError, match="pre_first_token_boom"):
        TestClient(api_app).post("/clinical/chat", json={"query": "Dose", "stream": True})
    events_now = repo.list_clinical_audit_events("doc-f1")
    assert len(events_now) == before_cnt + 1
    assert (events_now[-1].event_type, events_now[-1].reason_code, events_now[-1].route_code) == (
        "CLINICAL_STREAM_ABORTED",
        "model_error",
        "clinical_chat",
    )

    # (d) Normal completed streams write ONLY CLINICAL_QUERY (never a second row after done)
    state_ctrl["mode"] = "normal"
    for app_obj, path in ((stream_app, "/api/chat/stream"), (api_app, "/clinical/chat")):
        before_cnt = len(repo.list_clinical_audit_events("doc-f1"))
        r_ok = TestClient(app_obj).post(path, json={"query": "Dose", "stream": True})
        assert r_ok.status_code == 200
        events_now = repo.list_clinical_audit_events("doc-f1")
        assert len(events_now) == before_cnt + 1
        assert events_now[-1].event_type == "CLINICAL_QUERY"


def test_f2_detector_word_boundaries_and_allow_list_all_three_paths(tmp_path: Path) -> None:
    api_client, stream_client, _, _, classify_q, _, _ = _seed_d041_apps(tmp_path)

    must_refuse = (
        "[Ptcontext: 60y] dose?",
        "[Patientcontext: 60y]",
        "[Pt: 60y] dose?",
        "[Patient context: 60y male eGFR 25] metformin dose?",
        "Patient context: 60y male eGFR 25] metformin dose?",
        "[Pt\u3164context: 60y] dose?",
        "[patient details: 70kg] dose?",
        "<patient_context>60y</patient_context> dose?",
    )
    for bad in must_refuse:
        for client, path, stream_val in (
            (api_client, "/clinical/chat", False),
            (api_client, "/clinical/chat", True),
            (stream_client, "/api/chat/stream", True),
        ):
            r = client.post(path, json={"query": bad, "stream": stream_val})
            assert r.status_code == 422, f"Expected 422 for {bad!r} on {path}"
            assert r.json() == {"error": "patient_context_in_query"}
    assert classify_q == []

    must_allow = (
        "[Inpatient dosing: IV] vancomycin?",
        "[Outpatient setting: CKD 3] metformin dose?",
        "Dose for outpatient context: CKD?",
        "Per guideline [contextual note: adults] dose?",
        "How does patient context change dosing?",
        "What is the usual adult dose of metformin?",
        "Explain context-sensitive half-time",
        "What details matter in a drug history?",
        "Is pt/INR monitoring needed with warfarin?",
    )
    for ok_q in must_allow:
        for client, path, stream_val in (
            (api_client, "/clinical/chat", False),
            (api_client, "/clinical/chat", True),
            (stream_client, "/api/chat/stream", True),
        ):
            r_ok = client.post(path, json={"query": ok_q, "stream": stream_val})
            assert r_ok.status_code == 200, f"Expected 200 for {ok_q!r} on {path}"


def test_f3_empty_user_history_turn_returns_422_invalid_history_with_validation_audit(
    tmp_path: Path,
) -> None:
    api_client, stream_client, repo, _, classify_q, _, _ = _seed_d041_apps(tmp_path)

    for empty_turn in ("   ", "\u200b"):
        before_cnt = len(repo.list_clinical_audit_events("doc-d041-1"))
        for client, path, stream_val in (
            (api_client, "/clinical/chat", False),
            (api_client, "/clinical/chat", True),
            (stream_client, "/api/chat/stream", True),
        ):
            r = client.post(
                path,
                json={
                    "query": "Usual adult dose?",
                    "session_history": [{"role": "user", "content": empty_turn}],
                    "stream": stream_val,
                },
            )
            assert r.status_code == 422
            assert r.json() == {"error": "invalid_history"}

        new_events = repo.list_clinical_audit_events("doc-d041-1")[before_cnt:]
        assert [(e.event_type, e.reason_code) for e in new_events] == [
            ("CLINICAL_REQUEST_REFUSED", "validation"),
            ("CLINICAL_REQUEST_REFUSED", "validation"),
            ("CLINICAL_REQUEST_REFUSED", "validation"),
        ]
    assert classify_q == []


def test_f4_clinical_audit_event_rejects_unknown_reason_or_route_code(tmp_path: Path) -> None:
    import boto3
    from moto import mock_aws
    from pydantic import ValidationError

    from app.models import ClinicalAuditEvent
    from app.repository import DynamoDoctorAuthRepository

    with pytest.raises(ValidationError):
        ClinicalAuditEvent(
            sub="doc-1",
            event_sk="2026-12-14T00:00:00Z#CLINICAL#1234abcd",
            event_type="CLINICAL_REQUEST_REFUSED",
            actor_sub="doc-1",
            index_version="",
            latency_ms=0,
            reason_code="free_text_reason",  # type: ignore[arg-type]
            route_code="clinical_chat",
            created_at="2026-12-14T00:00:00Z",
        )

    with pytest.raises(ValidationError):
        ClinicalAuditEvent(
            sub="doc-1",
            event_sk="2026-12-14T00:00:00Z#CLINICAL#1234abcd",
            event_type="CLINICAL_REQUEST_REFUSED",
            actor_sub="doc-1",
            index_version="",
            latency_ms=0,
            reason_code="validation",
            route_code="/clinical/secret-route",  # type: ignore[arg-type]
            created_at="2026-12-14T00:00:00Z",
        )

    sql_repo = SqliteDoctorAuthRepository(str(tmp_path / "f4.db"))
    with pytest.raises(ValidationError):
        sql_repo.record_clinical_audit(
            sub="doc-1",
            event_type="CLINICAL_REQUEST_REFUSED",
            index_version="",
            cited_chunk_ids=[],
            honesty_flags=[],
            latency_ms=0,
            reason_code="invented_reason",  # type: ignore[arg-type]
            route_code="clinical_chat",
        )

    with mock_aws():
        ddb = boto3.resource("dynamodb", region_name="ap-south-1")
        ddb.create_table(
            TableName="docpedia-chat-dev-doctor-profiles",
            KeySchema=[{"AttributeName": "sub", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "sub", "AttributeType": "S"}],
            BillingMode="PAY_PER_REQUEST",
        )
        ddb.create_table(
            TableName="docpedia-chat-dev-auth-audit",
            KeySchema=[
                {"AttributeName": "sub", "KeyType": "HASH"},
                {"AttributeName": "event_sk", "KeyType": "RANGE"},
            ],
            AttributeDefinitions=[
                {"AttributeName": "sub", "AttributeType": "S"},
                {"AttributeName": "event_sk", "AttributeType": "S"},
            ],
            BillingMode="PAY_PER_REQUEST",
        )
        ddb_repo = DynamoDoctorAuthRepository(
            profiles_table_name="docpedia-chat-dev-doctor-profiles",
            audit_table_name="docpedia-chat-dev-auth-audit",
            region_name="ap-south-1",
            ddb_resource=ddb,
        )
        with pytest.raises(ValidationError):
            ddb_repo.record_clinical_audit(
                sub="doc-1",
                event_type="CLINICAL_STREAM_ABORTED",
                index_version="",
                cited_chunk_ids=[],
                honesty_flags=[],
                latency_ms=0,
                reason_code="client_disconnect",
                route_code="unknown_route",  # type: ignore[arg-type]
            )


def test_p0a_pt_boundary_regex_allows_medical_abbrevs_refuses_pt_context(tmp_path: Path) -> None:
    api_client, stream_client, _, _, classify_q, _, _ = _seed_d041_apps(tmp_path)

    must_refuse = (
        "[Ptcontext: 60y]",
        "[Pt: 60y]",
        "[Pt context: 60y]",
        "[Pt-context: x]",
    )
    for bad in must_refuse:
        for client, path, stream_val in (
            (api_client, "/clinical/chat", False),
            (api_client, "/clinical/chat", True),
            (stream_client, "/api/chat/stream", True),
        ):
            r = client.post(path, json={"query": bad, "stream": stream_val})
            assert r.status_code == 422, f"Expected 422 for {bad!r} on {path}"
            assert r.json() == {"error": "patient_context_in_query"}
    assert classify_q == []

    must_allow = (
        "[PTH target: CKD]",
        "[PTU vs methimazole: pregnancy]",
        "[Ptosis: causes]",
    )
    for ok_q in must_allow:
        for client, path, stream_val in (
            (api_client, "/clinical/chat", False),
            (api_client, "/clinical/chat", True),
            (stream_client, "/api/chat/stream", True),
        ):
            r_ok = client.post(path, json={"query": ok_q, "stream": stream_val})
            assert r_ok.status_code == 200, f"Expected 200 for {ok_q!r} on {path}"


def test_p0b_failing_gen_close_preserves_cancelled_error_and_records_one_aborted_row(
    tmp_path: Path,
    caplog: Any,
) -> None:
    import logging
    import time

    from app.auth import StreamAuditState, build_audited_sse_response

    caplog.set_level(logging.WARNING)
    repo = SqliteDoctorAuthRepository(str(tmp_path / "p0b.db"))
    state = StreamAuditState()

    def _failing_close_gen() -> Any:
        try:
            yield "event: token\ndata: {\"text\": \"First.\"}\n\n"
            yield "event: token\ndata: {\"text\": \"Second.\"}\n\n"
        finally:
            raise RuntimeError("close_secret_detail")

    resp = build_audited_sse_response(
        gen=_failing_close_gen(),
        state=state,
        repo=repo,
        sub="doc-p0b",
        started_ms=time.perf_counter(),
        route_code="chat_stream",
    )

    caught: dict[str, str] = {}

    async def _run_cancel_during_iteration() -> None:
        caught["expected_cls"] = anyio.get_cancelled_exc_class().__name__
        chunk_yielded = anyio.Event()

        async def _consume() -> None:
            try:
                async for _chunk in resp.body_iterator:
                    chunk_yielded.set()
                    await anyio.sleep(5)
            except BaseException as exc:
                caught["exc_type"] = type(exc).__name__
                raise

        async with anyio.create_task_group() as tg:
            tg.start_soon(_consume)
            await chunk_yielded.wait()
            tg.cancel_scope.cancel()

    anyio.run(_run_cancel_during_iteration)
    assert caught["exc_type"] == caught["expected_cls"]
    assert "stream_close_failed error=RuntimeError" in caplog.text
    assert "close_secret_detail" not in caplog.text
    events = repo.list_clinical_audit_events("doc-p0b")
    assert [(e.event_type, e.reason_code, e.route_code) for e in events] == [
        ("CLINICAL_STREAM_ABORTED", "client_disconnect", "chat_stream")
    ]


def test_d059_clinical_chat_passes_through_degraded_reason_json_and_sse(
    tmp_path: Path,
) -> None:
    repo = SqliteDoctorAuthRepository(str(tmp_path / "degraded.db"))
    sub = "doc-deg-1"
    identity = DoctorIdentity(
        sub=sub,
        email="doc@hospital.in",
        full_name="Dr. Priya Nair",
        groups=["VerifiedDoctor"],
    )
    repo.submit_verification(
        sub=sub,
        email=identity.email,
        full_name="Dr. Priya Nair",
        nmc_registration_no="KMC-99881",
        state_medical_council="Karnataka Medical Council",
        specialty="Internal Medicine",
    )
    repo.apply_decision(
        target_sub=sub,
        reviewer_sub="reviewer-1",
        decision="VERIFIED",
        reason="Verified",
    )

    class _ModelFailBedrock:
        def converse(self, **kwargs: Any) -> dict[str, Any]:
            if "system" not in kwargs:
                return {"output": {"message": {"content": [{"text": '{"intent":"drug_info"}'}]}}}
            raise RuntimeError("Bedrock throttled")

        def converse_stream(self, **_kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("Bedrock stream down")

    chunk = CitationMetadata(
        chunk_id="c_1",
        source_id="src_1",
        source_org="openFDA",
        title="Metformin",
        year=2024,
        evidence_tier=1,
        text="Max 2000 mg daily.",
    )
    orch_model_fail = ClinicalOrchestrator(
        retriever=HybridRetriever(candidate_fetcher=lambda _q, _k: ([chunk], "idx-1")),
        bedrock_client=_ModelFailBedrock(),
        enable_diagnosis_cds=False,
    )
    app = create_app(Settings(), repository=repo, orchestrator=orch_model_fail)
    app.dependency_overrides[get_current_doctor] = lambda: identity
    client = TestClient(app)

    json_resp = client.post("/clinical/chat", json={"query": "Metformin dose", "stream": False})
    assert json_resp.status_code == 200
    body = json_resp.json()
    assert body["answer"] == MODEL_UNAVAILABLE_TEXT
    assert body["fallback_used"] is True
    assert body["degraded_reason"] == "model_unavailable"

    sse_resp = client.post("/clinical/chat", json={"query": "Metformin dose", "stream": True})
    assert sse_resp.status_code == 200
    done_blocks = [
        json.loads(line.split("data:", 1)[1].strip())
        for blk in sse_resp.text.strip().split("\n\n")
        if "event: done" in blk
        for line in blk.splitlines()
        if line.startswith("data:")
    ]
    assert len(done_blocks) == 1
    assert done_blocks[0]["degraded_reason"] == "model_unavailable"
    assert done_blocks[0]["fallback_used"] is True

    def _broken_db(_q: str, _k: int) -> Any:
        raise ConnectionError("db offline")

    orch_db_fail = ClinicalOrchestrator(
        retriever=HybridRetriever(candidate_fetcher=_broken_db),
        bedrock_client=_ModelFailBedrock(),
        enable_diagnosis_cds=False,
    )
    app_db = create_app(Settings(), repository=repo, orchestrator=orch_db_fail)
    app_db.dependency_overrides[get_current_doctor] = lambda: identity
    db_resp = TestClient(app_db).post(
        "/clinical/chat", json={"query": "Metformin dose", "stream": False}
    )
    assert db_resp.status_code == 200
    assert db_resp.json()["answer"] == RETRIEVAL_UNAVAILABLE_TEXT
    assert db_resp.json()["degraded_reason"] == "retrieval_unavailable"
    assert db_resp.json()["answer_kind"] == "technical_failure"


def test_clinical_chat_answer_kind_passthrough_json_and_sse(tmp_path: Path) -> None:
    # 1) Cited answer -> "cited"
    cited_dir = tmp_path / "cited"
    cited_dir.mkdir()
    cited_client, _, _ = _seed_verified_doctor(
        cited_dir,
        verified=True,
        answer_text="Aspirin 325 mg loading [c_icmr_1].",
    )
    r_json = cited_client.post("/clinical/chat", json={"query": "Aspirin dose", "stream": False})
    assert r_json.status_code == 200
    assert r_json.json()["answer_kind"] == "cited"

    r_sse = cited_client.post("/clinical/chat", json={"query": "Aspirin dose", "stream": True})
    assert r_sse.status_code == 200
    done_cited = [
        json.loads(line.split("data:", 1)[1].strip())
        for blk in r_sse.text.strip().split("\n\n")
        if "event: done" in blk
        for line in blk.splitlines()
        if line.startswith("data:")
    ][0]
    assert done_cited["answer_kind"] == "cited"

    # 2) Uncited model output -> "no_library_source"
    nolib_dir = tmp_path / "nolib"
    nolib_dir.mkdir()
    no_lib_client, _, _ = _seed_verified_doctor(
        nolib_dir,
        verified=True,
        answer_text="General medical commentary without any citation.",
    )
    r_nolib = no_lib_client.post("/clinical/chat", json={"query": "Obscure drug", "stream": False})
    assert r_nolib.status_code == 200
    assert r_nolib.json()["answer_kind"] == "no_library_source"
    assert r_nolib.json()["cited_chunk_ids"] == []

    # 3) Guardrail block -> answer_kind is None
    r_oos = no_lib_client.post(
        "/clinical/chat",
        json={"query": "Diagnose me please", "stream": False},
    )
    assert r_oos.status_code == 200
    assert r_oos.json()["answer_kind"] is None
