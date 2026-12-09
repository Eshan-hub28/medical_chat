"""Integration tests for SR-11 clinical endpoints, 14 calculators, SSE chat, and audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.auth import get_current_doctor
from app.config import Settings
from app.main import create_app
from app.models import DoctorIdentity
from app.repository import SqliteDoctorAuthRepository

_SERVICES_ROOT = Path(__file__).resolve().parents[2]
if str(_SERVICES_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVICES_ROOT))

from orchestrator.models import CitationMetadata  # noqa: E402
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
    assert "guideline_origin_mismatch" in flag_types
    assert "unsupported_claim" in flag_types
    assert "uncited_dose_removed" in flag_types

    audits = repo.list_clinical_audit_events(sub)
    assert len(audits) == 1
    assert set(audits[0].honesty_flags) == {
        "guideline_origin_mismatch",
        "unsupported_claim",
        "uncited_dose_removed",
    }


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

    resp = client.post("/clinical/chat", json=frontend_payload)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse_events(resp.text)
    assert events[-1][0] == "done"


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
