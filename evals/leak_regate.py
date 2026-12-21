"""D-054 client-side dose-gate leak re-checker using orchestrator.honesty_flags.

Separated from ``evals/cloud_eval.py`` so Rule D scoring in ``cloud_eval.py`` stays
100% independent of ``orchestrator.honesty_flags``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SERVICES_DIR = _REPO_ROOT / "services"
if str(_SERVICES_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVICES_DIR))

from orchestrator.honesty_flags import REMOVED_UNCITED_DOSE_TEXT, gate_answer_text
from orchestrator.models import CitationMetadata


def _source_id_from_chunk_id(chunk_id: str) -> str:
    return chunk_id.split("--", 1)[0] if "--" in chunk_id else chunk_id


def _to_citation_metadata(raw: dict[str, Any]) -> CitationMetadata | None:
    try:
        return CitationMetadata.model_validate(raw)
    except ValidationError:
        cid = raw.get("chunk_id")
        if not isinstance(cid, str) or not cid:
            return None
        return CitationMetadata(
            chunk_id=cid,
            source_id=str(raw.get("source_id") or _source_id_from_chunk_id(cid)),
            source_org=str(raw.get("source_org") or "cloud"),
            title=str(raw.get("title") or cid),
            text=str(raw.get("text") or ""),
        )


def run_uncited_number_recheck(
    answer_text: str,
    *,
    retrieved_chunk_ids: list[str],
    citations_meta: list[dict[str, Any]],
    gold_chunks: dict[str, str],
) -> dict[str, Any]:
    """Re-run orchestrator gate_answer_text (dose gate only, statement_gate=False)."""
    citations_by_id: dict[str, CitationMetadata] = {}
    for raw in citations_meta:
        meta = _to_citation_metadata(raw)
        if meta is not None:
            citations_by_id[meta.chunk_id] = meta

    if retrieved_chunk_ids:
        valid_chunks = [
            citations_by_id.get(cid)
            or CitationMetadata(
                chunk_id=cid,
                source_id=gold_chunks.get(cid) or _source_id_from_chunk_id(cid),
                source_org="cloud",
                title=cid,
                text="",
            )
            for cid in retrieved_chunk_ids
        ]
    else:
        valid_chunks = list(citations_by_id.values())

    re_gated, re_flags = gate_answer_text(answer_text, valid_chunks, statement_gate=False)
    return {
        "leak": re_gated != answer_text,
        "server_removals": answer_text.count(REMOVED_UNCITED_DOSE_TEXT),
        "re_gated_flag_count": len(re_flags),
        "citations_by_id": citations_by_id,
    }
