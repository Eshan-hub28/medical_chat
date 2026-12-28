"""Unit tests for tools/ci/check_boundaries.py."""

from __future__ import annotations

import sys
from pathlib import Path

_CI_DIR = Path(__file__).resolve().parents[1]
if str(_CI_DIR) not in sys.path:
    sys.path.insert(0, str(_CI_DIR))

import check_boundaries

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _seed_tree(root: Path) -> None:
    for rel in (
        "services/api/app",
        "services/orchestrator",
        "services/tools",
        "services/ingestion",
        "services/scribe/docpedia_scribe",
        "packages/shared/docpedia_shared",
        "infra/lib",
        "infra-scribe/lib",
    ):
        (root / rel).mkdir(parents=True, exist_ok=True)


def test_real_repo_passes_boundary_check() -> None:
    assert check_boundaries.find_boundary_violations(_REPO_ROOT) == []
    assert check_boundaries.main(["--root", str(_REPO_ROOT)]) == 0


def test_scribe_importing_chat_fails_with_file_line_and_name(tmp_path: Path) -> None:
    _seed_tree(tmp_path)
    (tmp_path / "services/scribe/docpedia_scribe/bad.py").write_text(
        "from orchestrator.models import CitationMetadata\n",
        encoding="utf-8",
    )
    violations = check_boundaries.find_boundary_violations(tmp_path)
    assert len(violations) == 1
    assert "services/scribe/docpedia_scribe/bad.py:1:" in violations[0]
    assert "orchestrator.models" in violations[0]
    assert check_boundaries.main(["--root", str(tmp_path)]) == 1


def test_chat_importing_scribe_fails_with_file_line_and_name(tmp_path: Path) -> None:
    _seed_tree(tmp_path)
    (tmp_path / "services/api/app/bad.py").write_text(
        "import docpedia_scribe.app\n",
        encoding="utf-8",
    )
    violations = check_boundaries.find_boundary_violations(tmp_path)
    assert len(violations) == 1
    assert "services/api/app/bad.py:1:" in violations[0]
    assert "docpedia_scribe.app" in violations[0]
    assert check_boundaries.main(["--root", str(tmp_path)]) == 1


def test_shared_package_import_allowed_from_both_workstreams(tmp_path: Path) -> None:
    _seed_tree(tmp_path)
    (tmp_path / "services/scribe/docpedia_scribe/ok.py").write_text(
        "import docpedia_shared\nfrom docpedia_shared import __version__\n",
        encoding="utf-8",
    )
    (tmp_path / "services/orchestrator/ok.py").write_text(
        "import docpedia_shared\n",
        encoding="utf-8",
    )
    assert check_boundaries.find_boundary_violations(tmp_path) == []
    assert check_boundaries.main(["--root", str(tmp_path)]) == 0


def test_forbidden_typescript_cross_workstream_imports_fail(tmp_path: Path) -> None:
    _seed_tree(tmp_path)
    (tmp_path / "infra-scribe/lib/bad.ts").write_text(
        "import { InfraStack } from '../../infra/lib/infra-stack';\n",
        encoding="utf-8",
    )
    (tmp_path / "infra/lib/bad.ts").write_text(
        "import { ScribeStack } from '../../infra-scribe/lib/scribe-stack';\n",
        encoding="utf-8",
    )
    violations = check_boundaries.find_boundary_violations(tmp_path)
    assert len(violations) == 2
    assert any("infra-scribe/lib/bad.ts:1:" in v and "../../infra/" in v for v in violations)
    assert any("infra/lib/bad.ts:1:" in v and "../../infra-scribe/" in v for v in violations)
    assert check_boundaries.main(["--root", str(tmp_path)]) == 1
