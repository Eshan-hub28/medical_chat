"""Data-driven cross-workstream import boundary checker (chat vs scribe)."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
from pathlib import Path

_SKIP_DIRS = frozenset(
    {
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        "cdk.out",
        ".git",
    }
)
_TS_EXTS = frozenset({".ts", ".tsx", ".mts", ".cts", ".js", ".mjs", ".cjs"})
_TS_IMPORT_RE = re.compile(
    r"""(?:import|export)\s+(?:type\s+)?(?:[^"'`;]*?\sfrom\s+)?["']([^"']+)["']"""
    r"""|(?:import|require)\s*\(\s*["']([^"']+)["']\s*\)""",
    re.MULTILINE,
)

DEFAULT_BOUNDARIES_PATH = Path(__file__).resolve().with_name("boundaries.json")


def load_boundaries(config_path: Path = DEFAULT_BOUNDARIES_PATH) -> dict[str, object]:
    """Load workstream package and directory boundary rules from JSON."""
    return json.loads(config_path.read_text(encoding="utf-8"))


def _iter_source_files(root: Path, suffixes: frozenset[str]) -> list[Path]:
    if not root.exists():
        return []
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in _SKIP_DIRS and not d.endswith(".egg-info")
        )
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if p.suffix in suffixes:
                files.append(p)
    return files


def _check_py_file(
    path: Path,
    *,
    repo_root: Path,
    forbidden_top: set[str],
    forbidden_service_dirs: set[str],
    allowed_shared: set[str],
) -> list[str]:
    try:
        source = path.read_text(encoding="utf-8-sig")
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        rel = path.relative_to(repo_root).as_posix()
        return [f"{rel}:{exc.lineno or 1}: syntax error parsing Python file ({exc.msg})"]

    rel = path.relative_to(repo_root).as_posix()
    violations: list[str] = []

    def _is_forbidden_dotted(dotted: str) -> str | None:
        parts = dotted.split(".")
        top = parts[0]
        if top in allowed_shared:
            return None
        if top in forbidden_top:
            return dotted
        if top == "services" and len(parts) >= 2 and parts[1] in forbidden_service_dirs:
            return dotted
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                hit = _is_forbidden_dotted(alias.name)
                if hit:
                    violations.append(f"{rel}:{node.lineno}: forbidden import '{hit}'")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module == "services":
                for alias in node.names:
                    if alias.name in forbidden_service_dirs:
                        violations.append(
                            f"{rel}:{node.lineno}: forbidden import 'services.{alias.name}'"
                        )
            else:
                hit = _is_forbidden_dotted(node.module)
                if hit:
                    violations.append(f"{rel}:{node.lineno}: forbidden import '{hit}'")

    return violations


def _path_is_within(candidate: Path, target_dir: Path) -> bool:
    try:
        candidate.resolve().relative_to(target_dir.resolve())
        return True
    except ValueError:
        return False


def _check_ts_dir(
    src_dir: Path,
    *,
    repo_root: Path,
    forbidden_dir: Path,
    forbidden_dir_name: str,
) -> list[str]:
    violations: list[str] = []
    for path in _iter_source_files(src_dir, _TS_EXTS):
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(repo_root).as_posix()
        for match in _TS_IMPORT_RE.finditer(text):
            spec = match.group(1) or match.group(2)
            if not spec:
                continue
            lineno = text.count("\n", 0, match.start()) + 1
            bad = False
            if spec.startswith("."):
                resolved = (path.parent / spec).resolve()
                if _path_is_within(resolved, forbidden_dir):
                    bad = True
            elif spec == forbidden_dir_name or spec.startswith(f"{forbidden_dir_name}/"):
                bad = True
            if bad:
                violations.append(
                    f"{rel}:{lineno}: forbidden cross-workstream TS import '{spec}'"
                )
    return violations


def find_boundary_violations(
    repo_root: Path,
    *,
    config_path: Path = DEFAULT_BOUNDARIES_PATH,
) -> list[str]:
    """Return sorted human-readable boundary violations across Python and TypeScript apps."""
    cfg = load_boundaries(config_path)
    chat_map: dict[str, list[str]] = dict(cfg["chat_services"])  # type: ignore[arg-type]
    scribe_map: dict[str, list[str]] = dict(cfg["scribe_services"])  # type: ignore[arg-type]
    allowed_shared: set[str] = set(cfg["shared_packages"])  # type: ignore[arg-type]
    ts_apps: dict[str, str] = dict(cfg["ts_apps"])  # type: ignore[arg-type]

    chat_top_names = {pkg for pkgs in chat_map.values() for pkg in pkgs}
    chat_service_dirs = {Path(d).name for d in chat_map}
    scribe_top_names = {pkg for pkgs in scribe_map.values() for pkg in pkgs}
    scribe_service_dirs = {Path(d).name for d in scribe_map}

    violations: list[str] = []

    # 1. Scribe Python code must not import any chat service module
    for rel_dir in scribe_map:
        for py_file in _iter_source_files(repo_root / rel_dir, frozenset({".py"})):
            violations.extend(
                _check_py_file(
                    py_file,
                    repo_root=repo_root,
                    forbidden_top=chat_top_names,
                    forbidden_service_dirs=chat_service_dirs,
                    allowed_shared=allowed_shared,
                )
            )

    # 2. Chat Python code must not import any scribe module
    for rel_dir in chat_map:
        for py_file in _iter_source_files(repo_root / rel_dir, frozenset({".py"})):
            violations.extend(
                _check_py_file(
                    py_file,
                    repo_root=repo_root,
                    forbidden_top=scribe_top_names,
                    forbidden_service_dirs=scribe_service_dirs,
                    allowed_shared=allowed_shared,
                )
            )

    # 3. TypeScript CDK apps must never import across infra <-> infra-scribe
    chat_ts_name = str(ts_apps["chat"])
    scribe_ts_name = str(ts_apps["scribe"])
    chat_ts_dir = repo_root / chat_ts_name
    scribe_ts_dir = repo_root / scribe_ts_name

    violations.extend(
        _check_ts_dir(
            scribe_ts_dir,
            repo_root=repo_root,
            forbidden_dir=chat_ts_dir,
            forbidden_dir_name=chat_ts_name,
        )
    )
    violations.extend(
        _check_ts_dir(
            chat_ts_dir,
            repo_root=repo_root,
            forbidden_dir=scribe_ts_dir,
            forbidden_dir_name=scribe_ts_name,
        )
    )

    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Enforce chat <-> scribe import boundaries")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_BOUNDARIES_PATH,
        help="Path to boundaries.json",
    )
    args = parser.parse_args(argv)
    violations = find_boundary_violations(args.root.resolve(), config_path=args.config)
    if violations:
        for item in violations:
            print(item)
        return 1
    print("OK: zero cross-workstream import boundary violations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
