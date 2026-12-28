"""Data-driven cross-workstream import boundary checker (chat vs scribe vs shared)."""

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


def _path_is_within(candidate: Path, target_dir: Path) -> bool:
    try:
        candidate.resolve().relative_to(target_dir.resolve())
        return True
    except ValueError:
        return False


def _resolve_own_package_dirs(repo_root: Path, rel_dir: str, pkg_names: list[str]) -> list[Path]:
    service_root = (repo_root / rel_dir).resolve()
    dirs: list[Path] = []
    for pkg in pkg_names:
        candidate = service_root / pkg
        dirs.append(candidate if candidate.is_dir() else service_root)
    return dirs


def _extract_dynamic_import_spec(node: ast.Call) -> tuple[str | None, str | None]:
    func = node.func
    is_dynamic = (
        (isinstance(func, ast.Name) and func.id in {"__import__", "import_module"})
        or (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and (
                (func.value.id == "importlib" and func.attr == "import_module")
                or (func.value.id == "builtins" and func.attr == "__import__")
            )
        )
    )
    if not is_dynamic:
        return None, None

    name_arg: ast.expr | None = node.args[0] if node.args else None
    if name_arg is None:
        for kw in node.keywords:
            if kw.arg == "name":
                name_arg = kw.value
                break
    if not (isinstance(name_arg, ast.Constant) and isinstance(name_arg.value, str)):
        return None, None

    pkg_arg: ast.expr | None = node.args[1] if len(node.args) >= 2 else None
    if pkg_arg is None:
        for kw in node.keywords:
            if kw.arg == "package":
                pkg_arg = kw.value
                break
    pkg_val = (
        pkg_arg.value
        if isinstance(pkg_arg, ast.Constant) and isinstance(pkg_arg.value, str)
        else None
    )
    return name_arg.value, pkg_val


def _check_py_file(
    path: Path,
    *,
    repo_root: Path,
    own_package_dirs: list[Path],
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

    def _is_in_own_package(target: Path) -> bool:
        return any(_path_is_within(target, pkg_dir) for pkg_dir in own_package_dirs)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                hit = _is_forbidden_dotted(alias.name)
                if hit:
                    violations.append(f"{rel}:{node.lineno}: forbidden import '{hit}'")
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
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
            elif node.level >= 1:
                dots = "." * node.level
                raw_spec = f"{dots}{node.module or ''}"
                if node.level - 1 >= len(path.parents):
                    violations.append(
                        f"{rel}:{node.lineno}: forbidden relative import outside package '{raw_spec}'"
                    )
                    continue
                base_dir = path.parents[node.level - 1]
                targets: list[Path] = []
                if node.module:
                    targets.append(base_dir.joinpath(*node.module.split(".")))
                elif node.names:
                    for alias in node.names:
                        if alias.name == "*":
                            targets.append(base_dir)
                        else:
                            targets.append(base_dir / alias.name.split(".")[0])
                else:
                    targets.append(base_dir)

                for target in targets:
                    if not _is_in_own_package(target):
                        violations.append(
                            f"{rel}:{node.lineno}: forbidden relative import outside package '{raw_spec}'"
                        )
                        break
        elif isinstance(node, ast.Call):
            dyn_name, dyn_pkg = _extract_dynamic_import_spec(node)
            if dyn_name is None:
                continue
            candidates = [dyn_name]
            if dyn_pkg:
                candidates.append(dyn_pkg)
            for candidate in candidates:
                cleaned = candidate.lstrip(".")
                if not cleaned:
                    continue
                hit = _is_forbidden_dotted(cleaned)
                if hit:
                    violations.append(f"{rel}:{node.lineno}: forbidden dynamic import '{candidate}'")
                    break

    return violations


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
    """Return human-readable boundary violations across Python, shared, and TS apps."""
    cfg = load_boundaries(config_path)
    chat_map: dict[str, list[str]] = dict(cfg["chat_services"])  # type: ignore[arg-type]
    scribe_map: dict[str, list[str]] = dict(cfg["scribe_services"])  # type: ignore[arg-type]
    raw_shared = cfg["shared_packages"]
    if isinstance(raw_shared, dict):
        shared_map: dict[str, list[str]] = dict(raw_shared)  # type: ignore[arg-type]
    else:
        shared_map = {}
        allowed_shared = set(raw_shared)  # type: ignore[arg-type]
    if shared_map:
        allowed_shared = {pkg for pkgs in shared_map.values() for pkg in pkgs}
    ts_apps: dict[str, str] = dict(cfg["ts_apps"])  # type: ignore[arg-type]

    chat_top_names = {pkg for pkgs in chat_map.values() for pkg in pkgs}
    chat_service_dirs = {Path(d).name for d in chat_map}
    scribe_top_names = {pkg for pkgs in scribe_map.values() for pkg in pkgs}
    scribe_service_dirs = {Path(d).name for d in scribe_map}

    violations: list[str] = []

    # 0. Verify every folder configured in boundaries.json exists
    configured_dirs = [
        *chat_map.keys(),
        *scribe_map.keys(),
        *shared_map.keys(),
        *(str(v) for v in ts_apps.values()),
    ]
    for rel_dir in configured_dirs:
        if not (repo_root / rel_dir).is_dir():
            violations.append(f"{rel_dir}: configured boundary folder does not exist")

    # 1. Scribe Python code must not import any chat service module
    for rel_dir, pkg_names in scribe_map.items():
        own_pkg_dirs = _resolve_own_package_dirs(repo_root, rel_dir, pkg_names)
        for py_file in _iter_source_files(repo_root / rel_dir, frozenset({".py"})):
            violations.extend(
                _check_py_file(
                    py_file,
                    repo_root=repo_root,
                    own_package_dirs=own_pkg_dirs,
                    forbidden_top=chat_top_names,
                    forbidden_service_dirs=chat_service_dirs,
                    allowed_shared=allowed_shared,
                )
            )

    # 2. Chat Python code must not import any scribe module
    for rel_dir, pkg_names in chat_map.items():
        own_pkg_dirs = _resolve_own_package_dirs(repo_root, rel_dir, pkg_names)
        for py_file in _iter_source_files(repo_root / rel_dir, frozenset({".py"})):
            violations.extend(
                _check_py_file(
                    py_file,
                    repo_root=repo_root,
                    own_package_dirs=own_pkg_dirs,
                    forbidden_top=scribe_top_names,
                    forbidden_service_dirs=scribe_service_dirs,
                    allowed_shared=allowed_shared,
                )
            )

    # 3. Shared packages must import NEITHER chat modules NOR docpedia_scribe
    shared_forbidden_top = chat_top_names | scribe_top_names
    shared_forbidden_dirs = chat_service_dirs | scribe_service_dirs
    for rel_dir, pkg_names in shared_map.items():
        own_pkg_dirs = _resolve_own_package_dirs(repo_root, rel_dir, pkg_names)
        for py_file in _iter_source_files(repo_root / rel_dir, frozenset({".py"})):
            violations.extend(
                _check_py_file(
                    py_file,
                    repo_root=repo_root,
                    own_package_dirs=own_pkg_dirs,
                    forbidden_top=shared_forbidden_top,
                    forbidden_service_dirs=shared_forbidden_dirs,
                    allowed_shared=allowed_shared,
                )
            )

    # 4. TypeScript CDK apps must never import across infra <-> infra-scribe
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
