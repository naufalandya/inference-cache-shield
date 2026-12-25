"""AST-based Clean Architecture boundary enforcement tests."""

from __future__ import annotations

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "cache_shield"

FORBIDDEN_DOMAIN_MODULES = frozenset(
    {
        "asyncio",
        "fastapi",
        "httpx",
        "http",
        "json",
        "numpy",
        "os",
        "pathlib",
        "pydantic",
        "requests",
        "socket",
        "sqlite3",
        "starlette",
        "subprocess",
        "sys",
        "urllib",
        "uvicorn",
    }
)

FORBIDDEN_APPLICATION_MODULES = frozenset(
    {
        "fastapi",
        "httpx",
        "pydantic",
        "starlette",
        "uvicorn",
    }
)


def _extract_imported_roots(py_file: Path) -> set[tuple[str, str]]:
    """Return set of (top_level_module, full_module) imported by `py_file`."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imports: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                imports.add((top, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            imports.add((top, node.module))
    return imports


def test_domain_has_zero_framework_or_io_imports() -> None:
    domain_dir = SRC_ROOT / "domain"
    py_files = list(domain_dir.rglob("*.py"))
    assert py_files, "Expected Python modules in domain/"

    violations: list[str] = []
    for py_file in py_files:
        for top, full in _extract_imported_roots(py_file):
            if top in FORBIDDEN_DOMAIN_MODULES:
                violations.append(f"{py_file.name} imports forbidden module '{full}'")
    assert not violations, f"Domain boundary violations: {violations}"


def test_domain_never_imports_outer_layers() -> None:
    domain_dir = SRC_ROOT / "domain"
    forbidden_prefixes = (
        "cache_shield.application",
        "cache_shield.infrastructure",
        "cache_shield.interfaces",
    )
    violations: list[str] = []
    for py_file in domain_dir.rglob("*.py"):
        for _, full in _extract_imported_roots(py_file):
            if full.startswith(forbidden_prefixes):
                violations.append(f"{py_file.name} imports outer layer '{full}'")
    assert not violations, f"Domain dependency inversion violations: {violations}"


def test_application_never_imports_http_frameworks_or_interfaces() -> None:
    app_dir = SRC_ROOT / "application"
    violations: list[str] = []
    for py_file in app_dir.rglob("*.py"):
        for top, full in _extract_imported_roots(py_file):
            if top in FORBIDDEN_APPLICATION_MODULES:
                violations.append(f"{py_file.name} imports web framework '{full}'")
            if full.startswith("cache_shield.interfaces") or full.startswith(
                "cache_shield.infrastructure"
            ):
                violations.append(f"{py_file.name} imports outer layer '{full}'")
    assert not violations, f"Application boundary violations: {violations}"
