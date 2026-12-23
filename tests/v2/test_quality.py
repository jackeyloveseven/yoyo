from __future__ import annotations

from pathlib import Path

from mmtrainer.quality import audit_source_tree
from mmtrainer.quality.audit import NON_TEST_LOC_BUDGET

# Ratchet: the budget is owned by the audit gate itself (single source), not a local
# copy — a local constant could not make the official gate fail.
LOC_BUDGET = NON_TEST_LOC_BUDGET


def test_v2_source_passes_architecture_gates() -> None:
    source = Path(__file__).resolve().parents[2] / "src" / "mmtrainer"
    report = audit_source_tree(source)
    assert report.violations == ()
    assert report.argparse_files == 1
    assert report.non_test_python_loc <= LOC_BUDGET


def _probe_tree(tmp_path: Path, body: str, *, subdir: str = "engine") -> Path:
    root = tmp_path / "mmtrainer"
    (root / subdir).mkdir(parents=True)
    (root / subdir / "bad.py").write_text(body, encoding="utf-8")
    return root


def test_audit_flags_core_top_level_torch(tmp_path: Path) -> None:
    report = audit_source_tree(_probe_tree(tmp_path, "import torch\n"))
    assert any("core-top-level-torch" in v for v in report.violations)


def test_audit_flags_forbidden_runtime_import(tmp_path: Path) -> None:
    report = audit_source_tree(_probe_tree(tmp_path, "import subprocess\n"))
    assert any("forbidden-runtime-import" in v for v in report.violations)


def test_audit_flags_broad_except(tmp_path: Path) -> None:
    body = (
        "def f():\n"
        "    try:\n"
        "        return 1\n"
        "    except Exception:\n"
        "        return 0\n"
    )
    report = audit_source_tree(_probe_tree(tmp_path, body))
    assert any("broad-except" in v for v in report.violations)
