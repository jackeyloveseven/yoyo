from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from mmtrainer.cli import main
from mmtrainer.config import RunSpec
from mmtrainer.registry import build_builtin_registries
from mmtrainer.version import __version__
from tests.v2.conftest import run_spec_payload

TRAINING_CODE_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = TRAINING_CODE_ROOT / "src"


def _run_child(source: str) -> str:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(SOURCE_ROOT), env.get("PYTHONPATH", "")]).rstrip(
        os.pathsep
    )
    completed = subprocess.run(
        [sys.executable, "-c", source],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return completed.stdout.strip()


def test_core_import_does_not_load_torch() -> None:
    # pytest already imported torch, so the assertion must run in a pristine
    # interpreter: a top-level "import torch" would only be visible there.
    child = "import sys; import mmtrainer; print('torch' in sys.modules)"
    assert _run_child(child) == "False"


def test_package_version_matches_release_file() -> None:
    version_file = Path(__file__).resolve().parents[2] / "VERSION"
    assert __version__ == version_file.read_text(encoding="utf-8").strip()


def test_plan_validate_and_preflight_cli(tmp_path, capsys) -> None:
    payload = run_spec_payload()
    spec = RunSpec.model_validate(payload)
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert main(["plan", "validate", "--spec", str(path)]) == 0
    validated = json.loads(capsys.readouterr().out)
    assert validated["spec_sha256"] == spec.canonical_sha256()

    assert (
        main(
            [
                "phase",
                "run",
                "--spec",
                str(path),
                "--expected-sha256",
                spec.canonical_sha256(),
                "--phase",
                "preflight",
            ]
        )
        == 0
    )
    preflight = json.loads(capsys.readouterr().out)
    assert preflight["model"]["plugin_id"] == "firered"


def test_registry_cli_lists_bounded_plugins(capsys) -> None:
    assert main(["registry", "list"]) == 0
    payload = json.loads(capsys.readouterr().out)
    # 显式名单（评审过）：新增模型必须走 ADR，不能用同源自证的同义反复替代。
    assert tuple(payload["models"]) == (
        "firered",
        "hidream",
        "klein",
        "krea2",
        "qwen_image",
        "qwen_image_edit_2x",
        "sensenova",
    )
    assert payload["models"] == sorted(
        entry.plugin_id for entry in build_builtin_registries().models.entries()
    )


def test_user_input_errors_exit_2(tmp_path, capsys) -> None:
    """用户输入类错误必须以 exit 2 收口,不能把 traceback 甩给用户。"""
    missing = tmp_path / "missing.json"
    assert main(["plan", "validate", "--spec", str(missing)]) == 2

    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert main(["plan", "validate", "--spec", str(broken)]) == 2

    assert main(["compose", "--model", "nope", "--objective", "image_sft", "--reward", "none"]) == 2

    streams = capsys.readouterr()
    assert streams.err.count("mmtrain:") == 3
    assert "Traceback" not in streams.err
