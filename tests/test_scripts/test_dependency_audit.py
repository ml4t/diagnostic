"""A failed strict scan must not be treated as a vulnerability report."""

import importlib.util
import re
from pathlib import Path

import pytest


def test_missing_lock_hashes_are_a_scanner_error(tmp_path):
    pytest.importorskip("pip_audit", reason="Scanner regression requires the developer audit tools")
    project = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "audit_dependencies", project / "scripts/audit_dependencies.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    baseline = tmp_path / "baseline"
    baseline.mkdir()
    (baseline / "pyproject.toml").write_bytes((project / "pyproject.toml").read_bytes())
    lock, removed = re.subn(
        r', hash = "sha256:[0-9a-f]+"', "", (project / "uv.lock").read_text(encoding="utf-8")
    )
    assert removed > 0
    (baseline / "uv.lock").write_text(lock, encoding="utf-8")
    output = tmp_path / "audit"
    output.mkdir()
    # Use the real frozen exporter and pip-audit with a producing lock missing all hashes.
    assert module.scan(baseline, output, "baseline", "core") == 2
    assert "does not contain a hash" in (output / "baseline-core.log").read_text(encoding="utf-8")
    assert not (output / "baseline-core.json").exists()
