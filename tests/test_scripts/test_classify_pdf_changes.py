"""Native CI selection must follow the real changed paths, including renames."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/classify_pdf_changes.py"


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", "user.name=CI regression", "-c", "user.email=ci@example.invalid", *args],
        cwd=repo,
        text=True,
    ).strip()


def commit(repo: Path, message: str) -> str:
    git(repo, "add", "-A")
    git(repo, "commit", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def write(repo: Path, name: str, data: str) -> None:
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data, encoding="utf-8")


@pytest.mark.parametrize("event", ["push", "pull_request"])
def test_real_diff_selects_pdf_changes_and_cross_category_renames(tmp_path, event):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    pdf = "src/ml4t/diagnostic/visualization/_pdf_process.py"
    metric = "src/ml4t/diagnostic/metrics/example.py"
    write(repo, pdf, "a = 1\n")
    write(repo, metric, "b = 1\n")
    base = commit(repo, "base")
    write(repo, metric, "b = 2\n")
    unrelated = commit(repo, "unrelated metric")
    write(repo, pdf, "a = 2\n")
    rendering = commit(repo, "native renderer")
    git(repo, "mv", pdf, "src/ml4t/diagnostic/metrics/moved.py")
    moved = commit(repo, "move renderer out of visualization")
    write(repo, "uv.lock", "dependency lock\n")
    lock = commit(repo, "dependency change")

    def check(before, after, expected, *, docs_only="false", full="false", checkout=None):
        git(repo, "checkout", "--detach", checkout or after)
        payload = (
            {"before": before, "after": after}
            if event == "push"
            else {"pull_request": {"base": {"sha": before}, "head": {"sha": after}}}
        )
        event_file, output = tmp_path / "event.json", tmp_path / "output.txt"
        event_file.write_text(json.dumps(payload), encoding="utf-8")
        output.unlink(missing_ok=True)
        subprocess.run(
            [sys.executable, str(SCRIPT)],
            cwd=repo,
            env=dict(
                os.environ,
                GITHUB_EVENT_NAME=event,
                GITHUB_EVENT_PATH=str(event_file),
                GITHUB_OUTPUT=str(output),
                DOCS_ONLY=docs_only,
                FULL=full,
            ),
            check=True,
        )
        assert output.read_text(encoding="utf-8").strip() == f"pdf_required={expected}"

    check(base, unrelated, "false")
    check(unrelated, rendering, "true")
    check(rendering, moved, "true")
    check(moved, lock, "true")
    check("0" * 40, lock, "true")
    check("1" * 40, lock, "true")
    check(base, unrelated, "true", full="true")
    check(base, unrelated, "false", docs_only="true")
    check(base, unrelated, "true", checkout=lock)
    if event == "pull_request":
        # A synthetic merge can add a native change during conflict resolution,
        # even when the contributor diff touches only an unrelated metric.
        git(repo, "checkout", "--detach", base)
        git(repo, "merge", "--no-commit", "--no-ff", unrelated)
        write(repo, pdf, "a = 3\n")
        synthetic = commit(repo, "synthetic merge renderer change")
        check(base, unrelated, "true", checkout=synthetic)
