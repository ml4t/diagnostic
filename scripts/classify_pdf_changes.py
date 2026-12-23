"""Select Windows PDF qualification for changes affecting native report rendering."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path, PurePosixPath

# Rendering code, its direct consumers, browser tests, and the inputs which can
# change the actual native renderer or its qualification environment.
PDF_PREFIXES = (
    "src/ml4t/diagnostic/visualization/",
    "src/ml4t/diagnostic/reporting/",
    "tests/test_visualization/",
    ".github/qualification/",
    ".github/actions/",
)
PDF_FILES = {
    "pyproject.toml",
    "uv.lock",
    ".github/workflows/ci.yml",
    ".github/workflows/test-matrix.yml",
    ".github/workflows/python315-canary.yml",
    "src/ml4t/diagnostic/evaluation/diagnostic_plots.py",
    "src/ml4t/diagnostic/evaluation/dashboard.py",
    "scripts/classify_pdf_changes.py",
    "scripts/check_windows_pdf_lifecycle.py",
    "scripts/probe_windows_pdf_native_io.py",
}


def affects_pdf(path: str) -> bool:
    """Match actual native rendering dependencies and report entry points."""
    if path in PDF_FILES or path.startswith(PDF_PREFIXES):
        return True
    if path.startswith(("src/ml4t/diagnostic/", "tests/")):
        return any(
            word in PurePosixPath(path).stem.lower()
            for word in ("pdf", "report", "tearsheet", "browser")
        )
    return False


def changed_paths(event: str, payload: dict) -> list[str] | None:
    """Return both paths of renames, or None when the event cannot be verified."""
    try:
        if event == "pull_request":
            request = payload["pull_request"]
            base, head = request["base"]["sha"], request["head"]["sha"]
            separator = "..."
        elif event == "push":
            base, head = payload["before"], payload["after"]
            separator = ".."
        else:
            return None
        if not all(
            re.fullmatch(r"[0-9a-f]{40}", value) and value != "0" * 40 for value in (base, head)
        ):
            return None
        checkout = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        revisions = [f"{base}{separator}{head}"]
        if checkout != head:
            if event != "pull_request":
                return None
            parents = subprocess.check_output(
                ["git", "show", "-s", "--format=%P", "HEAD"], text=True
            ).split()
            if parents != [base, head]:
                return None
            revisions.append(f"{base}..{checkout}")
        # Disabling rename detection reports the deleted and added paths, so a
        # renderer moved out of a selected directory still requires its checks.
        paths = []
        for revision in revisions:
            diff = subprocess.check_output(
                ["git", "diff", "--name-only", "--no-renames", "-z", revision, "--"]
            )
            paths.extend(diff.decode("utf-8").split("\0")[:-1])
        return paths or None
    except (KeyError, TypeError, OSError, subprocess.CalledProcessError, UnicodeError):
        return None


def main() -> None:
    """Write a fail-safe native qualification decision for the CI workflow."""
    docs_only = os.environ["DOCS_ONLY"]
    if docs_only not in ("true", "false"):
        raise ValueError("missing shared docs-only classification")
    if docs_only == "true":
        required = False
    elif os.environ["FULL"] == "true":
        required = True
    else:
        try:
            payload = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes())
            paths = changed_paths(os.environ["GITHUB_EVENT_NAME"], payload)
        except (OSError, ValueError):
            paths = None
        required = paths is None or any(affects_pdf(path) for path in paths)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        print(f"pdf_required={str(required).lower()}", file=output)


if __name__ == "__main__":
    main()
