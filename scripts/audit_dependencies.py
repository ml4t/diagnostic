"""Scan every locked dependency profile and apply the shared CI audit evaluator."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

PROFILES = {
    "core": ("--no-dev",),
    "build": ("--only-group", "build"),
    "release": ("--all-extras", "--no-dev"),
    "contributor": ("--all-extras", "--dev"),
}


def export_baseline(project: Path, target: Path, sha: str) -> None:
    """Materialize only the trusted commit's dependency declarations, never its code."""
    if not re.fullmatch(r"[0-9a-f]{40}", sha) or sha == "0" * 40:
        raise ValueError("baseline must be a nonzero full commit SHA")
    kind = subprocess.check_output(["git", "cat-file", "-t", sha], cwd=project, text=True)
    if kind.strip() != "commit":
        raise ValueError("baseline SHA is not a commit")
    for name in ("pyproject.toml", "uv.lock"):
        contents = subprocess.check_output(["git", "show", f"{sha}:{name}"], cwd=project)
        (target / name).write_bytes(contents)


def scan(project: Path, output: Path, label: str, profile: str) -> int:
    """Return 0 clean, 1 findings, or 2 incomplete/failed scanner execution."""
    requirements = output / f"{label}-{profile}-requirements.txt"
    report = output / f"{label}-{profile}.json"
    log = output / f"{label}-{profile}.log"
    # A failed scanner must never be mistaken for a report from an earlier invocation.
    report.unlink(missing_ok=True)
    requirements.unlink(missing_ok=True)
    try:
        with log.open("w", encoding="utf-8") as stream:
            if profile == "build":
                with (project / "pyproject.toml").open("rb") as metadata:
                    declarations = tomllib.load(metadata)
                required = set(declarations["build-system"]["requires"])
                if not required.issubset(declarations["dependency-groups"]["build"]):
                    raise ValueError(
                        "a required build dependency is missing from the locked build group"
                    )
            exported = subprocess.run(
                [
                    "uv",
                    "export",
                    "--quiet",
                    "--frozen",
                    *PROFILES[profile],
                    "--no-emit-project",
                    "--output-file",
                    str(requirements),
                ],
                cwd=project,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
            if exported.returncode != 0:
                raise ValueError(f"locked export exited {exported.returncode}")
            # Use the current job's installed scanner and interpreter for both graphs.
            audited = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip_audit",
                    "--strict",
                    "--require-hashes",
                    "--disable-pip",
                    "--vulnerability-service",
                    "pypi",
                    "--format",
                    "json",
                    "--output",
                    str(report),
                    "-r",
                    str(requirements),
                ],
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        data = json.loads(report.read_bytes())
        dependencies = data["dependencies"]
        if not isinstance(dependencies, list) or not dependencies or data["fixes"] != []:
            raise ValueError("scanner did not emit a complete unfiltered dependency inventory")
        if any("skip_reason" in dep or not isinstance(dep["vulns"], list) for dep in dependencies):
            raise ValueError(
                "scanner skipped a dependency or emitted an invalid vulnerability list"
            )
        expected = int(any(dep["vulns"] for dep in dependencies))
        if audited.returncode != expected:
            raise ValueError(
                f"scanner exited {audited.returncode}, expected {expected} from report"
            )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"{label}/{profile}: invalid scan: {exc}", file=sys.stderr, flush=True)
        return 2
    finally:
        if log.exists():
            print(log.read_text(encoding="utf-8", errors="replace"), end="", flush=True)
    return expected


def evaluate(evaluator: Path, output: Path, profile: str) -> int:
    """Pass the untouched scanner reports to the separately versioned shared rule."""
    command = [
        sys.executable,
        str(evaluator),
        "--scope",
        f"diagnostic/{profile}",
        "--candidate",
        str(output / f"candidate-{profile}.json"),
        "--baseline",
        str(output / f"baseline-{profile}.json"),
    ]
    try:
        result = subprocess.run(
            command, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        decision = result.stdout + result.stderr
        (output / f"decision-{profile}.log").write_text(decision, encoding="utf-8")
        print(decision, end="", flush=True)
        return result.returncode if result.returncode in (0, 1, 2) else 2
    except OSError as exc:
        print(f"{profile}: evaluator execution failed: {exc}", file=sys.stderr, flush=True)
        return 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-sha", default="")
    parser.add_argument("--evaluator", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    project = Path.cwd()
    sha = args.baseline_sha
    if sha == "0" * 40:
        # An initial push has no comparison commit. Require strict clean audits instead.
        sha = ""
    results = {}
    with tempfile.TemporaryDirectory(prefix="audit-baseline-", dir=output.parent) as directory:
        baseline = Path(directory)
        baseline_ready = False
        baseline_build_group = False
        if sha:
            try:
                export_baseline(project, baseline, sha)
                with (baseline / "pyproject.toml").open("rb") as stream:
                    baseline_build_group = "build" in tomllib.load(stream).get(
                        "dependency-groups", {}
                    )
                baseline_ready = True
            except (OSError, subprocess.CalledProcessError, ValueError) as exc:
                print(f"Baseline export failed: {exc}", file=sys.stderr, flush=True)
        # The existing main did not lock a build group. Its first build audit must
        # be strict; later revisions can also retain the corresponding baseline scan.
        for profile in PROFILES:
            print(f"Auditing diagnostic/{profile}", flush=True)
            candidate_result = scan(project, output, "candidate", profile)
            baseline_result = (
                scan(baseline, output, "baseline", profile)
                if baseline_ready and (profile != "build" or baseline_build_group)
                else None
            )
            if profile == "build" and baseline_ready and not baseline_build_group:
                decision = candidate_result
                print("No locked baseline build group; requiring a clean build scan", flush=True)
            elif not sha:
                # Release and manual runs without a trusted base remain strict.
                decision = candidate_result
            elif candidate_result == 2 or baseline_result in (None, 2) or args.evaluator is None:
                decision = 2
            else:
                decision = evaluate(args.evaluator.resolve(), output, profile)
                if profile in ("core", "build"):
                    decision = max(decision, candidate_result)
            results[profile] = {
                "candidate_scan": candidate_result,
                "baseline_scan": baseline_result,
                "decision": decision,
            }
            print(f"diagnostic/{profile}: {results[profile]}", flush=True)
    (output / "summary.json").write_text(
        json.dumps({"baseline_sha": sha or None, "profiles": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    return max(result["decision"] for result in results.values())


if __name__ == "__main__":
    sys.exit(main())
