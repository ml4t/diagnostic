"""Desktop handoff and explicitly selected aggregates for local report consumers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

_MARKER = "<!doctype html><!-- ml4t diagnostic run library -->"


def _revision(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _catalog(folder: Path) -> Path:
    path = folder / "index.html"
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError("Missing local report catalog")
    with path.open(encoding="utf-8") as stream:
        if stream.read(len(_MARKER)) != _MARKER:
            raise ValueError("Expected a Diagnostic catalog")
    return path


def _catalog_entries(folder: Path) -> set[str]:
    catalog = _catalog(folder).read_text(encoding="utf-8")
    return set(re.findall(r'<a href="(run-[0-9a-f]{24}\.html)">', catalog))


def _entry(path: Path, entries: set[str] | None = None) -> dict[str, Any]:
    name = path.stem
    if not re.fullmatch("run-[0-9a-f]{24}", name) or path.suffix != ".html":
        raise ValueError("Expected a local run HTML file")
    companion = path.with_suffix(".json")
    if path.is_symlink() or companion.is_symlink() or not path.is_file() or not companion.is_file():
        raise FileNotFoundError("Missing local report or its observations")
    if entries is None:
        entries = _catalog_entries(path.parent)
    if path.name not in entries:
        raise ValueError("Run is absent from the catalog")
    record = json.loads(companion.read_text(encoding="utf-8"))
    if (
        not isinstance(record, dict)
        or record.get("run_id") != name
        or record.get("html_sha256") != _revision(path)
    ):
        raise ValueError("Regenerate this report to verify its identity and revision")
    return record


def report_summary(report: str | Path, *, fields: tuple[str, ...]) -> dict[str, int | float | str]:
    """Select approved scalars from a trusted local report without exporting any labels or paths."""
    record = _entry(Path(report).expanduser())
    metrics: dict[str, Any] = {"observations": len(record["dates"])}
    if "currency" in record:
        currency = record["currency"]
        if not isinstance(currency, str) or not re.fullmatch("[A-Z]{3}", currency):
            raise ValueError("Invalid currency")
        metrics.update(currency=currency, net_pnl=record["cumulative_pnl"][-1])
    else:
        metrics.update(
            total_return=record["total_return"],
            cagr=record["cagr"],
            sharpe_ratio=record["sharpe_ratio"],
        )
    metrics["max_drawdown"] = record["max_drawdown"]
    selected: dict[str, int | float | str] = {}
    for key in fields:
        value = metrics.get(key)
        if key != "currency" or "currency" not in metrics:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Unsupported or unavailable aggregate {key}")
        selected[key] = value
    return selected


def _browser() -> list[str]:
    if sys.platform == "darwin":
        return ["/usr/bin/open", "-a", "Safari"]
    if sys.platform == "win32":
        for directory in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            folder = os.environ.get(directory)
            if not folder:
                continue
            for relative in (
                "Microsoft/Edge/Application/msedge.exe",
                "Google/Chrome/Application/chrome.exe",
                "Mozilla Firefox/firefox.exe",
            ):
                binary = Path(folder) / relative
                if binary.is_file():
                    return [str(binary)]
    elif os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        for name in ("google-chrome", "chromium", "chromium-browser", "firefox"):
            if binary := shutil.which(name):
                return [binary]
    raise OSError("No supported graphical browser found")


def open_report(report: str | Path) -> Path:
    """Request a desktop browser for a trusted report or catalog. Return the requested path."""
    path = Path(report).expanduser().absolute()
    if path.name == "index.html":
        _catalog(path.parent)
    else:
        _entry(path)
    try:
        process = subprocess.Popen(
            [*_browser(), path.as_uri()],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=sys.platform != "win32",
        )
        try:
            code = process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            # A new browser may keep running until the user closes the window.
            return path
        if code:
            raise OSError(f"Browser exited with status {code}")
    except OSError as exc:
        raise OSError(f"{exc}. Open {path} directly in a desktop browser.") from exc
    return path
