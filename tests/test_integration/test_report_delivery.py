"""Exercise the handoff from an inspected run to a browser or restricted summary."""

import json
import sys
from pathlib import Path

import polars as pl
import pytest

from ml4t.diagnostic import inspect_backtest
from ml4t.diagnostic.inspect import main
from ml4t.diagnostic.report_delivery import open_report, report_summary


def report(folder: Path, label: str = "Private <script>alert(1)</script>", net: int = -5):
    return inspect_backtest(
        pl.DataFrame({"session": ["2025-05-06", "2025-05-07"], "net": [net, 12]}),
        pnl_currency="USD",
        output_dir=folder,
        title=label,
    )


def test_site_projection_requires_approved_fields_and_strips_labels(tmp_path):
    path = report(tmp_path)
    result = report_summary(path, fields=("currency", "observations", "max_drawdown"))
    assert result == {"currency": "USD", "observations": 2, "max_drawdown": -5}
    for field in ("title", "source", "dates", "notes", "net", "run_id", "html_sha256"):
        with pytest.raises(ValueError, match="aggregate"):
            report_summary(path, fields=(field,))


def test_site_projection_rejects_executable_content_in_a_numeric_field(tmp_path):
    path = report(tmp_path)
    file = path.with_suffix(".json")
    data = json.loads(file.read_text())
    data["max_drawdown"] = "<script>alert(1)</script>"
    file.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="aggregate"):
        report_summary(path, fields=("max_drawdown",))


def test_deleted_report_cannot_supply_a_detail_link(tmp_path):
    path = report(tmp_path)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        report_summary(path, fields=("observations",))


def test_interrupted_catalog_publication_rejects_unlinked_files(tmp_path):
    report(tmp_path, "First")
    index = tmp_path / "index.html"
    previous = index.read_bytes()
    second = report(tmp_path, "Second")
    index.write_bytes(previous)
    with pytest.raises(ValueError, match="absent"):
        report_summary(second, fields=("observations",))


def test_swapped_companions_cannot_relabel_the_run(tmp_path):
    a = report(tmp_path, "Original")
    b = report(tmp_path, "Other", net=1)
    a.write_bytes(b.read_bytes())
    a.with_suffix(".json").write_bytes(b.with_suffix(".json").read_bytes())
    with pytest.raises(ValueError, match="identity"):
        report_summary(a, fields=("net_pnl",))


def test_interrupted_refresh_cannot_mix_report_revisions(tmp_path):
    source = tmp_path / "results.csv"
    source.write_text("session,net\n2025-05-06,-5\n2025-05-07,12\n")
    first = inspect_backtest(source, pnl_currency="USD", output_dir=tmp_path)
    old = first.read_bytes()
    source.write_text("session,net\n2025-05-06,-5\n2025-05-07,21\n")
    current = inspect_backtest(source, pnl_currency="USD", output_dir=tmp_path)
    assert current == first
    assert report_summary(current, fields=("net_pnl",)) == {"net_pnl": 16}
    current.write_bytes(old)
    with pytest.raises(ValueError, match="revision"):
        report_summary(current, fields=("net_pnl",))


@pytest.mark.native_browser
def test_index_links_resolve_after_reordering(page, tmp_path):
    older = report(tmp_path, "Earlier", net=-7)
    report(tmp_path, "Latest", net=-1)
    page.goto((tmp_path / "index.html").as_uri())
    page.get_by_role("link", name="Earlier").click()
    assert page.title() == "Earlier"
    assert page.url == older.as_uri()
    assert report_summary(older, fields=("net_pnl",)) == {"net_pnl": 5}


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux display discovery")
def test_headless_terminal_reports_recovery_path_instead_of_success(tmp_path, monkeypatch, capsys):
    path = report(tmp_path)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setenv("BROWSER", "true")
    monkeypatch.setattr(sys, "argv", ["inspect", "--open", str(path)])
    with pytest.raises(SystemExit, match="desktop browser") as exc:
        main()
    assert str(path) in str(exc.value)
    assert not capsys.readouterr().out


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux display discovery")
def test_browser_process_rejection_does_not_look_like_a_success(tmp_path, monkeypatch, capsys):
    path = report(tmp_path)
    browser = tmp_path / "google-chrome"
    browser.write_text("#!/bin/sh\nexit 1\n")
    browser.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(sys, "argv", ["inspect", "--open", str(path)])
    with pytest.raises(SystemExit, match="desktop browser"):
        main()
    assert not capsys.readouterr().out


def test_unrelated_html_cannot_be_launched_as_an_index(tmp_path):
    index = tmp_path / "index.html"
    index.write_text("<h1>Different application</h1>")
    with pytest.raises(ValueError, match="catalog"):
        open_report(index)
