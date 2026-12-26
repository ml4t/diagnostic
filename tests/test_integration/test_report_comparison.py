"""Browser checks for comparing producer observations without common-start bias."""

from pathlib import Path

import polars as pl
import pytest

from ml4t.diagnostic import inspect_backtest

pytestmark = pytest.mark.native_browser


@pytest.fixture
def page():
    import shutil

    from choreographer.browsers.chromium import Chromium
    from playwright.sync_api import sync_playwright

    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(
            executable_path=Chromium.find_browser(skip_local=False)
            or shutil.which("chromium")
            or runtime.chromium.executable_path
        )
        view = browser.new_page(offline=True)
        errors = []
        view.on("pageerror", lambda error: errors.append(str(error)))
        yield view
        browser.close()
        assert not errors


def add(site: Path, title: str, dates, net, unit="USD", **detail):
    frame = pl.DataFrame({"session": [f"2025-01-{d:02d}" for d in dates], "net": net, **detail})
    return inspect_backtest(frame, output_dir=site, title=title, pnl_currency=unit)


def select(page, site):
    page.goto((site / "index.html").as_uri())
    for title in ("Reference", "Candidate"):
        page.get_by_role("checkbox", name="Compare " + title).check()


def test_common_dates_exclude_unmatched_loss_and_link_to_costs(page, tmp_path):
    add(tmp_path, "Reference", [2, 3, 6, 7], [900, 3, -1, 5])
    add(
        tmp_path,
        "Candidate",
        [3, 6, 7, 8],
        [-4, 5, -2, -900],
        gross=[-1, 7, -2, -898],
        positions=[2, 3, 1, 4],
        orders=[5, 8, 2, 9],
        filled_orders=[4, 7, 1, 0],
    )
    select(page, tmp_path)
    page.wait_for_function("document.querySelector('#chart').data?.length===2")
    values = page.locator("#chart").evaluate("p=>p.data.map(t=>t.y)")
    assert values == [[3, 2, 7], [-4, 1, -1]]
    assert "3 shared" in page.locator("#coverage").inner_text()
    assert page.get_by_label("Inspect session").input_value() == "2025-01-03"
    row = page.locator("#session-rows tr").last
    assert row.locator("td").all_text_contents()[:5] == ["Candidate", "-4.00", "-1.00", "3.00", "2"]
    assert row.locator("td").all_text_contents()[5:] == ["5", "4"]
    assert page.locator("#common-rows tr").first.locator("td").last.inner_text() == "1"
    assert page.locator("#dd").evaluate("p=>p.data.map(t=>t.y)") == [[0, -1, 0], [-4, 0, -2]]
    page.get_by_label("Inspect run").select_option(label="Reference")
    assert page.get_by_label("Inspect session").input_value() == "2025-01-06"
    assert row.locator("td").all_text_contents()[4:] == ["3", "8", "7"]
    page.get_by_label("Inspect run").select_option(label="Candidate")
    page.get_by_label("Compare from").fill("2025-01-06")
    page.get_by_label("Compare from").press("Tab")
    page.wait_for_function("document.querySelector('#chart').data[0].y.length===2")
    assert page.locator("#chart").evaluate("p=>p.data.map(t=>t.y)") == [[-1, 4], [5, 3]]
    assert page.get_by_label("Inspect session").input_value() == "2025-01-07"
    assert page.locator("#common-rows tr").last.locator("td").all_text_contents()[1:4] == [
        "3.00",
        "-1.00",
        "-2.00",
    ]
    page.get_by_role("button", name="Reset view").click()
    assert page.locator("#dd").evaluate("p=>p.data[1].y") == [-4, 0, -2]


@pytest.mark.parametrize(
    ("days", "unit", "message"), [([6, 7], "USD", "No shared"), ([2, 3], "CAD", "currency")]
)
def test_incompatible_evidence_never_plots_a_comparison(page, tmp_path, days, unit, message):
    add(tmp_path, "Reference", [2, 3], [3, 4])
    add(tmp_path, "Candidate", days, [-4, 5], unit)
    select(page, tmp_path)
    assert message in page.locator("#coverage").inner_text()
    assert not page.locator("#chart").is_visible()
    page.get_by_role("button", name="Reset view").click()
    assert message in page.locator("#coverage").inner_text()
    assert not page.locator("#chart").is_visible()


def test_single_run_preserves_extreme_amounts_and_links_bar_to_session(page, tmp_path):
    path = add(tmp_path, "Portfolio", range(1, 22), [-80000] + [2000] * 20)
    page.goto(path.as_uri())
    page.wait_for_selector("#daily .barlayer")
    assert "USD thousand" in page.locator("#daily .gtitle").text_content()
    assert "capped" in page.locator("#scale-note").inner_text()
    assert page.locator("#daily").evaluate("p=>p.data[0].y[0]") == -2.5
    assert page.locator("#daily").evaluate("p=>p.data[0].customdata[0]") == "-80,000.00"
    assert page.locator("#session-rows td").last.inner_text() == "-80,000.00"
    bar = page.locator("#daily .barlayer .point path").nth(4)
    bar.scroll_into_view_if_needed()
    rect = bar.bounding_box()
    page.mouse.click(rect["x"] + rect["width"] / 2, rect["y"] + rect["height"] / 2)
    assert page.get_by_label("Inspect session").input_value() == "2025-01-05"
    assert page.locator("#session-rows td").last.inner_text() == "2,000.00"
    page.get_by_label("Full scale").check()
    assert page.locator("#daily").evaluate("p=>p.data[0].y[0]") == -80
    page.evaluate("Plotly.relayout('chart',{'xaxis.range':['2025-01-02','2025-01-05']})")
    page.get_by_role("button", name="Reset view").click()
    assert page.locator("#chart").evaluate("p=>p._fullLayout.xaxis.autorange")
    assert not page.get_by_label("Full scale").is_checked()
    with page.expect_download() as download:
        page.get_by_text("Download HTML").click()
    copy = tmp_path / "detached.html"
    download.value.save_as(copy)
    page.goto(copy.as_uri())
    page.wait_for_selector("#daily .barlayer")
    assert page.locator("#session-rows tr").count() == 1
    assert not page.get_by_text("Difference vs first").is_visible()
    assert not page.get_by_text("Unmatched", exact=True).is_visible()
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.locator("#session-rows").evaluate("b=>b.scrollWidth<=b.clientWidth")


def test_return_comparison_compounds_only_the_shared_window(page, tmp_path):
    import pandas as pd

    for title, days, values in [
        ("Reference", [1, 2, 3], [0.9, 0.1, -0.2]),
        ("Candidate", [2, 3, 6], [-0.1, 0.2, -0.9]),
    ]:
        dates = pd.to_datetime([f"2025-01-{day:02d}" for day in days])
        inspect_backtest(pd.Series(values, index=dates), title=title, output_dir=tmp_path)
    select(page, tmp_path)
    assert page.locator("#common-rows tr").first.locator("td").all_text_contents()[1:] == [
        "-12.00%",
        "–",
        "-20.00%",
        "1",
    ]
    assert page.locator("#common-rows tr").last.locator("td").all_text_contents()[1:] == [
        "8.00%",
        "20.00%",
        "-10.00%",
        "1",
    ]
    page.reload()
    assert page.locator("#common-rows tr").last.locator("td").first.inner_text() == "Candidate"


def test_order_counts_cannot_claim_more_filled_orders_than_submitted(tmp_path):
    with pytest.raises(ValueError, match="filled_orders"):
        add(tmp_path, "Portfolio", [2, 3], [1, 2], orders=[2, 0], filled_orders=[1, 1])
