"""Offline browser shared by report integration checks."""

import pytest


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
