"""Translated ASR editor footer actions fit narrow phones."""
import json
import os

import pytest

from browser_checks import precondition_unmet
from test_asr_editor_ui import Editor, MEETING_TITLE, browser

pytestmark = pytest.mark.skipif(
    os.environ.get("SPEAKR_BROWSER_SMOKE") != "1", reason="requires a running browser fixture"
)


@pytest.mark.parametrize("language", ["ru", "en"])
@pytest.mark.parametrize("width", [360, 390])
def test_translated_editor_actions_fit_phone(browser, language, width):
    editor = Editor(browser, {"width": width, "height": 844})
    try:
        if MEETING_TITLE not in editor.ids:
            precondition_unmet("the editor fixture needs the seeded meeting recording")
        editor.page.add_init_script(
            f'localStorage.setItem("preferredLanguage", {json.dumps(language)})'
        )
        editor.open(editor.ids[MEETING_TITLE])
        editor.opened()

        actions = editor.page.locator(".asr-editor-footer__actions button:visible")
        assert actions.count() == 3
        for button in actions.all():
            bounds = button.bounding_box()
            assert bounds is not None
            assert bounds["x"] >= -1 and bounds["x"] + bounds["width"] <= width + 1, bounds
            assert bounds["y"] + bounds["height"] <= 845, bounds
        assert editor.page.locator(".asr-seg").first.is_visible()
    finally:
        editor.close()
