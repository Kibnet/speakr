"""Translated editor actions stay on screen at phone widths."""
import os
import pytest
pytestmark=pytest.mark.skipif(os.environ.get('SPEAKR_BROWSER_SMOKE')!='1',reason='running browser fixture required')
from test_asr_editor_ui import Editor,MEETING_TITLE,browser

@pytest.mark.parametrize('language',['ru','en'])
@pytest.mark.parametrize('width',[360,390])
def test_translated_editor_actions_fit_phone(browser,language,width):
    editor=Editor(browser,{'width':width,'height':844})
    try:
        editor.page.add_init_script('localStorage.setItem("preferredLanguage",'+__import__('json').dumps(language)+')')
        editor.open(editor.ids[MEETING_TITLE]);editor.opened()
        actions=editor.page.locator('.asr-editor-footer__actions button:visible');assert actions.count()==3
        for item in actions.all():
            bounds=item.bounding_box();assert bounds and bounds['x']>=-1 and bounds['x']+bounds['width']<=width+1 and bounds['y']+bounds['height']<=845,bounds
        assert editor.page.locator('.asr-seg').first.is_visible()
    finally:editor.close()
