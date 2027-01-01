import sys
import os
import json
from pathlib import Path

root = Path(sys.argv.pop())
import observe as o
o.root = root
os.environ.update(HOME=str(root), AKANE_NEXT_DATA_DIR=str(root/'memory'))
o.tts._PREFERENCE = root/'.akane-tts.json'
o.app = app = o.session.Application()
o.preflight(foreground_only=True)
o.observe()
try:
    o.start()
    before = json.loads((root/'checkpoint.json').read_text())
    sid = app.select_session('art').conversation_id
    m = app._host.automatic.compactor.summaries.get_segments(sid)
    assert m.frontier == 4 and m.segments[0].candidate.text==before['text']
    assert app.messages('art')==before['rows'] and app.memories(include_evidence=True)==before['records']
    assert not app.messages('isolated') and o.tts.enabled()
    o.log('reopened',frontier=m.frontier,records=app.memories(include_evidence=True),originals=len(before['rows']))
    answer = o.say('isolated','What is my favorite lighthouse color?',recall=True)
    assert 'cobalt blue' in answer['reply'].lower()
    assert app.messages('art')==before['rows']
    o.say('art','What kind of wood did I pick for the frame?')
finally:
    app.close()
    o.memory('shutdown')
    o.clear()
