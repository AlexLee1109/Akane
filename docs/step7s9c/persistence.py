"""Process restart of an isolated profile. Seed public evidence from the pressure-stopped process."""
import json
import sys
from uuid import uuid4

import observe as o
from app.ai.contracts import HistoryEntry

o.preflight(foreground_only=True)
o.observe()
app = o.app
try:
    o.start()
    manager = app._host.automatic
    sid = app.select_session('art').conversation_id
    source = list(map(json.loads,(o.here/'Protected.jsonl').read_text().splitlines()))
    pairs = []
    for r in source:
        if r['event']=='send':
            key, text = r['key'], r['message']
        if r['event']=='reply' and key=='art':
            pairs.append((text,r['reply']))
        if len(pairs)==12:
            break
    assert len(pairs)==12
    for i,(text,reply) in enumerate(pairs):
        tid = uuid4()
        app._store.append_turn(sid, HistoryEntry(tid,'user',text),HistoryEntry(tid,'assistant',reply))
        if i in (3,4):
            proposal = dict(session_id='art', confirmed=True, text=text.split('Correction. ')[-1],
                            source_turn_id=str(tid))
            rows = app.edit_memory(proposal=proposal, memory_id=None if i==3 else identifier)
            identifier = rows[0]['id']
    before = app.messages('art')
    with manager._condition:
        manager._deadline = 0
        assert manager.check_periodic() == 'scheduled'
    manager.wait_idle(timeout=10)
    manifest = manager.compactor.summaries.get_segments(sid)
    assert app.messages('art')==before and manifest.frontier==4
    records = app.memories(include_evidence=True)
    assert len(records)==1 and records[0]['source']['turn_id']==before[8]['id']
    o.log('seed_checkpoint', frontier=manifest.frontier, rows=len(before), records=records)
    (o.root/'checkpoint.json').write_text(json.dumps(dict(rows=before,records=records,text=manifest.segments[0].candidate.text)))
finally:
    app.close()
    o.memory('closed')
    o.clear()

import subprocess
subprocess.run([sys.executable,o.here/'reopen.py', 'A', o.label+'Read', str(o.root)], check=True)
