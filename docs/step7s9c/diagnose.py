"""Rebuild only the failed exchange from Tier A public originals, in a scratch profile."""
import json
from uuid import uuid4
import observe as o
from app.ai.contracts import HistoryEntry

rows = [json.loads(s) for s in (o.here/'A.jsonl').read_text().splitlines()]
inputs = [r['message'] for r in rows if r['event']=='send']
answers = [r['reply'] for r in rows if r['event']=='reply']
o.preflight()
o.observe()
try:
    o.start()
    app = o.app
    sid = app.select_session('art').conversation_id
    if o.label == 'Repro':
        for text, answer in zip(inputs[:-1], answers):
            tid = uuid4()
            app._store.append_turn(sid, HistoryEntry(tid,'user',text),HistoryEntry(tid,'assistant',answer))
    else:
        o.tts.set_enabled(False)
        for i,text in enumerate(inputs[:-1]):
            answer = o.say('art',text)
            assert answer['reply']==answers[i]
            if i in (3,4):
                proposal = dict(session_id='art', confirmed=True, text=text.split('Correction. ')[-1],
                                source_turn_id=answer['messages'][-2]['id'])
                rows = app.edit_memory(proposal=proposal, memory_id=None if i==3 else identifier)
                identifier = rows[0]['id']
    model = app._l1.model
    private = model._spoken_private_token
    def checked(token):
        reserved = private(token)
        if reserved:
            o.log('rejected_control', token=token, name=model._llm.detokenize([token], special=True).decode(errors='replace'))
        return reserved
    model._spoken_private_token = checked
    raw = model._stream
    def traced(*args, **kwargs):
        try:
            yield from raw(*args, **kwargs)
        except ValueError as error:
            o.log('native_failure', reason=str(error))
            raise
    model._stream = traced
    try:
        o.say('art',inputs[-1])
    except RuntimeError as error:
        o.log('failure', reason=str(error))
finally:
    o.app.close()
    o.memory('closed')
    o.clear()
