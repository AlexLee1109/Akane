"""Remaining checks after Protected. Use the existing turn, task and owner observers."""
import json
from uuid import UUID, uuid4
from app.ai.contracts import HistoryEntry


def resume(h):
    app, log, at, direct, reason = h.app, h.log, h.at, h.direct, h.reason
    msg = 'The workshop charges $14 per student or $90 for a whole group. Six students signed up.'
    source = direct('workshop', msg)['messages'][-2]['id']
    at(24)
    reason('workshop', 'In the background, use my earlier workshop prices and attendance to calculate which option is cheaper and by how much.', context=UUID(source), switch=True)
    at(175)
    reason('cancel', 'In the background, compare nine $12 tickets with a $100 pass and tell me the savings.', cancel=True)
    direct('recovery', 'Hi again. What color do blue and yellow paint make?')
    at(222)
    direct('recovery', 'Is it the same with stage lights? One sentence.')
    at(270)
    reason('recovered', h.passes)
    at(420)
    h.memory('after_idle')
    assert not app._l2.model.ready
    # TemporaryDirectory from the pressure stop no longer exists. Restore
    # the 12 public exchanges for the restart check, with fresh local IDs.
    sid = app.select_session('art').conversation_id
    manager = app._host.automatic
    original = list(map(json.loads,(h.o.here/'Protected.jsonl').read_text().splitlines()))
    pairs = []
    for r in original:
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
    log('seeded', rows=len(before), memory=app.memories(include_evidence=True))
    for i,text in enumerate([
        'I took the painting to the frame shop today.',
        'The framer suggested a white mat. Would that suit a seascape?',
        'I chose a narrow one. The frame is staying the same.',
        'Now I need a little card to go with the painting.',
        'What would you write inside? Just one line.',
        'The lighthouse is on a real cliff near our childhood home.',
        'We used to watch the ships together from that beach.']):
        at(448+40*i)
        direct('art',text)
    at(735)
    manager.wait_idle(timeout=20)
    manifest = manager.compactor.summaries.get_segments(sid)
    log('timer',periodic=manager.periodic_status(),status=h.asdict(manager.status(sid)),
        frontier=manifest.frontier,segments=[s.candidate.text for s in manifest.segments])
    assert app.messages('art')[:24]==before and manifest.frontier>0
    direct('art','Which wood did I decide to use for the frame?')
    at(780)
    direct('fresh',h.recall,recall=True)
    at(824)
    direct('studio','What is a good way to wash a watercolor brush?')
    at(870)
    direct('studio','How should I let it dry?')
    at(918)
    direct('studio','Can you give me one silly name for a paintbrush?')
    at(965)
    direct('travel','It is raining, and I have a long train ride ahead.')
    at(1015)
    direct('travel','I brought a sketchbook along. What would you draw first?')
    at(1070)
    direct('travel','The train just crossed a river.')
    at(1110)
    direct('travel','I see a tiny red boat. That would make a nice sketch.')
    at(1160)
    direct('notes','My brother loved the painting. He wants a matching postcard.')
    for i,text in enumerate([
        'Give me one idea for the postcard.', 'What would you put on the back?',
        'Let’s keep the message short. Just five words.', 'I want to print twelve copies.',
        'How do I avoid a white border when trimming them?', 'What does bleed mean here?',
        'The print shop asked for a PDF. Why?', 'I will ask them for a proof first.',
        'We are taking a break for tea.', 'Which tea would go with ginger cookies?',
        'That sounds good.']):
        at(1195+i*29)
        direct('notes',text)
    at(1505)
    log('later_timer',periodic=manager.periodic_status(),status=h.asdict(manager.status(app._session_uuid('notes'))))
    direct('travel','What did I see on the river?')
    at(1565)
    direct('art','Who was the painting for?')
    at(1620)
    direct('return','I finished the postcards. Time to put my brushes away.')
    at(1670)
    direct('return','One last thing. How do I protect the postcards in the mail?')
    at(1720)
    direct('return','I found a stiff envelope. That should do it.')
    at(1787)
    direct('return','Thanks for keeping me company today.')
    at(1800)
    h.checks['art'] = app.messages('art')
