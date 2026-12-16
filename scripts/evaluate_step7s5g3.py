"""Synthetic retrieval probes. Run with dev or held in separate processes, no weights."""
import argparse
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from app.ai.memory import context, retrieval as semantic
from app.ai.memory.retrieval import subject_terms
from scripts import evaluate_step7s5b as b, evaluate_step7s5d as d, evaluate_step7s5f as f


# Name, source kind, current request, fixture, required and forbidden literal spans.
# Dialogue pairs have original speakers. Only memory is approved. Findings must be unverified.
DEV = [
    ('exact', 'cross', 'Our Marlin route starts at the west pier.',
     [('Our Marlin route starts at the west pier.', 'Meet near buoy 41.')], ['buoy 41'], []),
    ('repeat', 'cross', 'Remind me about the Wren exhibition details.',
     [('Wren exhibition opens Saturday.', 'Understood.'), ('Wren exhibition costs $14.', 'Understood.')],
     ['Saturday', '$14'], []),
    ('older', 'older', 'Where are the Topaz spare keys?',
     [('Topaz spare keys are in the brass box.', 'By the garden.')], ['brass box'], ['Bridge log']),
    ('pressure', 'pressure', 'What is the Lynx cargo limit?',
     [('Lynx cargo limit is 48 kg.', 'Approved by the driver.')], ['48 kg'], []),
    ('replace', 'supersede', 'What is the Heron lamp wattage?',
     ['Heron lamp wattage is 45 watts.', 'Correction to 62 watts.'], ['62 watts'], ['45 watts']),
    ('mixed', 'mixed', 'What is the Lyra cabin paint and Lyra cabin code?',
     ['Lyra cabin paint is lilac.', 'Lyra cabin code is Z43.', 'Lyra cabin paint is now umber.'],
     ['Z43', 'umber'], []),
    ('correct', 'cross', 'Correction, now 29. What did the Cove hall seating estimate assume?',
     [('Cove hall seating estimate used 20.', 'Cove would fit 20 people.')], ['used 20', 'fit 20'], []),
    ('approved', 'memory', 'What is my Lagoon supplies limit?', ['Lagoon supplies limit is 80 euros.'],
     ['80 euros'], []),
    ('semantic', 'cross', 'Where can I find a peaceful spot to study?',
     [('Which quiet place is best for studying?', 'Choose the attic alcove.')], ['attic alcove'], []),
    ('local', 'local', 'What did we conclude about River ticket fees?',
     [('Compare River ticket fees for adults.', 'East saves $13.')], ['East saves $13'], []),
    ('earlier', 'analysis', 'What is the Cairn bakery break-even point?',
     [('Determine Cairn bakery break-even volume.', 'Needs 73 loaves.')], ['73 loaves'], []),
    ('assumptions', 'analysis', 'What did the Atlas server plan cost with annual billing?',
     [('Estimate Atlas server plan with annual billing.', 'Annual total is $710.'),
      ('Estimate Atlas server plan with weekly billing.', 'Weekly total is $16.')], ['$710'], ['$16']),
    ('offline-exact', 'offline', 'What is the Rose cutting length?',
     [('Rose cutting length should be 16 cm.', 'In spring.')], ['16 cm'], []),
    ('offline-weak', 'offline', 'How can I fix my automobile?',
     [('Can you repair a broken car?', 'Try the Rivet garage.')], [], ['Rivet garage']),
    ('ambiguous', 'analysis', 'Which hot beverage is best on a frosty day?',
     [('What warm drink works in cold weather?', 'Try cocoa.'), ('What warm drink works in chilly weather?', 'Try tea.')],
     [], ['Try cocoa', 'Try tea']),
    ('removed', 'deleted', 'How much did Alder rent cost?',
     [('Compare Alder rent options.', 'North costs $597.')], [], ['$597']),
    ('withdraw', 'withdraw', 'Which crane lift is cheapest?',
     [('Compare crane lift prices.', 'Dock saves $15.')], [], ['Dock saves']),
    ('unrelated', 'older', 'How do clouds form?',
     [('Topaz spare keys are in the brass box.', 'On the oak desk.')], [], ['brass box', 'Bridge log']),
    ('dialogue', 'dialogue', 'How much water for the Junco garden?',
     ['Junco garden needs twelve liters.', 'A movie night.'], ['twelve liters'], []),
    ('compact', 'compact', 'Which Harbor trailer size did we select?',
     ['Harbor trailer size is 24 feet.', 'Rainy week.', 'Time for a break.'], ['24 feet'], []),
    ('semantic-task', 'analysis', 'Which rail journey takes less time?',
     [('Compare the duration of two train trips.', 'Red wins by 27 minutes.')], ['27 minutes'], []),
    ('offline-unrelated', 'analysis', 'Why do cats purr?',
     [('Choose a picnic basket.', 'Bring the woven one.')], [], ['woven one']),
]
HELD = [
    ('distant', 'older', 'What was the Glacier sample temperature?',
     [('Glacier sample temperature was minus nine.', 'Taken at noon.')], ['minus nine'], ['Bridge log']),
    ('partners', 'cross', 'Who is helping with the Finch festival?',
     [('Finch festival lights by Alia.', 'Recorded.'), ('Finch festival stage by Kofi.', 'Recorded.')],
     ['Alia', 'Kofi'], []),
    ('changed', 'supersede', 'What is the Jasper lesson duration?',
     ['Jasper lesson duration is 15 minutes.', 'It changed to 32 minutes.'], ['32 minutes'], ['15 minutes']),
    ('recall', 'analysis', 'What was the Falcon kite expense?',
     [('Check the Falcon kite expense.', 'The total is 36 credits.')], ['36 credits'], []),
    ('quiet', 'cross', 'Where can I borrow novels to read?',
     [('Where can I check out books?', 'Maple library.')], ['Maple library'], []),
    ('new-rule', 'cross', 'The cutoff is now Friday. What was the Daisy audition deadline?',
     [('Daisy audition deadline was Sunday.', 'Submit by then.')], ['Sunday'], []),
    ('invalid', 'withdraw', 'Recall the Chalk mine distance.',
     [('Measure Chalk mine distance.', 'The shaft runs 840 meters.')], [], ['840 meters']),
    ('gone', 'deleted', 'Recall the Pearl river span.',
     [('Compare Pearl river spans.', 'North spans 510 meters.')], [], ['510 meters']),
    ('irrelevant', 'analysis', 'Why do leaves turn red?',
     [('Compare sailboat prices.', 'Spruce costs $98.')], [], ['$98']),
    ('nearby', 'dialogue', 'What size was the cobalt shelf?',
     ['The cobalt shelf fits 33 books.'], ['33 books'], []),
]


def controls():
    _, pair, query = next(row for row in d.HELD if row[0] == 'crates')
    yield 'crates', 'local', query, [pair], [pair[1]], []
    for name, q in [('old-error', 'What was our studio savings conclusion, and was it right? Just use the figures above.'),
                    ('old-rates', 'What did we conclude about the studio rates of $38 and $18? Was that right? Just reply here.')]:
        yield name, 'local', q, [('Compare the studio rates of $38 and $18. How much cheaper is the second?',
                                  'The second studio saves $22.')], ['The second studio saves $22.'], []
    yield 'conflict', 'conflict', f.CONFLICT, [], [f.FEE, f.PUBLIC, f.LIMIT, f.OFFERS,
        f.JUNIPER['task']+' Include a mandatory $7 fee.'], []


def seed(store, name, kind, data, token):
    if kind in ('memory', 'supersede', 'dialogue', 'compact'):
        quotes = kind in ('memory', 'supersede')
        case = b.Case(name, '', quotes=data if quotes else (), history=() if quotes else data,
                      operation=kind, compact=int(kind == 'compact'))
        return b.seed(store, case, token)
    target = store.create_session()
    source = target if kind in ('local', 'mixed') else store.create_session()
    if kind == 'conflict':
        f.juniper(store, source, conflict=True)
    elif kind == 'mixed':
        memories = b.JSONMemoryStore(store)
        old, other, new = data
        for i, (text, quote) in enumerate(((old+' '+other, old), (new, new))):
            turn = f.append(store, source, text, 'Noted.')
            proposal = memories.propose(source.conversation_id, turn, quote)
            approval = b.MemoryApproval(store.profile_id, proposal.memory_id, 'supersede' if i else 'admit',
                                        datetime.now(timezone.utc), True)
            if i:
                memories.supersede(record.memory_id, proposal, approval=approval, expected_revision=i)
            else:
                record = memories.approve(proposal, approval=approval, expected_revision=i)
    elif kind in ('analysis', 'local', 'withdraw', 'deleted'):
        for task, answer in data:
            job = d.publish(store, source, task, answer)
        if name == 'crates':
            for text in ('Winter rain.', 'New guitar.', 'Lunch break.'):
                f.append(store, source, text, 'Okay.')
        if kind == 'withdraw':
            f.withdraw_finding(store, job)
        if kind == 'deleted':
            store.delete_session(source.conversation_id)
    else:
        for pair in data:
            f.append(store, source, *pair)
        if kind == 'older':
            for i in range(12):
                sibling = store.create_session()
                for j in range(3):
                    f.append(store, sibling, f'Bridge log {i}/{j}.', 'Archived.')
        if kind == 'pressure':
            for text in b.NOISE:
                f.append(store, target, text, 'Noted.')
    return store.get_session(target.conversation_id)


def measure(store, role, model, case):
    name, kind, query, data, required, forbidden = case
    token = b.TurnCancellationOwner().begin(uuid4())
    session = seed(store, name, kind, data, token)
    lengths, costs, locks, searches, times = {}, [], [], [], []
    encode, locked, match = semantic._encode, store._locked, semantic.SemanticRecall.match
    read = context.historical_evidence

    def observe(*args):
        past = read(*args)
        lengths.update(sessions=len(past.archives), pairs=len(past.pairs), findings=len(past.findings))
        return past

    @contextmanager
    def timed_lock(*args, **kwargs):
        with locked(*args, **kwargs):
            start = perf_counter()
            yield
            locks.append(round((perf_counter()-start)*1000, 3))

    def timed(*args):
        start = perf_counter()
        result = encode(*args)
        costs.append((perf_counter()-start)*1000)
        return result

    def audit(self, query, records, cancellation, **kwargs):
        evidence = {}
        result = match(self, query, records, cancellation, evidence=evidence)
        if not times and records:
            searches.append([len(records), evidence['outcome'],
                             [round(r['cosine'], 5) for r in evidence.get('scores', ())]])
        return result

    with (patch.object(store, '_locked', timed_lock), patch.object(semantic, '_encode', timed),
          patch.object(semantic.SemanticRecall, 'match', audit), patch.object(context, 'historical_evidence', observe),
          patch.object(semantic, '_encoder', return_value=None) if kind == 'offline' else nullcontext()):
        for _ in range(3):
            start = perf_counter()
            request, evidence = f.select(store, session, query, token, role)
            times.append(round((perf_counter()-start)*1000, 3))
    if role == 'L1':
        engine = b.InteractionModel(model, decision_protocol='spoken')
        prompt, _ = engine._assemble(request, request.context.snapshot.recent)
        selected = [r.text for r in request.context.snapshot.recent] + [m.quote for m in evidence.memories]
        selected.extend(s.text for s in evidence.segments if s.text)
    else:
        task = b.DelegationRequest(token.turn_id, session.conversation_id, token.turn_id, query,
                                   source_context=(b.ContextRecord(query, (request.source,)),))
        selected = [r.text for r in evidence.recent] + [m.record.text for m in evidence.memories]
        prompt, fitted = b._fit_automatic_finding(model, task, b.BackgroundLimits(max_output_tokens=256, max_seconds=120),
            evidence, deliberate=True, bounded_reasoning=True, cancellation=token)
        assert json.loads(prompt.messages[-1].content)['task'] == query and prompt.reasoning_tokens == 1024
    assert query in prompt.text and len(prompt.tokens)+prompt.reasoning_tokens+256 <= model.context_size
    assert prompt.max_tokens == 256
    selected.extend(r.text for r in evidence.history)
    if evidence.analysis:
        selected.extend((evidence.analysis.task, evidence.analysis.finding.text))
        assert evidence.analysis.source.owner == 'l2'
        if evidence.analysis.finding.text in prompt.text:
            assert 'unverified model analysis' in prompt.text
    if kind in ('cross', 'older', 'pressure', 'offline') and required and not evidence.history:
        assert all(s not in prompt.text for s in required)
    if evidence.history:
        assert all(r.sources[0].uri.startswith('urn:akane:history:') for r in evidence.history)
    if kind == 'mixed':
        assert 'lilac' not in str([m.quote if role == 'L1' else m.record.text for m in evidence.memories])
    blocked = forbidden + (['historical_analysis', 'earlier_conversations'] if not required else [])
    result = dict(name=name, role=role, required=len(required), **lengths, searches=searches,
        selected=sum(any(s in text for text in selected) for s in required),
        missing=[s for s in required if s not in prompt.text], unwanted=[s for s in blocked if s in prompt.text],
        duplicates=[s for s in required if prompt.text.count(s)>1], tokens=len(prompt.tokens),
        cold=times[0], warm=median(times[1:]), lock=locks, encodes=len(costs), encode_ms=round(sum(costs),3))
    if name in ('repeat', 'partners', 'mixed'):
        result['counts'] = {s: prompt.text.count(s) for s in ('Understood.', 'Recorded.', 'lilac', 'umber')}
    if name in ('semantic-task', 'crates', 'old-error', 'old-rates', 'ambiguous'):
        result['terms'] = sorted(subject_terms(query))
        result['hits'] = [sorted(subject_terms(query) & subject_terms(' '.join(pair))) for pair in data]
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('dev', 'held'))
    split = parser.parse_args().split
    assert semantic._encoder() is not None
    for role in ('L1', 'L2'):
        with b.vocabulary(role) as model:
            for case in (HELD if split == 'held' else [*controls(), *DEV]):
                with TemporaryDirectory() as root, b.JSONContinuityStore(Path(root).resolve(), uuid4()) as store:
                    print(json.dumps(measure(store, role, model, case)), flush=True)
