"""Frozen synthetic cross-session cases. Reuse the B fitters and D receipt lifecycle."""
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from app.ai.contracts import ContextRecord, DelegationRequest, HistoryEntry, InteractionRequest, ReasoningContext
from app.ai.continuity import context, semantic
from app.ai.continuity.task_findings import recover_findings, withdraw_finding
from scripts.evaluate_step7s5b import (BackgroundLimits, ConversationHost, InteractionModel, JSONContinuityStore,
    JSONMemoryStore, MemoryApproval, NOISE, TurnCancellationOwner, _fit_automatic_finding, vocabulary)
from scripts.evaluate_step7s5d import PIPE, prepare, publish

JUNIPER = json.loads(Path(__file__).with_name('step7s5c_cases.json').read_text())['dev']['juniper']
LIMIT, OFFERS = JUNIPER['memory'], JUNIPER['earlier']
PRIOR = 'Only Ash qualifies, leaving $5.'
FEE = 'Neither qualifies. Elm costs $47 but has eight seats. Ash costs $67, $2 over.'
PUBLIC = 'Elm fails (8 seats). Ash qualifies with 10 seats, costing $74 ($60 + $7), which exceeds the $65 budget.'
CONFLICT = 'What was the Juniper workshop room result after the mandatory $7 fee? Was the earlier answer right?'
PROJECT = ('We chose violet envelopes for the Kestrel launch invitations.', 'The printer will use stock V24.')
PARA = 'What color did we pick for the Kestrel launch mailers?'
DEV = (
    ('local', 'Which deployment had lower latency?', (PIPE[1],)),
    ('exact', 'What did we decide for Kestrel launch invitations?', PROJECT),
    ('project', PARA, PROJECT),
    ('semantic', 'Which hot beverage is ideal on a cold day?', ('hot chocolate',)),
    ('approval', 'What is my Juniper workshop budget?', (LIMIT,)),
    ('recall', 'Which Juniper workshop room qualified and how much was left?', (PRIOR, LIMIT, OFFERS)),
    ('changed', 'Recheck Juniper workshop rooms with a mandatory $7 fee.', (PRIOR, LIMIT, OFFERS)),
    ('recompute', PIPE[0], (PIPE[1],)),
    ('correction', 'Correction, Kestrel launch invitations must now use green. What changed?', PROJECT),
    ('conflict', CONFLICT, (LIMIT, OFFERS, FEE, PUBLIC)),
    ('older', 'Which Kestrel launch color did we decide on?', PROJECT),
    ('pressure', 'Which Kestrel launch color did we decide on?', PROJECT),
    ('unrelated', 'How do I adjust bicycle brakes?', ()),
    ('deleted', PIPE[0], ()), ('replaced', PIPE[0], ()), ('withdrawn', PIPE[0], ()),
    ('foreign', PIPE[0], ()), ('pending', PIPE[0], ()), ('ancestor', 'Compare Moss fabric prices.', ()),
)
HELD = (
    ('garden', 'Where did we put the garden tools?', ('copper shed',)),
    ('book', 'Which silent place was best for reading?', ('north library',)),
    ('fare', 'Would a weekly pass still save money after a surcharge?', ('The weekly pass saves $3.',)),
    ('satellite', 'What was the Meridian satellite outage plan?', ('spare antenna', 'forty minutes')),
    ('distant', 'Which tugboat won the harbor comparison?', ('Blue tugboat wins.',)),
    ('casual', 'What makes a rainbow?', ()),
)


def append(store, session, user, reply):
    turn = uuid4()
    store.append_turn(session.conversation_id, HistoryEntry(turn, 'user', user), HistoryEntry(turn, 'assistant', reply))
    return turn


def juniper(store, session, *, conflict):
    turn = append(store, session, LIMIT, 'Understood.')
    memories = JSONMemoryStore(store)
    proposal = memories.propose(session.conversation_id, turn, LIMIT)
    approval = MemoryApproval(store.profile_id, proposal.memory_id, 'admit', datetime.now(timezone.utc), True)
    memories.approve(proposal, approval=approval, expected_revision=0)
    append(store, session, OFFERS, 'Elm is smaller.')
    task = JUNIPER['task'] + (' Include a mandatory $7 fee.' if conflict else '')
    context = select(store, session, task, TurnCancellationOwner().begin(uuid4()), 'L2')[1]
    publish(store, session, task, FEE if conflict else PRIOR, context, public=PUBLIC if conflict else 'Ash, with $5 left.')


def seed(store, name, query, token):
    a, b = store.create_session(), store.create_session()
    if name in ('recall', 'changed', 'approval', 'conflict'):
        juniper(store, a, conflict=name == 'conflict')
    elif name in ('project', 'exact', 'correction', 'older', 'unrelated', 'pressure', 'casual'):
        append(store, a, *PROJECT)
        if name == 'pressure':
            for text in NOISE:
                append(store, b, text, 'Logged.')
    elif name in ('garden', 'book', 'semantic', 'satellite'):
        append(store, a, *{
            'garden': ('Our garden tools moved into the copper shed.', 'Beside the path.'),
            'book': ('Where can I read books in peace?', 'Try the north library.'),
            'semantic': ('What is the best warm drink for a frosty morning?', 'I picked hot chocolate.'),
            'satellite': ('Meridian satellite outage fallback uses a spare antenna.', 'Recovery takes forty minutes.'),
        }[name])
    elif name == 'fare':
        publish(store, a, 'Compare express fares with a weekly pass.', 'The weekly pass saves $3.')
    elif name == 'distant':
        publish(store, a, 'Compare tugboat speeds in the harbor.', 'Blue tugboat wins.')
    else:
        first = publish(store, a, *PIPE, deliver=name != 'pending')
        if name == 'local':
            return a
        if name in ('deleted', 'replaced'):
            store.delete_session(a.conversation_id)
            if name == 'replaced':
                store.create_session(a.conversation_id)
        if name == 'ancestor':
            prior = prepare(store, b, PIPE[0], token).context.l3_projection.analysis
            if prior:
                publish(store, b, query, 'Moss costs $19.', ReasoningContext(analysis=prior))
                assert prepare(store, b, query, token).context.l3_projection.analysis
            b = store.create_session()
        if name in ('withdrawn', 'ancestor'):
            withdraw_finding(store, first)
        if name == 'pending':
            assert len(recover_findings(store, a, uuid4())) == 1
    if name in ('older', 'unrelated', 'casual', 'distant'):
        for i in range(10):
            newer = store.create_session()
            for j in range(4):
                append(store, newer, f'Parcel {i}/{j} arrived.', 'Stamped.')
                publish(store, newer, f'Assess parcel {i}/{j} weight.', 'Parcel mass ten kg.')
    return b


def select(store, session, query, token, role):
    assembly = prepare(store, session, query, token)
    request = InteractionRequest(session.conversation_id, token.turn_id, query, assembly.context, 'decision')
    evidence = request.context.l3_projection
    if role == 'L2':
        evidence = ConversationHost._reasoning_context(SimpleNamespace(last_context_assembly=assembly), request, token)
    return request, evidence


def measure(root, role, model, name, query, expected):
    profile, token = uuid4(), TurnCancellationOwner().begin(uuid4())
    with JSONContinuityStore(root, profile) as store:
        target = seed(store, name, query, token)
    if name == 'foreign':
        profile = uuid4()
        with JSONContinuityStore(root, profile) as other:
            target = other.create_session(target.conversation_id)
    times, costs, encode = [], [], semantic._encode

    def timed(*args):
        start = perf_counter()
        result = encode(*args)
        costs.append((perf_counter()-start)*1000)
        return result

    with JSONContinuityStore(root, profile) as store, patch.object(semantic, '_encode', timed):
        session = store.get_session(target.conversation_id)
        assert not recover_findings(store, session, uuid4())
        for i in range(6):
            start = perf_counter()
            request, evidence = select(store, session, query, token, role)
            times.append((perf_counter()-start)*1000)
            if not i:
                cold = len(costs)
        # Inspect actual candidate counts separately from the six timed reads.
        counts = {}
        if hasattr(context, 'historical_evidence'):
            read = context.historical_evidence

            def count(*args):
                past = read(*args)
                counts.update(sessions=len(past.archives), exchanges=len(past.pairs), findings=len(past.findings))
                return past

            with patch.object(context, 'historical_evidence', count), patch.object(semantic, '_encode', encode):
                prepare(store, session, query, token)
        if role == 'L1':
            prompt, _ = InteractionModel(model, decision_protocol='spoken')._assemble(request, request.context.snapshot.recent)
            assert query in prompt.text
        else:
            task = DelegationRequest(token.turn_id, session.conversation_id, token.turn_id, query,
                                     source_context=(ContextRecord(query, (request.source,)),))
            prompt, evidence = _fit_automatic_finding(model, task, BackgroundLimits(max_output_tokens=256, max_seconds=120),
                evidence, deliberate=True, bounded_reasoning=True, cancellation=token)
            assert json.loads(prompt.messages[-1].content)['task'] == query
            assert (prompt.reasoning_tokens, prompt.reasoning_seconds) == (1024, 72)
        assert prompt.max_tokens == 256 and len(prompt.tokens)+256+prompt.reasoning_tokens <= model.context_size
        flagged = ['Parcel mass', 'Stamped.']
        if name != 'local':
            flagged.append('Accepted.')
        if not expected:
            flagged.extend([*PROJECT, PIPE[1], 'Moss costs', 'historical_analysis', 'earlier_conversation'])
        return dict(name=name, role=role, **counts, required=len(expected), missing=[x for x in expected if x not in prompt.text],
            unwanted=[x for x in flagged if x in prompt.text], duplicates=[x for x in expected if prompt.text.count(x)>1],
            tokens=len(prompt.tokens), cold_ms=round(times[0], 3), warm_ms=round(median(times[1:]), 3),
            encodes=[cold, len(costs)-cold], encode_ms=round(sum(costs), 3))


if __name__ == '__main__':
    for role in ('L1', 'L2'):
        with vocabulary(role) as model:
            for split, cases in (('dev', DEV), ('held', HELD)):
                for case in cases:
                    with TemporaryDirectory() as directory:
                        print(json.dumps(dict(split=split, **measure(Path(directory).resolve(), role, model, *case))), flush=True)
