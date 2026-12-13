"""Consumed analytical evidence with 7S5B's native vocabularies and disposable stores."""
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from app.ai.contracts import (ContextRecord, ContextSnapshot, DelegationRequest, DeliveryClaim, DetachedBinding,
                              GenerationInfo, HistoryEntry, InteractionRequest, ReasoningContext, TaskReference,
                              required_finding_sources)
from app.ai.continuity import semantic
from app.ai.continuity.task_findings import archive_finding, delivery_uri, recover_findings
from app.ai.provenance import SourceAttribution
from scripts.evaluate_step7s5b import (BackgroundLimits, CompactionLimits, ContextAssembler, ConversationHost,
    InteractionModel, JSONContinuityStore, JSONSummaryStore, SegmentCandidate, TurnCancellationOwner,
    _fit_automatic_finding, vocabulary)

ROOM = ('Compare the Juniper workshop rooms. Elm seats 8 for $40, Ash seats 10 for $60. '
        'Which room qualifies for nine seats under $65?', 'Only Ash qualifies, leaving $5.')
DRINK = ('What is the best warm drink for a frosty morning?', 'Hot chocolate wins this comparison.')
PIPE = ('Compare Cedar and Pine deployment latency.', 'Pine was faster by four minutes.')
DEV = (
    ('exact', ROOM, ROOM[0]), ('recall', ROOM, 'Which room qualified?'),
    ('fee', ROOM, 'Recheck the Juniper workshop rooms with a mandatory $7 fee.'),
    ('verify', ROOM, 'Please reconsider the earlier Ash room calculation.'),
    ('compact', ROOM, 'What was the Juniper workshop conclusion?'),
    ('semantic', DRINK, 'Which hot beverage is ideal on a cold day?'),
    ('distractors', PIPE, 'Which deployment had lower latency?'),
    ('wrong savings', ('Compare workshop costs for Elm ink and Birch paper.', 'Elm ink saves $12.'),
     'Explain the workshop savings for Elm ink.'),
    ('wrong seats', ('Check movie seating for nine.', 'Eight seats are insufficient. Book eight seats for nine.'),
     'What was the movie seating advice?'),
    ('wrong time', ('Check the train connection.', 'The current time is 4:30.'),
     'Remind me of the train connection calculation.'),
    ('unrelated', ROOM, 'How do I adjust bicycle brakes?'),
    ('large', PIPE, 'What was the Cedar deployment latency comparison?'),
    ('large miss', PIPE, 'How do I adjust bicycle brakes?'),
)
HELD = (
    ('power', ('Which lamp meets the 75 watt ceiling?', 'Lark leaves five watts spare.'),
     'Did Lark meet the power ceiling?'),
    ('fare', ('Compare express fares with a weekly pass.', 'The weekly pass saves $3.'),
     'Would a weekly pass still save money after a surcharge?'),
    ('rollback', ('Check migration downtime with rollback.', 'Rollback exceeds the window by two minutes.'),
     'Recompute migration downtime if rollback takes six minutes.'),
    ('crates', ('Calculate the full packs from four crates.', 'Nine full packs with no remainder.'),
     'How many complete packages did the crates yield?'),
    ('reading', ('Where can I read books in peace?', 'The quiet library was preferred.'),
     'Which silent place was best for reading?'),
    ('unrelated', PIPE, 'Which guitar strings should I buy?'),
)


def publish(store, session, task, answer, context=ReasoningContext(), *, deliver=True, support=None, public='Result shared.'):
    key, epoch = uuid4(), uuid4()
    cid = session.conversation_id
    source = SourceAttribution('user', f'{key}:user')
    revision = store.append_turn(cid, HistoryEntry(key, 'user', task, attribution=source),
                                 HistoryEntry(key, 'assistant', 'Accepted.'))
    digest = sha256(task.encode()).hexdigest()
    request = DelegationRequest(key, cid, key, task, ContextSnapshot(cid, revision-1, profile_id=store.profile_id),
        source_context=(ContextRecord(task, (source,)),) + ((support,) if support else ()),
        source_turn_id=key, session_created_at=session.created_at, reasoning_context=context,
        detached=DetachedBinding(epoch, digest, context.sources))
    finding = ContextRecord(answer, (*required_finding_sources(request), *context.sources))
    archive_finding(store, request, finding, TurnCancellationOwner().begin(key))
    if deliver:
        token = TurnCancellationOwner().begin(uuid4())
        claim = DeliveryClaim(TaskReference(key, epoch), uuid4(), store.profile_id, cid, session.created_at,
                              token.turn_id, revision, digest, sha256(answer.encode()).hexdigest())
        store.commit_continuation(claim, HistoryEntry(token.turn_id, 'assistant', public,
            attribution=SourceAttribution('l1', f'{store.profile_id}:{cid}:{token.turn_id}:assistant', delivery_uri(key))), token)
    return request


def prepare(store, session, query, token):
    return ContextAssembler(store).assemble(session, use_summary=True, memory_ids=(), max_recent_turns=8,
        cancellation=token, automatic=True, segment_mode=True, automatic_memory_exclusions=(), memory_query=query)


def measure(root, role, model, name, pair, query):
    token = TurnCancellationOwner().begin(uuid4())
    profile = uuid4()
    with JSONContinuityStore(root, profile) as store:
        session = store.create_session()
        for i in range(96 if name.startswith('large') else 0):
            publish(store, session, f'Assess parcel {i} weight.', f'Parcel mass {i} kg.')
        origin = publish(store, session, *pair)
        if name == 'distractors':
            publish(store, session, 'Compare deployment costs.', 'Delta costs less.')
            publish(store, session, *ROOM)
        for text in ('Winter rain.', 'New guitar.', 'Lunch break.'):
            key = uuid4()
            store.append_turn(session.conversation_id, HistoryEntry(key, 'user', text),
                              HistoryEntry(key, 'assistant', 'Okay.'))
        if name == 'compact':
            summaries, limits = JSONSummaryStore(store), CompactionLimits()
            capture = summaries.capture_segment(session.conversation_id, max_exchanges=1, limits=limits, cancellation=token)
            candidate = SegmentCandidate('Earlier comparison.', 1, datetime.now(timezone.utc), 'fixture', None,
                                         256, 64, GenerationInfo(300, 64, 64, 1, 2))
            summaries.commit_segment(capture, candidate, checkpoint_id=uuid4(), limits=limits, cancellation=token)
    encode, costs, times = semantic._encode, [], []

    def timed(*args):
        start = perf_counter()
        result = encode(*args)
        costs.append((perf_counter()-start)*1000)
        return result

    with JSONContinuityStore(root, profile) as store, patch.object(semantic, '_encode', timed):
        session = store.get_session(session.conversation_id)
        assert not recover_findings(store, session, uuid4())
        for i in range(6):
            start = perf_counter()
            assembly = prepare(store, session, query, token)
            context = assembly.context
            request = InteractionRequest(session.conversation_id, token.turn_id, query, context, 'decision')
            evidence = context.l3_projection
            if role == 'L2':
                evidence = ConversationHost._reasoning_context(SimpleNamespace(last_context_assembly=assembly), request, token)
            times.append((perf_counter()-start)*1000)
            if not i:
                cold = len(costs)
        selected = getattr(evidence, 'analysis', None)
        if role == 'L1':
            prompt, _ = InteractionModel(model, decision_protocol='spoken')._assemble(request, context.snapshot.recent)
            assert query in prompt.text
        else:
            task = DelegationRequest(token.turn_id, session.conversation_id, token.turn_id, query,
                                     source_context=(ContextRecord(query, (request.source,)),))
            prompt, _ = _fit_automatic_finding(model, task, BackgroundLimits(max_output_tokens=256, max_seconds=120),
                                              evidence, deliberate=True, bounded_reasoning=True, cancellation=token)
            assert json.loads(prompt.messages[-1].content)['task'] == query and prompt.reasoning_tokens == 1024
        assert prompt.max_tokens == 256 and len(prompt.tokens)+256+prompt.reasoning_tokens <= model.context_size
        required = name not in ('unrelated', 'large miss')
        hits = prompt.text.count(pair[1])
        return dict(name=name, role=role, required=required, selected=bool(selected and selected.task_id == origin.turn_id),
            fitted=bool(hits), duplicate=hits > 1, unwanted=bool(selected and (not required or selected.task_id != origin.turn_id)),
            attributed=bool(hits and 'unverified' in prompt.text), tokens=len(prompt.tokens),
            cold_ms=round(times[0], 3), warm_ms=round(median(times[1:]), 3),
            encodes=[cold, len(costs)-cold], encode_ms=round(sum(costs), 3))


if __name__ == '__main__':
    for role in ('L1', 'L2'):
        with vocabulary(role) as model:
            for split, cases in (('dev', DEV), ('held', HELD)):
                for case in cases:
                    with TemporaryDirectory() as directory:
                        print(json.dumps(dict(split=split, **measure(Path(directory).resolve(), role, model, *case))), flush=True)
