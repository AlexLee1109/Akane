"""Run via python - < freeze.py in either linked archive. Synthetic data, vocabulary only."""
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from app.ai.background.l2_memory import check_model_holders
from app.ai.contracts import (AttachedResult, ConversationContext, DelegationRequest, DelegationResult,
                              HistoryEntry, MemoryOperation, required_finding_sources)
from app.ai.conversation import character, decisions
from app.ai.conversation.model import ChatMessage
from scripts import evaluate_step7s5b as b

def digest(data):
    return sha256(data if isinstance(data, bytes) else json.dumps(
        data, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()

sid, turn, prior, profile = (UUID(int=i) for i in range(1, 5))
now = datetime(2026, 12, 15, tzinfo=timezone.utc)
check_model_holders(b.SETTINGS.next_l1_model_path, name='Gemma L1')
with b.vocabulary('L1') as model:
    for name, text in [('character', character.load_character()), ('conversation', character.load_conversation()),
                       ('joined', character.load_l1_prompt()), ('routing', decisions.TOKEN_DECISION_GUIDANCE)]:
        raw = text.encode()
        if name in ('character', 'conversation'):
            assert raw == next(Path('app/ai').rglob(name+'.md')).read_bytes()
        ids = model._llm.tokenize(raw, add_bos=False, special=False)
        print(name, len(raw), raw.count(b'\n'), repr(raw[len(raw.rstrip()):]), digest(raw), len(ids), digest(ids))
    engine = b.InteractionModel(model, decision_protocol='spoken')
    assert engine._identity == character.load_l1_prompt()

    def record(label, prompt):
        print(label, prompt.max_tokens, len(prompt.tokens), digest([asdict(m) for m in prompt.messages]),
              digest(prompt.text.encode()), digest(prompt.tokens), digest(prompt.stops))

    def sample(label, text, history=(), context=ConversationContext(), mode='plain', ack=False, owner=engine):
        request = b.InteractionRequest(sid, turn, text, context, mode, ack)
        prompt, _ = owner._assemble(request, history)
        record(label, prompt)

    history = (HistoryEntry(prior, 'user', b.PLANS[0]), HistoryEntry(prior, 'assistant', 'Got it.'))
    sample('empty-history', 'Hello')
    sample('ordinary', 'And Pine?', history)
    sample('disabled', b.DEV[4].query, history)
    sample('route', b.DEV[4].query, history, mode='decision')
    sample('ack', b.DEV[4].query, mode='final', ack=True)
    for protocol in ('union', 'mode-first', 'intent-only'):
        other = b.InteractionModel(model, decision_protocol=protocol)
        for mode in ('decision', 'final'):
            sample(protocol+'-'+mode, 'Compare.', mode=mode, owner=other)
    sample('editor', 'Was it saved?', context=ConversationContext(memory_operation=MemoryOperation('save','committed')))
    task = DelegationRequest(prior, sid, prior, b.DEV[4].query, delivery_turn_id=turn)
    finding = b.ContextRecord('Neither option qualifies.', required_finding_sources(task))
    result = DelegationResult(prior, sid, prior, 'completed', (finding,))
    item = AttachedResult(prior, profile, task, result, now, now, turn)
    sample('synthesis', 'Correction. The permit is now $8.', history, ConversationContext(attached_results=(item,)), 'final')
    for case in (b.DEV[0], b.DEV[5]):
        with TemporaryDirectory() as tmp, b.JSONContinuityStore(Path(tmp).resolve(), profile, clock=lambda: now) as store:
            token = b.TurnCancellationOwner().begin(turn)
            session = b.seed(store, case, token)
            ctx = b.ContextAssembler(store).assemble(session, use_summary=True, memory_ids=(), max_recent_turns=8,
                cancellation=token, automatic=True, segment_mode=True, automatic_memory_exclusions=(), memory_query=case.query).context
            request = b.InteractionRequest(session.conversation_id, turn, case.query, ctx, 'decision')
            prompt, _ = engine._assemble(request, ctx.snapshot.recent)
            assert all(s in prompt.text for s in case.required)
            record(case.name, prompt)
    rows = tuple(ChatMessage(r, t) for r, t in zip(('system','user','assistant','assistant','user'),
                 ('Fixture','One','Got it.','With care.','Two')))
    prompt = model.prepare(rows, max_tokens=384)
    print('adjacent', repr(prompt.text), list(prompt.tokens), prompt.stops)
    template = model._llm._model.metadata()['tokenizer.chat_template']
    print('template', digest(template.encode()), [s.strip() for s in template.splitlines()
          if 'continue_same_model_turn' in s or 'continues_into_next' in s])
