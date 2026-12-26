"""No site-specific configuration, weights, workers or persistent profile."""
from datetime import datetime, timezone
from uuid import uuid4

from app.ai.contracts import ContextSnapshot, ConversationContext, HistoryEntry, InteractionRequest
from app.ai.conversation.dialogue import InteractionModel
from app.ai.memory.context import L3Projection
from app.ai.inference.model import PreparedPrompt


class Counter:
    architecture = 'gemma4'
    context_size = 8192

    def __init__(self):
        self.calls = 0

    def prepare(self, messages, *, max_tokens):
        self.calls += 1
        text = '\n'.join(m.content for m in messages)
        return PreparedPrompt(messages, text, tuple(range(len(text))), max_tokens)


def test_empty_and_recent_render_once_at_exact_capacity():
    for count in (0, 4):
        profile, session = uuid4(), uuid4()
        history = tuple(e for _ in range(count) for turn in [uuid4()]
                        for e in (HistoryEntry(turn,'user','One'), HistoryEntry(turn,'assistant','Two')))
        snap = ContextSnapshot(session,count,recent=history,profile_id=profile)
        projection = L3Projection(profile,session,datetime.now(timezone.utc),count,None,(),(),(),(),(),
                                  automatic=True,segment_mode=True)
        request = InteractionRequest(session,uuid4(),'Current',ConversationContext(snap,l3_projection=projection))
        model = Counter()
        engine = InteractionModel(model, identity='Fixture')
        original, sources = engine._assemble(request,history)
        assert model.calls == 1
        model.context_size = len(original.tokens) + original.max_tokens
        evidence = {}
        prompt, fitted = engine._assemble(request,history,evidence=evidence)
        assert model.calls==2 and prompt==original and fitted==sources
        assert not evidence['recent_fallback']
        assert evidence['recent']['count']==len(history)
        assert engine.last_automatic_info.memory_tokens==0


def test_failed_outcome_expires_with_user_turn_and_never_crosses_snapshot():
    engine = InteractionModel(Counter(),identity='Fixture',max_recent_turns=2)
    recent = engine.recent
    sid, turn = uuid4(), uuid4()
    user = HistoryEntry(turn,'user','Original')
    partial = HistoryEntry(turn,'assistant','NEVER REPLAY','failed')
    recent.record(sid,(),user,partial)
    assert recent.entries==(user,partial) and recent.context(sid,None)==(user,)
    for target,snap,expected in [(sid,None,True),(uuid4(),None,False),(sid,ContextSnapshot(sid,0),False)]:
        request=InteractionRequest(target,uuid4(),'Next',ConversationContext(snap))
        prompt,sources=engine._assemble(request,recent.context(target,snap))
        assert 'NEVER REPLAY' not in prompt.text and partial.source not in sources
        assert ('"outcome": "failed"' in prompt.text)==expected
    for _ in range(2):
        t=uuid4()
        recent.record(sid,recent.entries,HistoryEntry(t,'user','x'),HistoryEntry(t,'assistant','y'))
    assert len(recent.entries)==4 and all(e.turn_id!=turn for e in recent.entries)
