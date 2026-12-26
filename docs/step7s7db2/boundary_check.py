"""Synthetic native binding contract for the temporary decision tail."""
from dataclasses import replace
import pytest
import test_native
from app.ai.inference.templates import NATIVE_DECISION_PREFILL

@pytest.mark.parametrize('fault', ['none','tail','positions','trim','reserved','cancel','delegate'])
def test_cut(fault):
    case = test_native.NativeAdapterTests()
    case.setUp()
    try:
        native = case.native
        case.prompt = replace(case.prompt, tokens=(1,2,82,10,20,30), max_tokens=9,
                              text='model\n'+NATIVE_DECISION_PREFILL)
        b, prompt = case.token_route([81,83] if fault=='delegate' else [80,82])
        b._ctx = b
        b.n_tokens = 7
        seen = []
        pos = [0,5 if fault=='positions' else 6]
        native._prefix_positions = lambda: tuple(pos)
        if fault=='tail':
            b.tokenize = lambda *a, **kw: [10,20,31]
        def trim(seq, start, end):
            assert (seq,start,end)==(0,2,-1)
            seen.append('trim')
            pos[1] = 1
            return fault!='trim'
        b.kv_cache_seq_rm = trim
        def evaluate(tokens):
            assert b.n_tokens == 1 + len(seen)
            seen.extend(tokens)
            b.n_tokens += 1
            if fault=='cancel':
                case.owner.cancel(case.token.turn_id)
        b.eval = evaluate
        b.sample = iter([84 if fault=='reserved' else 85,83]).__next__
        stream = native.stream_spoken(prompt,cancellation=case.token)
        if fault == 'none':
            assert list(stream)==['D:']
            assert seen==['trim',82,85] and native.last_metrics.sampled_tokens==4
        elif fault == 'delegate':
            assert list(stream)==[test_native.DelegateDecision(None,('u0',))]
            assert not seen
        else:
            with pytest.raises(test_native.GenerationCancelled if fault=='cancel' else ValueError):
                next(stream)
            assert not native._live_prompt_scope
        assert b.released and not b.injected
    finally:
        case.doCleanups()
