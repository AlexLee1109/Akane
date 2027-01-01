"""Regression for a routed reply that opened with Gemma's private channel."""
from types import SimpleNamespace

import pytest

from app.ai.inference.model import NativeModel


@pytest.mark.parametrize('opener,first', [(2, 1), (None, 2)])
def test_channel_exclusion_is_scoped_to_verified_public_opening(opener, first):
    model = object.__new__(NativeModel)
    model._channel_opener = opener
    model._spoken_ids = (7, 8, 9)
    row, evaluations = [], []

    def evaluate(ids):
        evaluations.append(ids)
        row[:] = [1., 2., 3.]

    def logits(index):
        assert index == -1
        return row

    def trim(seq, cut, end):
        assert (seq, cut, end) == (0, 1, -1)
        return True

    context = SimpleNamespace(get_logits_ith=logits, kv_cache_seq_rm=trim)
    model._prefix_context = context
    model._prefix_positions = iter([(0, 3), (0, 0)]).__next__
    model._llm = SimpleNamespace(_ctx=context, n_tokens=4, input_ids=[6, 8, 3, 7],
                                 tokenize=lambda *args, **kw: [3], eval=evaluate,
                                 sample=lambda: row.index(max(row)))
    token = SimpleNamespace(raise_if_cancelled=lambda: None)
    stream = model._exchange_tokens([6, 8, 3], 8, token, lambda *_: False)
    assert next(stream) == first
    assert row[:2] == [1., 2.]
    assert next(stream) == 2
    assert evaluations == [[8], [first]]


@pytest.mark.parametrize('origin,expected', [
    ('foreground_preemption', 'foreground_preemption'),
    ('native_resource_guard', 'memory_pressure'),
    ('user_cancel', 'user_cancelled'),
])
def test_reclaim_is_distinct_from_resource_guard_and_user_cancel(origin, expected):
    from app.ai.reasoning.tasks import TaskState
    from app.diagnostics import _classify, DETAIL

    entry = SimpleNamespace(
        job=SimpleNamespace(delivery_error=None, invalidated=False),
        result=SimpleNamespace(status=TaskState.CANCELLED, error=None, execution_timed_out=False,
                               cancellation_cause=SimpleNamespace(origin=origin)))
    assert _classify(entry, 'sequential') == expected
    assert expected in DETAIL


def test_desktop_cancel_requires_scoped_ids(monkeypatch):
    from app.ui.popup import WindowApi

    calls = []
    api = WindowApi(None)
    monkeypatch.setattr(api, '_loopback_json', lambda *args, **kw: calls.append((args, kw)))
    for ids in [('', 'r', 'g'), ('s', '', 'g'), ('s', 'r', None)]:
        assert 'error' in api.cancel_reply(*ids)
    api.cancel_reply('s', 'r', 'g')
    assert calls == [(('POST', '/api/chat/cancel'), {
        'data': {'session_id':'s', 'request_id':'r', 'generation_id':'g'}, 'include_http_status':True})]
