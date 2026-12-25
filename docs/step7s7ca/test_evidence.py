"""Offline negative controls and speech boundaries. No local profile or weights."""
import asyncio
import json
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pytest

import compare_ca as c
from app import server
from app.ai.speech import tts
from app.ai.conversation.routing import SpokenReplyBody


def test_frozen_split():
    assert c.run.digest((c.HERE/'fresh.json').read_text()) == '05af005837bcfb9052227d746bcc6da9e56243a78357be5edd8e253eb74cdd9f'
    fresh = list(c.plan('fresh'))
    known = list(c.plan('known'))
    assert len(fresh) == 32 and len(known) == 64
    assert len({k for k, _, _, _ in fresh}) == 24
    assert not {t for *_, ts in fresh for t in ts}.intersection(t for *_, ts in known for t in ts)
    assert sum(len(ts) for *_, ts in fresh) == 72


@pytest.mark.parametrize('fault', ['body', 'reserve', 'index', 'memory', 'route', 'missing', 'target'])
def test_reject_damage(fault):
    rows = list(map(json.loads, (c.HERE/'baseline-known.jsonl').read_text().splitlines()))
    c.validate('baseline', 'known', rows)
    r = next(r for r in rows if r['event']=='turn')
    if fault == 'body':
        r['answer'] = ' '
    if fault == 'reserve':
        r['frames'][0]['input'] = 4096
    if fault == 'index':
        r['index'] = 1
    if fault == 'memory':
        r['memory']['pressure'] = 2
    if fault == 'route':
        r['route'] = 'D'
    if fault == 'missing':
        rows.remove(r)
    if fault == 'target':
        rows[0]['app'] = 'different'
    with pytest.raises(AssertionError):
        c.validate('baseline', 'known', rows)


def test_speech_cancellation_discards_inflight_pcm():
    started, release = Event(), Event()
    events = []

    def render(text):
        started.set()
        assert release.wait(2)
        return np.ones(32), 24000

    with patch.object(tts, 'synthesize', render):
        stream = tts.SpeechStream(lambda **kw: events.append(kw), events.append)
        try:
            stream.push('First. Second.')
            assert started.wait(2)
            stream.stop()
        finally:
            release.set()
            stream.finish()
    assert not events


def test_speech_pronunciation_and_prefs(tmp_path, monkeypatch):
    monkeypatch.setattr(tts, '_PREFERENCE', tmp_path/'voice.json')
    monkeypatch.delenv('AKANE_TTS', raising=False)
    assert tts.enabled()
    tts.set_enabled(False)
    assert not tts.enabled()
    with patch.object(tts, 'engine') as engine, patch.object(tts, 'voice_style', return_value='style'):
        engine.return_value.tokenizer.phonemize.side_effect = lambda s, lang: s.strip()
        engine.return_value.create.return_value = ([], 24000)
        tts.synthesize('Hello Akane')
        engine.return_value.create.assert_called_once_with('Hello akane', voice='style', speed=1.05,
                                                           lang='en-us', is_phonemes=True)


@pytest.mark.parametrize('enabled', [True, False])
def test_public_only_transport(enabled):
    class Companion:
        def reserve(self, *args, **kwargs):
            return SimpleNamespace(turn_id=uuid4(), previous=[])

        def run_turn(self, active, text, *, skip_memory, on_delta):
            body = SpokenReplyBody()
            for piece in ['De', 'cision: R', '\nAk', 'ane: Hi', ' there.', ' Yes.']:
                if visible := body.feed(piece):
                    on_delta(visible)
            assert not body.finish()
            return dict(outcome='completed', reply='Hi there. Yes.')

    async def collect():
        return [json.loads(row) async for row in server.stream_events(Companion(), {'message':'Hello'})]

    with patch.object(tts, 'enabled', return_value=enabled), \
            patch.object(tts, 'synthesize', return_value=(np.ones(100), 24000)) as render:
        events = asyncio.run(collect())
    types = [e['type'] for e in events]
    assert types[:1] == ['start'] and types[-2:] == ['flush','done']
    words = [e['content'] for e in events if e['type']=='delta']
    assert ''.join(words) == events[-1]['reply'] == 'Hi there. Yes.'
    if enabled:
        assert types.index('audio') < types.index('delta') and types.count('audio') == 2
        assert [v.args[0] for v in render.call_args_list] == ['Hi there.', 'Yes.']
        assert all(len(w.split()) <= 1 for w in words)
    else:
        assert 'audio' not in types and not render.called
