"""Offline negative controls and speech boundaries. No local profile or weights."""
import asyncio
import json
import re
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


def test_normalization_keeps_route_and_user_text():
    from app.ai.conversation import dialogue
    import variants
    system = dialogue.load_l1_prompt()+'\n\n'+dialogue._RUNTIME_FACT+'\n\n'+dialogue.TOKEN_DECISION_GUIDANCE
    user = 'No background work. I said “My response”.'
    baseline = variants.neutral(system+user, system)
    for history in (False, True):
        candidate = variants.place(system, dialogue.load_conversation().strip(), history)
        assert variants.neutral(candidate+user, candidate) == baseline
        assert variants.neutral(candidate+user+'!', candidate) != baseline
        damaged = candidate.replace('Choose before solving.', '')
        assert variants.neutral(damaged+user, damaged) != baseline


def test_known_comparison_keeps_adverse_controls():
    paired = c.evidence('placement')['all']
    assert paired['planned'] == 99
    assert paired['observed']['unnecessary_jobs'] == ['private-320.0']
    assert paired['paired'][0]['attempted'] == paired['paired'][1]['attempted'] == 98
    assert paired['observed']['repeated_answers'] == 1
    assert c.reviewed_known()['placement']['label'] == 3


def test_reduction_and_scores():
    result = c.report()
    assert result == json.loads((c.HERE/'results.json').read_text())
    assert result['subjective']['primary']['n'] == 24
    assert result['subjective']['repeat']['n'] == 8
    assert result['fresh']['all']['planned'] == 72
    assert not result['quantitative']['preference']
    assert result['integration']['baseline-protected']['reopened'] == 5


def test_assessment_preserves_technical_contradictions():
    for name in c.ARMS:
        turns = c.read(name, 'fresh')
        assert turns['stall', 320][0]['route'] == 'D'
        assert turns['paper', 320][0]['route'] == 'R'
        assert len(turns['weather', 320]) == 8
        assert turns['ports', 320][0]['answer'].endswith('old notes.txt')
        assert '120' not in turns['ink2', 320][3]['answer']


def test_approval_and_correction_compete_under_pressure():
    evidence = c.integration()
    ordinary, priority = evidence['baseline-fit']['fit'][2:]
    compact = evidence['placement-fit']['fit'][1]
    for row in (ordinary, priority, compact):
        assert row['correction'] and row['protected'] and row['fitted'] + 256 <= 4096
    assert ordinary['previous'] and not ordinary['supplied']
    assert priority['supplied'] and not priority['previous']
    assert compact['supplied'] and compact['previous']
    assert 'amber' not in evidence['placement-fit']['answers'][1].lower()


def test_printing_and_failure_have_distinct_outcomes():
    evidence = c.integration()
    for case in ('baseline-protected', 'baseline-controlled', 'placement-controlled'):
        row = evidence[case]
        for message in (row['finding'], row['delivery']):
            for shop, price in (('Orchid', 48), ('Willow', 54), ('Iris', 53)):
                assert re.search(rf'{shop}[^$]*\${price}\b', message)
            assert re.search(r'Orchid[^$]*\$5\b', message)
        assert '$48' in row['replies'][-1]
    failure = evidence['baseline-failure']
    assert 'delivery' not in failure and 'failed' in failure['replies'][1]


def test_server_audio_lead_and_buffer_continuity():
    evidence = c.integration()
    for arm in c.ARMS:
        for row in evidence[arm+'-speech']['speech']:
            assert row['last_public'] < row['audio'][0][0]
            assert 0 < row['lag'] <= 1
            for (start, duration), (next_start, _) in zip(row['audio'], row['audio'][1:]):
                assert next_start < start + duration
