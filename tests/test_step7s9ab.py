import asyncio
import json
import threading
from types import SimpleNamespace

import pytest
from test_automatic_finding_delivery import companion

from app.ai.speech import tts
from app.server import stream_events


@pytest.mark.parametrize('raw, spoken', [
    ("Akane's $1.01", 'akanez 1 dollar and 1 cent'),
    ('Akane’s $0.50', 'akanez 50 cents'),
    ('AKANE paid $12.50.', 'akane paid 12 dollars and 50 cents.'),
    ('$0 $1 $45 $5.00', '0 dollars 1 dollar 45 dollars 5 dollars'),
    ('US$9 $5M $1,234 $1.234 $05 $1.2 3.14', 'US$9 $5M $1,234 $1.234 $05 $1.2 3.14'),
    ("I can't call Akane today.", "I can't call akane today."),
])
def test_only_spoken_amounts_and_name(raw, spoken):
    tokenizer = SimpleNamespace(phonemize=lambda part, lang: part.strip())
    assert tts._phonemes(raw, tokenizer) == spoken


def test_incremental_boundaries():
    intro = 'When the CPU finishes preparing the next block of audio, '
    assert tts.split_ready(intro + 'wait here', True)[0] == []
    assert tts.split_ready(intro + 'the next block', True) == ([intro], 'the next block')
    assert tts.split_ready(intro + 'the next block', False)[0] == []
    for text in ['Dr. Lee paid $12.50 at 3:15 p.m. for lunch. ', 'Oh, are you sure? ',
                 'Is 3.14 right? ', 'Yes!\n']:
        chunks, rest = tts.split_ready(text, True)
        assert chunks == [text] and not rest


@pytest.fixture
def fake(monkeypatch):
    import numpy as np
    monkeypatch.setattr(tts, '_engine', object())
    monkeypatch.setattr(tts, 'synthesize', lambda text: (np.ones(240), 24000))


def test_order_and_whitespace(fake):
    words, pcm = [], []
    stream = tts.SpeechStream(lambda **data: pcm.append(data), words.append)
    for chunk in ['Dr.', ' Lee ', 'paid $12', '.50. ', 'Hello!']:
        stream.push(chunk)
    stream.finish()
    assert words == ['Dr.', ' Lee', ' paid', ' $12.50. ', 'Hello!']
    assert len(pcm) == 2


def test_cancel_during_inference_and_replace(fake, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    old, new = [], []
    synth = tts.synthesize

    def blocked(text):
        if text == 'Old.':
            entered.set()
            assert release.wait(3)
        return synth(text)

    monkeypatch.setattr(tts,'synthesize',blocked)
    stream = tts.SpeechStream(lambda **data: old.append(data),old.append)
    stream.push('Old. Stale. ')
    assert entered.wait(2)
    stream.stop()
    next_stream = tts.SpeechStream(lambda **data: new.append(data),new.append)
    next_stream.push('New!')
    next_stream.finish()
    release.set()
    stream.finish()
    assert not old and len(new)==2 and new[-1]=='New!'


def test_settings_next_reply_and_restart(fake, monkeypatch, tmp_path):
    monkeypatch.setattr(tts, '_PREFERENCE',tmp_path/'pref')
    tts.set_enabled(True)

    class Companion:
        def reserve(self,session,*args,**kw):
            return SimpleNamespace(previous=[],turn_id=session)

        def run_turn(self,active,message,*,on_delta,**kw):
            tts.set_enabled(False)
            on_delta(message)
            return dict(outcome='completed',reply=message)

    async def run(session):
        payload = dict(session_id=session,message='Hello!',request_id=session)
        events = [json.loads(b) async for b in stream_events(Companion(),payload)]
        assert all(e['generation_id']==session for e in events)
        return [e['type'] for e in events]

    assert asyncio.run(run('one')) == ['start','audio','delta','flush','done']
    assert asyncio.run(run('two')) == ['start','delta','flush','done']


def test_publication_does_not_wait_for_speech(companion, fake, monkeypatch):
    from contextlib import closing
    from test_automatic_finding_delivery import wait_for

    entered, release = threading.Event(), threading.Event()
    synth = tts.synthesize

    def blocked(text):
        entered.set()
        assert release.wait(8)
        return synth(text)

    monkeypatch.setattr(tts, 'synthesize', blocked)
    monkeypatch.setattr(tts, 'enabled', lambda: True)
    with closing(companion()) as app:
        app._l1.model.delegate = True
        payload = dict(request_id='work', message='Compare the fixture workshop supplies, calculate the available units, and explain the total.')

        async def run():
            async def collect():
                return [json.loads(b) async for b in stream_events(app, payload)]

            task = asyncio.create_task(collect())
            try:
                assert await asyncio.to_thread(entered.wait, 3)
                await asyncio.to_thread(wait_for, app, lambda: len(app.messages()) == 3)
                assert not task.done()
            finally:
                release.set()
            return await task

        events = asyncio.run(run())
        assert events[-1]['type'] == 'done'
        assert ''.join(e['content'] for e in events if e['type']=='delta') == app.messages()[1]['content']
        assert app.messages()[2]['content'] == 'The verified fixture total is nine.'
