"""Rehearse the protected handoff, controlled results, pressure and speech on synthetic data."""
import argparse
import asyncio
import base64
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from run_evaluation import run, validate_export, variants
import worker

FACTS = 'Orchid $48, Willow $54, Iris $53. Orchid is $5 less than runner-up Iris.'


def background(app, mode):
    from app.ai.contracts import ContextRecord, DelegationResult, required_finding_sources
    from app.ai.reasoning.reasoning import NativeBackgroundExecutor
    from app.ai.inference.cancellation import TurnCancellationOwner
    from app import session

    worker.session = session
    worker.TurnCancellationOwner = TurnCancellationOwner
    worker.profile = session._PROFILE_ID
    scheduler = app._l2.scheduler
    key = 'cups' if mode == 'failure' else 'programs'

    def fixed(executor, request, *, cancellation):
        cancellation.raise_if_cancelled()
        assert request.task == worker.TASK
        record = ContextRecord(FACTS, required_finding_sources(request))
        return DelegationResult(request.request_id, request.conversation_id, request.turn_id,
                                'completed', (record,))

    def dispatch(app, key, text):
        with scheduler.pause_background(cancellation=TurnCancellationOwner().begin(uuid4())):
            job = worker.say(app, key, text)
            if mode == 'controlled' and job:
                assert scheduler.get_result(worker.profile, job) is None
                worker.say(app, key, worker.CHAT[0])
                assert scheduler.get_result(worker.profile, job) is None
                worker.emit('pending_chat', queued=True)
            return job

    injection = patch.object(NativeBackgroundExecutor, 'execute', fixed) if mode == 'controlled' else nullcontext()
    with injection, patch.object(worker, 'dispatch', dispatch):
        worker.exercise(app, mode)
    if mode != 'failure':
        job = next(iter(app._inference.values())).get('task_id')
        if job:
            from uuid import UUID
            result = scheduler.get_result(session._PROFILE_ID, UUID(str(job)))
            if result and result.payload and result.payload.findings:
                finding, = result.payload.findings
                worker.emit('finding', answer=finding.text, sha=run.digest(finding.text))
    transcript = [m['content'] for m in app.messages(key)]
    return key, transcript


async def speech(app):
    from app import server
    from app.ai.speech import tts
    assert tts.enabled()
    for i, text in enumerate(('Akane, say hello and tell me your name.',
                              'Give me two short sentences about a sleepy comet.')):
        key = f'speech{i}'
        app._l1.model.seed = 320
        start = perf_counter()
        pieces, words, pcm = [], [], []
        push = tts.SpeechStream.push

        def observe(stream, value):
            pieces.append((perf_counter()-start, value))
            push(stream, value)

        with patch.object(tts.SpeechStream, 'push', observe):
            async for raw in server.stream_events(app, dict(session_id=key, request_id=str(uuid4()), message=text)):
                event = json.loads(raw)
                t = perf_counter()-start
                if event['type'] == 'audio':
                    data = base64.b64decode(event['pcm'], validate=True)
                    assert any(data) and len(data) % 2 == 0
                    pcm.append((t, len(data)/(2*event['rate'])))
                elif event['type'] == 'delta':
                    assert len(event['content'].split()) <= 1
                    words.append((t, event['content']))
        assert event['type'] == 'done' and event['outcome'] == 'completed'
        answer = app.messages(key)[-1]['content']
        assert answer == ''.join(v for _, v in pieces) == ''.join(v for _, v in words)
        assert pcm and pcm[0][0] < words[0][0]
        run.emit('speech', answer=answer, first_public=pieces[0][0], last_public=pieces[-1][0],
                 first_word=words[0][0], last_word=words[-1][0], word_events=len(words), audio=pcm,
                 lag=words[0][0]-pcm[0][0], seconds=perf_counter()-start, voice=tts.VOICE, speed=tts.SPEED)


@contextmanager
def guarded(data):
    emit = run.emit
    entry = None

    def checked(event, **row):
        nonlocal entry
        emit(event, **row)
        if event == 'entry':
            entry = row['memory']
        if event == 'released':
            end = row['memory']
            assert end['pressure'] == 1 and end['swap_mib'] <= entry['swap_mib']
            assert 0 <= end['pageout_mib'] - entry['pageout_mib'] <= 8

    with patch.object(run, 'emit', checked), run.opened(data, concurrent=os.environ.get("AKANE_NEXT_L2_CONCURRENT")=="true") as app:
        yield app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('controlled', 'protected', 'failure', 'speech', 'fit'))
    parser.add_argument('variant')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    validate_export()
    os.umask(0o077)
    with TemporaryDirectory() as temp, args.output.open('x') as run.out:
        from app.config import next_data_directory
        assert Path.cwd().parent.parent == Path('/private/tmp') and Path.cwd().parent.name.startswith('dc.')
        data = next_data_directory(Path.cwd())
        assert not data.exists() and data.is_relative_to(Path.cwd())
        os.environ.update(AKANE_NEXT_DATA_DIR=str(data), AKANE_DATA_DIR=str(data.parent/'legacy'))
        from app import session
        from app.ai.inference.model import NativeModel
        from app.ai.memory.findings import recover_findings
        lock = Lock()
        started = perf_counter()

        def emit(event, **row):
            with lock:
                if event == 'terminal':
                    row['terminal'] = {k: v for k, v in row['terminal'].items()
                                       if k not in ('task_id', 'runtime_epoch')}
                for name in ('thread', 'ctx', 'cancel'):
                    row.pop(name, None)
                run.emit(event, t=perf_counter()-started, **row)

        worker.emit = emit
        worker.stream = NativeModel._stream
        emit('plan', mode=args.mode, variant=args.variant, seed=320, driver=run.digest(Path(__file__).read_text()))
        with variants.trial(args.variant), patch.object(NativeModel, '_stream', worker.observe), guarded(data) as app:
            if args.mode == 'speech':
                from app.ai.inference.cancellation import TurnCancellationOwner
                with app._l2.scheduler.pause_background(cancellation=TurnCancellationOwner().begin(uuid4())):
                    asyncio.run(speech(app))
            elif args.mode == 'fit':
                import fit
                assert args.variant in ("baseline", "placement")
                fit.exercise(app, alternate=args.variant == "baseline")
            else:
                key, transcript = background(app, args.mode)
        if args.mode in ('speech', 'fit'):
            emit('complete')
            return
        with session.JSONContinuityStore(data, session._PROFILE_ID) as store:
            target, entries = store.open_session(app._session_uuid(key), with_entries=True)
            assert transcript == [e.text for e in entries]
            assert not recover_findings(store, target, uuid4())
        emit('complete', reopened=len(entries), pending=0)


if __name__ == '__main__':
    main()
