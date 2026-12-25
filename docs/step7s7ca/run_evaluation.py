"""Guarded sequential application trials. Run only from an isolated live/ export."""
import argparse
from dataclasses import asdict
from time import perf_counter
from uuid import UUID, uuid4, uuid5
import variants
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'step7s7c'))
import run

BASE = '3228f76a6d380e993b2df21ac2d3945bb6e2fd7cc9f74f33b4763df37b96cc88'
APP = 'fba08f6181ce1fb5903813c8c6f31d978397c931'


def plan(split):
    if split == 'fresh':
        for key, tags, *texts in json.loads((HERE/'fresh.json').read_text()):
            yield key, tags, 320, texts
            if key in {'bell', 'cake', 'jar', 'badge2', 'tails', 'menu', 'duo', 'visit'}:
                yield key, tags, 947, texts
    else:
        for source in ('dev', 'held'):
            for row in run.cases(source):
                if row[0] != 'moon':
                    yield row


def validate_export():
    import app
    root = Path.cwd()
    assert __debug__ and root.name == 'live' and root != HERE.parents[1]
    assert (root/'models').is_symlink() and not (root/'.git').exists()
    assert Path(app.__file__).resolve() == root/'app/__init__.py'
    manifest = json.loads((HERE/'app.json').read_text())
    for path, digest in manifest.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    assert hashlib.sha256(Path('app/ai/conversation/conversation.md').read_bytes()).hexdigest() == BASE


def turn(app, key, category, seed, index, text, approved):
    from app import session
    from app.ai.inference import resources as r
    from app.ai.inference.cancellation import TurnCancellationOwner

    model = app._l1.model
    model.seed = seed
    frames = []
    stream = model._stream

    def observe(prompt, **kw):
        assert prompt.text.count("## Conversation") == 1
        system = prompt.messages[0].content
        guide = system[system.index("## Conversation"):].split("\n\nYour current activity")[0]
        assert guide and prompt.text.count(guide) == 1
        try:
            yield from stream(prompt, **kw)
        finally:
            m = model.last_metrics
            frames.append(dict(input=len(prompt.tokens), reserve=prompt.max_tokens, output=m.sampled_tokens,
                               reused=m.reused_prompt_tokens, stop=m.finish_reason, sha=run.digest(prompt.text),
                               neutral=run.digest(prompt.text.replace(guide, '{guide}')), spoken=kw['exact_spoken'],
                               schema=bool(prompt.json_schema), approved=bool(approved and approved in prompt.text)))

    session_key = 'reopened' if approved else key
    identifier = uuid5(app._session_uuid(session_key), f'{seed}/{index}/{text}')
    times, pieces = [], []
    def delta(value):
        if value:
            times.append(perf_counter())
            pieces.append(value)

    memory = r.mac_memory()
    with app._l2.scheduler.pause_background(cancellation=TurnCancellationOwner().begin(uuid4())):
        with patch.object(model, '_stream', observe):
            start = perf_counter()
            with patch.object(session, 'uuid4', return_value=identifier):
                active = app.reserve(session_key, str(identifier), include_messages=False, text=text)
            result = app.run_turn(active, text, skip_memory=False, on_delta=delta)
            elapsed = perf_counter() - start
        task = result.get('task')
        if task:
            job = UUID(task['task_id'])
            run.verify_job(app, session_key, active, job, text)
            app.task(session_key, job, cancel=True)
        reply = result['reply']
        assert reply == ''.join(pieces)
        if result['outcome'] == 'completed':
            assert reply and reply == app.messages(session_key)[-1]['content']
    run.emit('turn', key=key, category=category, seed=seed, index=index, answer=reply, outcome=result['outcome'],
         route='D' if task else 'R', frames=frames, deltas=len(pieces),
         first=round(times[0]-start, 5) if times else None, seconds=round(elapsed, 5), memory=asdict(memory))
    assert frames and frames[0]['spoken'] and not app.runtime_status()['l2']['loaded']
    return identifier, result['outcome']


def evaluate(data, cases):
    from app import session
    from app.ai.inference.model import NativeModel
    native, emit = NativeModel._stream, run.emit
    extra = []
    entry = None

    def observe(self, prompt, **kwargs):
        try:
            yield from native(self, prompt, **kwargs)
        finally:
            m = self.last_metrics
            extra.append(dict(draw=m.first_token_seconds, text=m.first_text_seconds,
                              tps=m.decode_tokens_per_second, native=m.total_seconds,
                              roles=[x.role for x in prompt.messages],
                              chars=len(prompt.text)))

    def record(event, **row):
        nonlocal entry
        if event == 'entry':
            entry = row['memory']
        if event == 'turn':
            for frame, more in zip(row['frames'], extra, strict=True):
                frame.update(more)
            extra.clear()
        emit(event, **row)
        if 'memory' in row:
            mem = row['memory']
            if (mem['pressure'] != 1 or mem['swap_mib'] > entry['swap_mib']
                    or mem['pageout_mib'] - entry['pageout_mib'] > 8):
                raise RuntimeError('Stop on adverse host counters')

    with patch.object(run, 'emit', record), patch.object(NativeModel, '_stream', observe):
        recall = None
        with run.opened(data) as app:
            for key, tags, seed, texts in sorted(cases, key=lambda row: row[0] == 'recipe'):
                assert not app.messages(key)
                for index, text in enumerate(texts):
                    source, status = turn(app, key, tags, seed, index, text, None)
                    if status != 'completed':
                        emit('unasked', key=key, seed=seed, count=len(texts)-index-1)
                        break
                    if key == 'recipe':
                        app.edit_memory(proposal=dict(session_id=key, source_turn_id=str(source),
                                                     text=text, confirmed=True))
                        recall = tags, seed, texts
                        break
                if not recall:
                    app.reset(key)
        if recall:
            tags, seed, texts = recall
            with run.opened(data) as app:
                assert [v.content for v in session.JSONMemoryStore(app._store).list_active().records] == [texts[0]]
                assert not app.messages('reopened')
                for i, text in enumerate(texts[1:], 1):
                    _, status = turn(app, 'recipe', tags, seed, i, text, texts[0])
                    if status != 'completed':
                        emit('unasked', key='recipe', seed=seed, count=len(texts)-i-1)
                        break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('variant')
    parser.add_argument('split', choices=['known', 'fresh'])
    parser.add_argument('output', type=Path)
    parser.add_argument('--keys', nargs='+', help='Known screen only, key-seed pairs')
    args = parser.parse_args()
    os.umask(0o077)
    validate_export()
    cases = list(plan(args.split))
    if args.keys:
        assert args.split == 'known'
        cases = [c for c in cases if f'{c[0]}-{c[2]}' in args.keys]
        assert len(cases) == len(args.keys)
    assert cases and len({(k, s) for k, _, s, _ in cases}) == len(cases)
    with TemporaryDirectory() as tmp, args.output.open('x') as run.out:
        data = Path(tmp).resolve()/'synthetic'
        os.environ.update(AKANE_NEXT_DATA_DIR=str(data), AKANE_DATA_DIR=str(data.parent/'legacy'))
        run.emit('plan', variant=args.variant, split=args.split, app=APP,
                 driver=run.digest(Path(__file__).read_text()), cases=run.digest(json.dumps(cases)),
                 count=len(cases))
        run.emit('variant', source=run.digest((HERE/'variants.py').read_text()))
        with variants.trial(args.variant):
            evaluate(data, cases)
        run.emit('complete')


if __name__ == '__main__':
    main()
