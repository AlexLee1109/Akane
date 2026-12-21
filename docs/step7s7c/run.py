"""Native conversations in a disposable export. Use the command in VERIFICATION.md."""
import argparse
from contextlib import closing, contextmanager
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from unittest.mock import patch
from uuid import UUID, uuid4, uuid5

HERE = Path(__file__).resolve().parent
REPEAT = {'rain', 'self', 'pause', 'python', 'quoted', 'tiles', 'duet',
          'snack', 'loss', 'unit', 'echo', 'ticket'}
SCREEN = {'porch', 'laundry', 'done', 'quiet', 'rain', 'score', 'self', 'hot', 'bench',
          'pause', 'python', 'number', 'past', 'tiles', 'duet', 'crown', 'shift'}


def digest(text):
    return sha256(text.encode()).hexdigest()


def cases(split):
    source = 'dev' if split == 'screen' else split
    rows = json.loads((HERE / f'{source}.json').read_text())
    for seed in (320, 947):
        for key, category, *texts in rows:
            if split == 'screen':
                if seed != 320 or key not in SCREEN:
                    continue
            elif seed == 947 and key not in REPEAT:
                continue
            yield key, category, seed, texts


def verify_job(app, key, active, job, text):
    from app import session
    req = app._l2.scheduler.get_job(session._PROFILE_ID, job).request
    assert active.turn_id == job == req.turn_id == req.request_id == req.source_turn_id
    assert req.task == text == req.source_context[0].text
    assert req.source_context[0].sources[0].source_id == f'{job}:user'
    assert req.snapshot.profile_id == session._PROFILE_ID
    assert req.conversation_id == app._session_uuid(key)
    assert req.session_created_at == app._session(key).created_at
    assert req.detached.source_sha256 == digest(text)


def emit(event, **data):
    print(json.dumps(dict(event=event, **data), ensure_ascii=False), file=out, flush=True)


@contextmanager
def opened(data, concurrent=False):
    from app import session
    from app.ai.conversation import dialogue, routing
    from app.ai.inference import resources as r
    import llama_cpp

    app = session.Application()
    cfg = app.settings
    assert cfg.project_root == Path.cwd() and app.root == data
    assert cfg.next_runtime == 'independent' and cfg.next_auto_delegation and cfg.next_async_delegation
    assert cfg.qualified_local_l2 and cfg.deliberate_l2 and cfg.next_l2_lazy_load and not cfg.next_l2_remote_url
    assert cfg.next_l2_concurrent == concurrent and cfg.l2_execution_seconds == (144 if concurrent else 120)
    paths = dict(cfg.model_files())

    def clear():
        for name, path in paths.items():
            r.check_model_holders(path, name=name)

    clear()
    first = r.mac_memory()
    sleep(2)
    before = r.mac_memory()
    policy = r.local_native_memory(paths['L1'], paths['L2'], 4096, 2048)
    policy.check(before, first, entry=True, allocation_bytes=policy.gemma_allocation_bytes)
    emit('entry', memory=asdict(before))
    try:
        with closing(app):
            app.start()
            schedulers = [rt.scheduler for rt in app._runtimes()]
            status = app.runtime_status()
            model = app._l1.model
            assert model.supports_spoken_decisions and model.context_size == 4096
            assert status['l1']['embedding'] == 'on' and status['l1']['outputs'] == status['l2']['outputs'] == 'last'
            assert not status['l2']['loaded'] and status['l2']['experimental_allowed'] == concurrent
            def stats(text):
                return [digest(text), len(model._llm.tokenize(text.encode(), add_bos=False, special=False))]
            emit('open', binding=llama_cpp.__version__, device=model.device, layers=model._llm.model_params.n_gpu_layers,
                 l1=status['l1'], l2=status['l2'], config=model.prompt_configuration(),
                 character=stats(dialogue.load_character()), guide=stats(dialogue.load_conversation()),
                 joined=stats(dialogue.load_l1_prompt()), routing=stats(routing.TOKEN_DECISION_GUIDANCE))
            yield app
        assert all(not s._active and not s._background and not (s._thread and s._thread.is_alive())
                   for s in schedulers)
    finally:
        clear()
        emit('released', memory=asdict(r.mac_memory()))


def turn(app, key, category, seed, index, text, approved):
    from app import session
    from app.ai.inference import resources as r
    from app.ai.inference.cancellation import TurnCancellationOwner
    from app.ai.conversation.dialogue import load_conversation

    model = app._l1.model
    model.seed = seed
    guide = load_conversation().strip()
    frames = []
    stream = model._stream

    def observe(prompt, **kw):
        assert prompt.text.count(guide) == 1
        try:
            yield from stream(prompt, **kw)
        finally:
            m = model.last_metrics
            frames.append(dict(input=len(prompt.tokens), reserve=prompt.max_tokens, output=m.sampled_tokens,
                               reused=m.reused_prompt_tokens, stop=m.finish_reason, sha=digest(prompt.text),
                               neutral=digest(prompt.text.replace(guide, '{guide}')), spoken=kw['exact_spoken'],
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
            verify_job(app, session_key, active, job, text)
            app.task(session_key, job, cancel=True)
        reply = result['reply']
        assert reply == ''.join(pieces)
        if result['outcome'] == 'completed':
            assert reply and reply == app.messages(session_key)[-1]['content']
    emit('turn', key=key, category=category, seed=seed, index=index, answer=reply, outcome=result['outcome'],
         route='D' if task else 'R', frames=frames, deltas=len(pieces),
         first=round(times[0]-start, 5) if times else None, seconds=round(elapsed, 5), memory=asdict(memory))
    assert frames and frames[0]['spoken'] and not app.runtime_status()['l2']['loaded']
    return identifier, result['outcome']


def matrix(data, split, start_at):
    from app import session
    pending = sorted(cases(split), key=lambda row: row[0] == 'recipe')
    if start_at:
        pending = pending[next(i for i, (k, _, s, _) in enumerate(pending) if f'{k}-{s}' == start_at):]
    with opened(data) as app:
        for key, category, seed, texts in pending:
            if key == 'recipe':
                continue
            assert not app.messages(key)
            for index, text in enumerate(texts):
                _, outcome = turn(app, key, category, seed, index, text, None)
                if outcome != 'completed':
                    break
            app.reset(key)
        if not any(row[0] == 'recipe' for row in pending):
            return
        key, category, seed, texts = next(row for row in pending if row[0] == 'recipe')
        source, outcome = turn(app, key, category, seed, 0, texts[0], None)
        assert outcome == 'completed'
        app.edit_memory(proposal=dict(session_id=key, source_turn_id=str(source), text=texts[0], confirmed=True))
    with opened(data) as app:
        assert [v.content for v in session.JSONMemoryStore(app._store).list_active().records] == [texts[0]]
        assert app.messages(key)[0]['content'] == texts[0] and not app.messages('reopened')
        for index, text in enumerate(texts[1:], 1):
            turn(app, key, category, seed, index, text, texts[0])


def main():
    global out
    parser = argparse.ArgumentParser()
    parser.add_argument('variant', choices=['base', 'voice', 'beat', 'cadence', 'grounded'])
    parser.add_argument('split', choices=['dev', 'held', 'screen'])
    parser.add_argument('output', type=Path)
    parser.add_argument('--start-at')
    args = parser.parse_args()
    root = Path.cwd()
    assert __debug__ and (root / 'models').is_symlink() and not (root / '.git').exists()
    assert root != HERE.parents[1] and root.name == 'live'
    path = root / 'app/ai/conversation/conversation.md'
    if args.variant == 'base':
        assert digest(path.read_text()) == '310830df820228065323a96b21132f8f5877f6702884565ff9ca31f57265e7e9'
    else:
        assert path.read_bytes() == (HERE / f'{args.variant}.md').read_bytes()
    os.umask(0o077)
    with TemporaryDirectory() as tmp, args.output.open('x') as out:
        data = Path(tmp).resolve() / 'synthetic'
        os.environ.update(AKANE_NEXT_DATA_DIR=str(data), AKANE_DATA_DIR=str(data.parent / 'legacy'))
        emit('plan', variant=args.variant, split=args.split, start_at=args.start_at,
             runner=digest(Path(__file__).read_text()), cases=digest(json.dumps(list(cases(args.split)))))
        matrix(data, args.split, args.start_at)
        emit('complete')


if __name__ == '__main__':
    main()
