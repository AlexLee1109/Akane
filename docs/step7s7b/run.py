"""Run with python - LABEL [confirm|smoke] < docs/step7s7b/run.py in a disposable linked archive."""
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import UUID, uuid5

import llama_cpp


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(text):
    return sha256(text.encode()).hexdigest()


def emit(**row):
    print(json.dumps(row, ensure_ascii=False), flush=True)


os.umask(0o077)
label = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else 'dev'
A, B = Path('docs/step7s7a'), Path('docs/step7s7b')
baseline = rows(A/'original.jsonl')[1:]
prior = rows(A/'smoke-original.jsonl')[:-1]
guide = (B/f'{label}.md').read_text()
character = (A/'original.md').read_text()
fixture = json.loads((A/'synthetic.json').read_text())
frames = Path('baseline-frames.jsonl')
cases = [('popup' if i == 0 else 'social', r['question'], r['seed']) for i, r in enumerate(prior)]
cases.extend(('day', q, 320) for q in [
    'Just got home. My socks are still wet.',
    'Good news though, my photo got into the neighborhood show!',
    'The picture is of a laundromat at midnight. I like the empty chairs best.',
    'Small correction, it was a bus station, not a laundromat.',
    'They spelled my name wrong on the poster. It took the shine off it a bit.',
    'I don’t really want to talk about the show anymore.',
    'Anyway, toast tastes better cut into triangles. I will die on this hill.',
    'Fair enough.',
])
cases.extend(('invite', q, 320) for q in [
    'Can you put the new meeting time in a one-line invitation for me?',
    'Thursday at four in the afternoon.',
    'Thanks, that’s all I needed.',
])
cases.extend((key, baseline[n-1]['question'], 320) for key, n in [
    ('fact', 10), ('math', 21), ('email', 11), ('analysis', 22), ('disabled', 21)])
if mode != 'dev':
    cases = [(mode, text, seed) for seed, text in rows(B/f'{mode}.jsonl')]

with TemporaryDirectory() as tmp:
    root = Path(tmp).resolve()
    data = root/'synthetic'
    os.environ.update(AKANE_NEXT_DATA_DIR=str(data), AKANE_DATA_DIR=str(root/'legacy'),
                      AKANE_NEXT_L2_CONCURRENT='false', AKANE_TIMING='false')
    from app import session
    from app.ai.conversation import dialogue, routing
    from app.ai.inference import model as engine
    from scripts import evaluate_step7s5g4 as g

    assert dialogue.load_character() == character and dialogue.load_conversation() == guide
    policy, first = g.preflight('L1')
    samples, saved, live = [first], {}, {}
    start = 0
    if mode == 'dev' and label == 'lean' and Path('lean-first.log').exists():
        # Preserve the failed last turn of the day session. Start new keys only.
        prior_rows = [json.loads(line) for line in Path('lean-first.log').read_text().splitlines()
                      if line.startswith('{"id":')]
        assert [r['id'] for r in prior_rows] == list(map(str, range(19)))
        assert prior_rows[-1]['outcome'] == 'failed'
        start = len(prior_rows)
        live.update({r['id']:r['fixed'] for r in prior_rows})
        for key, seed, neutral, *_ in rows(frames):
            if key == '0D' and digest(neutral.replace('{conversation}', guide.strip())) == prior_rows[0]['decision']:
                live[key] = digest(neutral)
    if mode == 'dev' and label == 'original':
        frames.touch(exist_ok=False)

    def check(seed):
        samples.append(g.mac_memory())
        policy.check(samples[-1], first, foreground=True)
        model.seed = seed

    def guard(token):
        return g.guard_sequential_work(token, memory_policy=policy, foreground=True)

    def tokens(text, special=True):
        return tuple(model._llm.tokenize(text.encode(), add_bos=False, special=special))

    def stats(text):
        return [len(text.encode()), digest(text), len(tokens(text, False))]

    def record(key, kind, prompt, answer, route, **more):
        assert prompt.text.count(guide.strip()) == 1
        neutral = prompt.text.replace(guide.strip(), '{conversation}')
        if kind == 'live':
            live[key] = digest(neutral)
            if mode == 'dev' and label == 'original':
                with frames.open('a') as out:
                    print(json.dumps([key, model.seed, neutral, prompt.max_tokens, prompt.stops,
                                      bool(prompt.raw_grammar), prompt.json_schema]), file=out)
        m = model.last_metrics
        emit(id=key, kind=kind, seed=model.seed, answer=answer, route=route, sampled=m.sampled_tokens,
             finish=m.finish_reason, input=len(prompt.tokens), reserve=prompt.max_tokens, stops=prompt.stops,
             prompt=digest(prompt.text), fixed=digest(neutral), **more)

    def replay(key, seed, neutral, limit, stops, spoken, schema):
        if live.get(key) == digest(neutral):
            return
        check(seed)
        text = neutral.replace('{conversation}', guide.strip())
        prompt = engine.PreparedPrompt((), text, tokens(text), limit, stops=tuple(stops),
                                       raw_grammar=model.spoken_token_grammar if spoken else None, json_schema=schema)
        stream = model.stream_spoken if spoken else model.stream
        token = g.token()
        with guard(token):
            parts = list(stream(prompt, cancellation=token))
        if any(isinstance(part, dialogue.DelegateDecision) for part in parts):
            route, answer = 'D', ''
        elif schema:
            route, answer = 'ack', json.loads(''.join(parts))['text']
        elif spoken:
            body = routing.SpokenReplyBody()
            route, answer = 'R', ''.join(body.feed(part) for part in parts) + body.finish()
        else:
            route, answer = 'plain', ''.join(parts)
        record(key, 'fixed', prompt, answer, route)

    with closing(session.Application()) as app:
        cfg = app.settings
        assert app.root == data and cfg.next_runtime == 'independent' and cfg.next_auto_delegation
        assert cfg.next_async_delegation and cfg.next_l2_lazy_load and not cfg.next_l2_remote_url and not cfg.next_l2_concurrent
        app.start()
        model = app._l1.model
        assert model.supports_spoken_decisions and model.context_size == 4096
        emit(label=label, mode=mode, binding=llama_cpp.__version__, model=model.model_path.name,
             context=model.context_size, template=model.template_sha256, thinking=engine._THINKING,
             temperature=engine._TEMPERATURE, sampling=engine._SAMPLING, character=stats(character),
             conversation=stats(guide), joined=stats(dialogue.load_l1_prompt()), routing=stats(routing.TOKEN_DECISION_GUIDANCE))

        with app._l2.scheduler.pause_background(cancellation=g.token()):
            for i, (key, text, seed) in enumerate(cases[start:], start):
                check(seed)
                if key == 'disabled':
                    app._host.set_automatic_delegation(False)
                turn = uuid5(app._session_uuid(key), text)
                with patch.object(session, 'uuid4', return_value=turn):
                    active = app.reserve(key, str(turn), include_messages=False, text=text)
                chunks = []
                with patch.object(model, 'stream_spoken', wraps=model.stream_spoken) as observe:
                    result = app.run_turn(active, text, skip_memory=False, on_delta=chunks.append)
                task = result.get('task')
                prompt = app._host.interaction.last_prompt
                if task:
                    app.task(key, UUID(task['task_id']), cancel=True)
                decision = observe.call_args.args[0] if observe.called else prompt
                if task:
                    neutral = decision.text.replace(guide.strip(), '{conversation}')
                    live[f'{i}D'] = digest(neutral)
                    if mode == 'dev' and label == 'original':
                        with frames.open('a') as out:
                            print(json.dumps([f'{i}D', seed, neutral, decision.max_tokens, decision.stops, True, None]), file=out)
                answer = result['reply']
                record(str(i), 'live', prompt, answer, 'D' if task else 'R' if observe.called else 'plain',
                       session=key, user=text, deltas=len(chunks), outcome=result['outcome'],
                       decision=digest(decision.text), decision_input=len(decision.tokens))
                if result['outcome'] != 'completed':
                    assert mode == 'dev' and label != 'original' and model.last_metrics.finish_reason in ('stop', 'length')
                assert ''.join(chunks) == answer
                if result['outcome'] == 'completed':
                    assert answer == app.messages(key)[-1]['content']
                assert key != 'disabled' or (not observe.called and not task)
                saved.setdefault(key, []).extend([text, answer])
            if mode == 'dev':
                for key in ('press-good', 'conflict'):
                    check(320)
                    folder = root/key
                    for relative, contents in fixture[key].items():
                        path = (folder/relative).resolve()
                        assert path.is_relative_to(folder) and path.suffix == '.json'
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(json.dumps(contents))
                    with g.b.JSONContinuityStore(folder, g.PROFILE) as store:
                        p, answer, error = g.deliver(store, key, model, guard)
                        assert not error
                        record(key, 'validated', p, answer, 'plain')
                for n, suffix in rows(B/'history.jsonl'):
                    ref = baseline[n-1]
                    neutral = '<bos><|turn>system\n'+character.rstrip()+'\n\n{conversation}'+suffix
                    assert digest(neutral.replace('{conversation}', (B/'original.md').read_text().strip())) == ref['prompt']
                    replay(f'A{n}', 320, neutral, ref['reserve'], ref['stops'], n != 25, None)
                if label != 'original':
                    for frame in rows(frames):
                        replay(*frame)
    with g.b.JSONContinuityStore(data, session._PROFILE_ID) as store:
        for key, expected in saved.items():
            assert [e.text for e in store.transcript(app._session_uuid(key))] == expected
        assert not g.b.JSONMemoryStore(store).list_active().records
    for role, path in cfg.model_files():
        g.check_model_holders(path, name=role)
    emit(reopened={k:len(v) for k,v in saved.items()}, released=True, approvals=0,
         peak_pressure=max(s.pressure for s in samples), min_pool=min(s.available_vm_bytes for s in samples),
         swap_growth=max(s.swap_mib for s in samples)-first.swap_mib)
