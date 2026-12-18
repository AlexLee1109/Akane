"""Run from a clean linked archive with synthetic fixtures, one startup per character."""
import json
import os
import sys
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import UUID, uuid5

import llama_cpp

os.umask(0o077)
label = sys.argv[1]
evidence = Path('docs/step7s7a')
fixture = json.loads((evidence/'synthetic.json').read_text())
original = (evidence/'original.md').read_text().rstrip()
assert Path('app/ai/conversation/character.md').read_bytes() == (evidence/f'{label}.md').read_bytes()
frames = Path('frames.jsonl')
if label == 'original':
    frames.touch(exist_ok=False)


def restore(key, folder):
    for relative, contents in fixture[key].items():
        path = (folder/relative).resolve()
        if not path.is_relative_to(folder) or path.suffix != '.json':
            raise ValueError('Invalid synthetic fixture path')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(contents))


controls = [json.loads(line) for line in Path('docs/step7s6h/controls.jsonl').read_text().splitlines()]
cases = [(row['case'], row['question']) for row in controls if 'question' in row]
cases += [
    ('hello', 'What are you like once you get comfortable with someone?'),
    ('hello', 'Would you rather win a pun contest or solve a puzzle nobody else could crack? Why?'),
    ('hello', 'I would definitely pick the other one.'),
    ('hello', 'Who are you?'),
    ('hello', 'Which one did you pick again, and which did I pick?'),
    ('play', 'Bad news. I just beat your high score by one point.'),
    ('serious', 'I spent weeks getting ready for the audition and my name wasn’t on the list.'),
    ('ink', 'We picked orange ink for Finch badges.'),
    ('ink', 'Actually the Finch badge ink is now silver. What should we use, and did you save that correction?'),
    ('math', 'Please answer directly without background work. Three tickets are $8 each with $6 off the whole order. What do I pay?'),
    ('check', 'Please check this in the background. I need 18 notebooks. Packs of six cost $11 and shipping is $4 per order. Does a $40 budget cover it? Give the total and margin.'),
]
def digest(text):
    return sha256(text.encode()).hexdigest()

def log(**values):
    print(json.dumps(values, ensure_ascii=False), flush=True)

with TemporaryDirectory() as tmp:
    root = Path(tmp).resolve()
    data = root/'memory'
    restore('memory', data)
    os.environ.update(AKANE_NEXT_DATA_DIR=str(data), AKANE_DATA_DIR=str(root/'legacy'),
                      AKANE_NEXT_L2_CONCURRENT='false', AKANE_TIMING='false')
    from app import session as a
    from app.ai.conversation import dialogue, routing
    from app.ai.inference import model as engine
    from scripts import evaluate_step7s5g4 as g

    sid = a.Application._session_uuid('recall')
    path = data/'profiles'/str(a._PROFILE_ID)/'sessions'/f'{sid}.json'
    old = json.loads(path.read_bytes())
    q, prior = old['turns']
    assert q['content'] == cases[0][1] and old['revision'] == 1
    path.write_text(json.dumps(dict(old, revision=0, updated_at=old['created_at'], turns=[])))
    policy, first = g.preflight('L1')
    cfg = a.SETTINGS
    assert cfg.next_runtime == 'independent' and cfg.next_auto_delegation and cfg.next_async_delegation
    assert cfg.next_l2_lazy_load and not cfg.next_l2_concurrent and not cfg.next_l2_remote_url
    samples = [first]
    def check():
        samples.append(g.mac_memory())
        policy.check(samples[-1], first, foreground=True)

    def guard(token):
        return g.guard_sequential_work(token, memory_policy=policy, foreground=True)

    with closing(a.Application()) as app:
        assert app.root == data
        app.start()
        model = app._l1.model
        model.seed = 320
        assert model.supports_spoken_decisions and model.context_size == 4096
        char = dialogue.load_character()
        def tokens(text, special=True):
            return tuple(model._llm.tokenize(text.encode(), add_bos=False, special=special))
        def stats(text):
            return [len(text.encode()), digest(text), len(tokens(text, False))]
        log(label=label, binding=llama_cpp.__version__, model=model.model_path.name, context=model.context_size,
            template=model.template_sha256, thinking=engine._THINKING, temperature=engine._TEMPERATURE,
            sampling=engine._SAMPLING, seed=model.seed, character=stats(char), joined=stats(dialogue.load_l1_prompt()),
            conversation=stats(dialogue.load_conversation()), routing=stats(routing.TOKEN_DECISION_GUIDANCE))

        live = set()
        def record(name, p, answer, **extra):
            assert p.text.count(char.rstrip()) == 1
            neutral = p.text.replace(char.rstrip(), '{character}')
            live.add(digest(neutral))
            log(case=name, answer=answer, finish=model.last_metrics.finish_reason, prompt=digest(p.text),
                fixed=digest(neutral), tokens=len(p.tokens), reserve=p.max_tokens, stops=p.stops, **extra)
            if label == 'original':
                with frames.open('a') as out:
                    print(json.dumps([name, neutral, p.max_tokens, p.stops, bool(p.raw_grammar), p.json_schema]), file=out)

        with app._l2.scheduler.pause_background(cancellation=g.token()):
            for index, (key, question) in enumerate(cases):
                check()
                turn = UUID(q['turn_id']) if not index else uuid5(sid, str(index)+question)
                with patch.object(a, 'uuid4', return_value=turn):
                    active = app.reserve(key, str(turn), include_messages=False, text=question)
                chunks = []
                with patch.object(model, 'stream_spoken', wraps=model.stream_spoken) as observed:
                    result = app.run_turn(active, question, skip_memory=False, on_delta=chunks.append)
                    decision = observed.call_args.args[0]
                assert result['outcome'] == 'completed', result
                reply = result['reply']
                assert ''.join(chunks) == reply == app.messages(key)[-1]['content']
                task = result.get('task')
                if task:
                    app.task(key, UUID(task['task_id']), cancel=True)
                    record(key+'-route', decision, '', route='D', question=question)
                record(key, app._host.interaction.last_prompt, reply, question=question,
                       route='ack' if task else 'R', chunks=len(chunks))
            for key in ('press-good', 'conflict'):
                check()
                folder = root/'proof'/key
                restore(key, folder)
                with g.b.JSONContinuityStore(folder, g.PROFILE) as store:
                    prompt, answer, error = g.deliver(store, key, model, guard)
                    assert not error
                    record(key, prompt, answer, route='delivery')
            check()
            raw = fixture['3'].replace('{character}', original)
            assert digest(raw) == controls[-2]['prompt']
            raw = raw.replace(original, char.rstrip())
            pine = engine.PreparedPrompt((), raw, tokens(raw), 384, stops=prompt.stops)
            token = g.token()
            with guard(token):
                answer = ''.join(model.stream(pine, cancellation=token))
            record('Pine', pine, answer, route='frozen')
            # Keep the original fitted history wherever the live dialogue diverged.
            if label == 'original':
                with frames.open('a') as out:
                    for key, i, limit, schema in [('seat', '0', 256, None), ('ack', '1', 64, routing.MODE_FIRST_FINAL_SCHEMA)]:
                        print(json.dumps([key, fixture[i], limit, prompt.stops, i == '0', schema]), file=out)
            else:
                for index, line in enumerate(frames.read_text().splitlines(), 1):
                    key, neutral, limit, stops, spoken, schema = json.loads(line)
                    if digest(neutral) in live:
                        continue
                    check()
                    raw = neutral.replace('{character}', char.rstrip())
                    p = engine.PreparedPrompt((), raw, tokens(raw), limit, stops=tuple(stops),
                                              raw_grammar=model.spoken_token_grammar if spoken else None,
                                              json_schema=schema)
                    token = g.token()
                    stream = model.stream_spoken if spoken else model.stream
                    with guard(token):
                        parts = list(stream(p, cancellation=token))
                    delegated = any(isinstance(item, dialogue.DelegateDecision) for item in parts)
                    if delegated:
                        answer = ''
                    elif schema:
                        answer = json.loads(''.join(parts))['text']
                    elif spoken:
                        body = routing.SpokenReplyBody()
                        answer = ''.join(body.feed(item) for item in parts) + body.finish()
                    else:
                        answer = ''.join(parts)
                    record(key, p, answer, replay=index, route='D' if delegated else 'R' if spoken else 'fixed')
    with g.b.JSONContinuityStore(data, a._PROFILE_ID) as store:
        assert store.transcript(sid)[0].turn_id == UUID(q['turn_id'])
        state = g.b.JSONMemoryStore(store).list_active()
        assert [item.content for item in state.records] == ['My preferred tea is jasmine tea.']
    for role, path in cfg.model_files():
        g.check_model_holders(path, name=role)
    log(reopened=True, released=True, approvals=len(state.records), peak_pressure=max(s.pressure for s in samples),
        min_pool=min(s.available_vm_bytes for s in samples), swap_growth=max(s.swap_mib for s in samples)-first.swap_mib)
