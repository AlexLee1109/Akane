"""Run from a private model-linked Git export. CPU vocabulary and template work only."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from app.ai.inference import resources as r
from scripts import evaluate_step7s5b as b, evaluate_step7s5d as d, evaluate_step7s5f as f
from benchmark import CASES, PROFILE, TARGET

here = Path(__file__).resolve().parent
mode, root = sys.argv[1:]
assert __debug__ and mode in ('before', 'current') and not Path('.git').exists()
assert Path(root).resolve().parent in Path.cwd().resolve().parents and Path('models').is_symlink()
out = (here / ('templates-' + mode + '.jsonl')).open('x')
token = b.TurnCancellationOwner().begin(uuid4())


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), separators=(',', ':')), file=out, flush=True)


def holders():
    for name, path in b.SETTINGS.model_files():
        r.check_model_holders(path, name=name)
        emit('clear', role=name)


def read():
    m = r.mac_memory()
    emit('sample', **asdict(m))
    return m


def render(model, session, context, query):
    req = b.InteractionRequest(session.conversation_id, token.turn_id, query, context, 'decision')
    prompt, _ = b.InteractionModel(model, decision_protocol='spoken')._assemble(req, context.snapshot.recent)
    assert query in prompt.text and prompt.max_tokens == 256 and len(prompt.tokens) + 256 <= 4096
    return prompt


def expense(model):
    # Add one source class at a time through the real automatic fitter.
    query = 'What did we decide about the Juniper workshop room budget and extra fee?'
    with TemporaryDirectory() as tmp, b.JSONContinuityStore(Path(tmp).resolve(), uuid4()) as store:
        origin = store.create_session()
        f.juniper(store, origin, conflict=True)
        history = ('The first meeting might move to Monday.', 'The library is quiet.', 'The garden has tulips.',
                   'We can discuss the workshop later.', 'My notes are ready.')
        session = b.seed(store, b.Case('components', query, history=history, compact=3), token)
        cx = d.prepare(store, session, query, token).context
        p = cx.l3_projection
        assert p.analysis and p.memories and p.segments and cx.snapshot.recent
        empty = replace(p, analysis=None, history=(), historical_summary=None, segments=(), memories=())
        short = replace(cx, l3_projection=empty)
        stages = [replace(short, snapshot=replace(cx.snapshot, recent=())), short]
        for add in (dict(segments=p.segments), dict(memories=p.memories),
                    dict(history=p.history, historical_summary=p.historical_summary), dict(analysis=p.analysis)):
            empty = replace(empty, **add)
            stages.append(replace(cx, l3_projection=empty))
        prompts = [render(model, session, s, query) for s in stages]
        sizes = [len(m.tokens) for m in prompts]
        def plain(text):
            return len(model._llm.tokenize(text.encode(), add_bos=False, special=False))
        final = prompts[-1]
        assert final.text.count(f.LIMIT) == 1 and final.text.count(f.FEE) == 1
        assert 'unverified' in final.text and 'fallible' in final.text
        emit('components', base=sizes[0], system_body=plain(prompts[0].messages[0].content), user_body=plain(query),
             quote_body=plain(f.LIMIT), stages=sizes, changes=[y-x for x,y in zip(sizes,sizes[1:])],
             reserve=final.max_tokens, headroom=4096-sizes[-1]-final.max_tokens)


def compare(model):
    with b.JSONContinuityStore(Path(root), PROFILE) as store:
        session = store.get_session(TARGET)
        for name, query, _ in CASES:
            token.raise_if_cancelled()
            c = d.prepare(store, session, query, token).context
            prompt = render(model, session, c, query)
            without = render(model, session, replace(c, l3_projection=replace(c.l3_projection, memories=())), query)
            emit('quote', name=name, tokens=len(prompt.tokens), net=len(prompt.tokens)-len(without.tokens),
                 supplied=len(c.l3_projection.memories))


def cases(role, model):
    for key, suite in (('B', b), ('D', d), ('F', f)):
        for split, items in (('dev', suite.DEV), ('held', suite.HELD)):
            for item in items:
                token.raise_if_cancelled()
                with TemporaryDirectory() as tmp:
                    if suite is b:
                        with b.JSONContinuityStore(Path(tmp).resolve(), uuid4()) as store:
                            result = b.measure(store, item, model, role)
                    else:
                        result = suite.measure(Path(tmp).resolve(), role, model, *item)
                    emit(key, split=split, **result)


policy = r.UNIFIED_NATIVE_MEMORY
emit('plan', mode=mode, code=sha256(Path(__file__).read_bytes()).hexdigest())
holders()
first = read()
policy.check(first, first, allocation_bytes=policy.qwen_allocation_bytes, entry=True)
try:
    with r.guard_sequential_work(token, read=read, baseline=first, memory_policy=policy):
        with b.vocabulary('L1') as model:
            compare(model)
            if mode == 'current':
                expense(model)
                cases('L1', model)
        token.raise_if_cancelled()
        if mode == 'current':
            with b.vocabulary('L2') as model:
                cases('L2', model)
        token.raise_if_cancelled()
finally:
    holders()
emit('complete')
