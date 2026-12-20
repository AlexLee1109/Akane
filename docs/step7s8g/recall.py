"""Follow-up to N1. No sampling. Check only retrieval and fitting."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from app.ai.inference import resources as r
from scripts import evaluate_step7s5b as b, evaluate_step7s5d as d, evaluate_step7s5f as f
from scripts import evaluate_step7s5g3 as cases
from scripts.native_step7s5g6 import CHAT
from benchmark import CASES, PROFILE, TARGET

here = Path(__file__).resolve().parent
assert __debug__ and Path.cwd().name == 'fit' and Path('models').is_symlink() and not Path('.git').exists()
out = (here / 'recall.jsonl').open('x')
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


def render(model, session, cx, query):
    req = b.InteractionRequest(session.conversation_id, token.turn_id, query, cx, 'decision')
    prompt, _ = b.InteractionModel(model, decision_protocol='spoken')._assemble(req, cx.snapshot.recent)
    assert query in prompt.text and prompt.max_tokens == 256 and len(prompt.tokens) + 256 <= 4096
    return prompt


def correction(model):
    plan = json.loads((here / 'N1.jsonl').read_text().splitlines()[0])
    green, navy, roof, theater, *_ = plan['approved_inputs']
    with TemporaryDirectory() as tmp, b.JSONContinuityStore(Path(tmp).resolve(), uuid4()) as store:
        case = b.Case('live', CHAT[2], quotes=(green, roof, theater))
        target = b.seed(store, case, token)
        for name, query in [('recall', case.query), ('short', 'How can I recycle my sketchbooks?'),
                            ('topic', 'How can I safely recycle my sketchbooks?')]:
            cx = d.prepare(store, target, query, token).context
            prompt = render(model, target, cx, query)
            emit('N1', name=name, exact=green in prompt.text, tokens=len(prompt.tokens))
            if name == 'recall':
                assert prompt.text.count(green) == 1 and all(x not in prompt.text for x in (roof, theater))
        memories = b.JSONMemoryStore(store)
        old = next(row for row in memories.list_active().records if row.content == green)
        source = store.get_session(old.source.session_id)
        item = memories.propose(source.conversation_id, f.append(store, source, navy, 'Understood.'), navy)
        memories.supersede(old.memory_id, item, approval=replace(old.approval, action='supersede',
                           memory_id=item.memory_id, approved_at=store._clock()),
                           expected_revision=memories.list_active().revision)
        cx = d.prepare(store, target, CASES[0][1], token).context
        prompt = render(model, target, cx, CASES[0][1])
        emit('N1', name='project', exact=roof in prompt.text, extra=navy in prompt.text, tokens=len(prompt.tokens))
        assert roof in prompt.text and all(x not in prompt.text for x in (green, navy, theater))
    with b.JSONContinuityStore(Path.cwd().parent / 'synthetic-100', PROFILE) as store:
        target = store.get_session(TARGET)
        for name, query, _ in CASES:
            token.raise_if_cancelled()
            cx = d.prepare(store, target, query, token).context
            prompt = render(model, target, cx, query)
            without = render(model, target, replace(cx, l3_projection=replace(cx.l3_projection, memories=())), query)
            emit('quote', name=name, tokens=len(prompt.tokens), net=len(prompt.tokens)-len(without.tokens),
                 supplied=len(cx.l3_projection.memories))


policy = r.UNIFIED_NATIVE_MEMORY
emit('plan', code=sha256(Path('app/ai/memory/retrieval.py').read_bytes()).hexdigest())
holders()
first = read()
policy.check(first, first, allocation_bytes=policy.qwen_allocation_bytes, entry=True)
try:
    with r.guard_sequential_work(token, read=read, baseline=first, memory_policy=policy):
        for role in ('L1', 'L2'):
            token.raise_if_cancelled()
            with b.vocabulary(role) as model:
                if role == 'L1':
                    correction(model)
                for split, items in (('dev', cases.DEV), ('held', cases.HELD)):
                    for case in items:
                        token.raise_if_cancelled()
                        with TemporaryDirectory() as tmp, b.JSONContinuityStore(Path(tmp).resolve(), uuid4()) as store:
                            emit('case', split=split, **cases.measure(store, role, model, case))
        token.raise_if_cancelled()
finally:
    holders()
emit('complete')
