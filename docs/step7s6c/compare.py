"""Run via python - B_ARCHIVE < compare.py in C. Replay both assemblers on identical L1 requests."""
from functools import partial
from importlib import import_module, util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from app.ai.background.l2_memory import check_model_holders
from scripts import evaluate_step7s5b as b, evaluate_step7s5d as d, evaluate_step7s5f as f

base = Path(sys.argv[1]) / 'app/ai'
spec = util.spec_from_file_location('app.ai.before', base/'conversation/__init__.py')
sys.modules[spec.name] = util.module_from_spec(spec)
spec.loader.exec_module(sys.modules[spec.name])
old = import_module('app.ai.before.interaction')
former = import_module('app.ai.before.gemma')
identity = (base/'character.md').read_text().rstrip() + '\n\n' + (base/'conversation.md').read_text().lstrip()
original = b.InteractionModel._assemble
counts = []


def compare(engine, request, history):
    model = engine._model
    assert engine._identity == identity
    with patch.object(model, '_formatter', partial(former.format_gemma, model._formatter.args[0])):
        before, refs = old.InteractionModel(model, identity=identity, decision_protocol='spoken')._assemble(request, history)
    after, actual = original(engine, request, history)
    assert refs == actual and before.stops == after.stops and before.max_tokens == after.max_tokens
    rows = [(m.role, m.content) for m in before.messages]
    assert rows == [(m.role, m.content) for m in after.messages]
    expected, start, breaks = before.text, 0, 0
    for (role, left), (following, right) in zip(rows, rows[1:]):
        if role == following == 'assistant' and left and right:
            cut = expected.index(left + right, start) + len(left)
            expected = expected[:cut] + '\n\n' + expected[cut:]
            start = cut + 2
            breaks += 1
    assert expected == after.text
    # In this corpus every new paragraph boundary is precisely one token.
    it = iter(after.tokens)
    extra = []
    for token in before.tokens:
        found = next(it)
        while found != token:
            extra.append(found)
            found = next(it)
    assert not list(it) and extra == [108] * breaks
    counts.append((len(before.tokens), len(after.tokens), breaks))
    return after, actual


check_model_holders(b.SETTINGS.next_l1_model_path, name='Gemma L1')
with b.vocabulary('L1') as model, patch.object(b.InteractionModel, '_assemble', compare):
    for phase, module in (('B', b), ('D', d), ('F', f)):
        for split, cases in (('dev', module.DEV), ('held', module.HELD)):
            for case in cases:
                with TemporaryDirectory() as temp:
                    root = Path(temp).resolve()
                    if module is b:
                        with b.JSONContinuityStore(root, uuid4()) as store:
                            result = b.measure(store, case, model, 'L1')
                    else:
                        result = module.measure(root, 'L1', model, *case)
                print(phase, split, result['name'], *counts[-1])
assert len(counts) == 67
