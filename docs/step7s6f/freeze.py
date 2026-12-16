"""Use python - < freeze.py in a clean linked export. Exact synthetic inputs only."""
from dataclasses import asdict
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import evaluate_step7s5g4 as g
from app.ai.reasoning.findings import AUTOMATIC_FINDING_SCHEMA

b = g.b
modern = Path('app/ai/inference').exists()
native = import_module(b.NativeModel.__module__)
gguf = native if modern else import_module('app.core.gguf')
resources = import_module(g.mac_memory.__module__)
cfg = b.SETTINGS
cfg.validate_model_files(headers=True)
print(json.dumps(dict(policy=asdict(resources.UNIFIED_NATIVE_MEMORY), schema=AUTOMATIC_FINDING_SCHEMA,
                      ordinary=[native._TEMPERATURE, native._SAMPLING], worker=native._QWEN_THINKING_SAMPLING),
                 sort_keys=True))


def record(label, model, prompt):
    meta = model._llm._model.metadata()
    assert prompt.text.encode() == model._llm.detokenize(list(prompt.tokens), special=True)
    print(json.dumps(dict(label=label, family=model.architecture, size=model.context_size,
                          template=sha256(meta['tokenizer.chat_template'].encode()).hexdigest(),
                          text=prompt.text, tokens=prompt.tokens, stops=prompt.stops,
                          limits=[prompt.max_tokens, prompt.reasoning_tokens, prompt.reasoning_seconds]),
                     sort_keys=True))


for role, path in cfg.model_files():
    g.check_model_holders(path, name=role)
    assert gguf.gguf_architecture(path) == {'L1': 'gemma4', 'L2': 'qwen35'}[role]
case = next(c for c in g.cases('dev') if c[0] == 'press-good')
with TemporaryDirectory() as tmp, b.JSONContinuityStore(Path(tmp).resolve(), g.PROFILE) as store:
    with b.vocabulary('L1') as model:
        messages = tuple(native.ChatMessage(role, text) for role, text in (
            ('system', 'Fixture'), ('user', 'One'), ('assistant', 'Accepted.'),
            ('assistant', 'Shared.'), ('user', 'Two')))
        record('adjacent', model, model.prepare(messages, max_tokens=384))
        job, token = g.authorize(store, model, case)
    with b.vocabulary('L2') as model:
        context = g.check_reasoning_context(store, b.JSONMemoryStore(store), job, token)
        prompt, used = b._fit_automatic_finding(model, job, b.BackgroundLimits(max_output_tokens=256, max_seconds=120),
            context, deliberate=True, bounded_reasoning=True, cancellation=token)
        assert json.loads(prompt.messages[-1].content)['task'] == case[1]
        assert prompt.json_schema == AUTOMATIC_FINDING_SCHEMA and prompt.bounded_reasoning
        record('qualified', model, prompt)
        record('plain', model, model.prepare(prompt.messages, max_tokens=192))
