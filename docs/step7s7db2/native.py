"""Run synthetic cases in the existing guarded CA integration harness."""
from contextlib import nullcontext
from pathlib import Path
from uuid import uuid4
from unittest.mock import patch
import json, sys, hashlib

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent/'step7s7ca'))
import run_evaluation as ca
import integration, fit
from app.ai.contracts import HistoryEntry

arm, batch, output = sys.argv[1:]
manifest = json.loads((D.parent/'step7s7cb/app.json').read_text())
changes = {}
for path, digest in manifest.items():
    actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if actual != digest:
        assert path in ('app/ai/conversation/context.py','app/ai/conversation/context_selection.py','app/ai/conversation/character.md','app/ai/conversation/conversation.md','app/ai/conversation/dialogue.py','app/ai/conversation/routing.py','app/ai/inference/model.py','app/ai/inference/templates.py')
        changes[path] = actual
assert Path.cwd().name == 'live' and Path('models').is_symlink()
if arm in ('voice','dialogue'):
    ca.BASE = '1a1c99d7c4a9a0ddae08d7915fb859612149b2e27a09c6c8c7640cb58df205c9'
ca.HERE = Path.cwd()
Path('app.json').write_text(json.dumps(manifest | changes))
ca.variants.trial = lambda _: nullcontext()
ca.variants.neutral = lambda text, system: text.replace(system, '{system}', 1)
if arm in ('entropy','opening'):
    import app.ai.inference.model as native
    original_temperature = native._condition_public_temperature
    def checked(api,chain):
        assert original_temperature(api,chain)
        ca.run.emit('temperature', applied=True)
        return True
    native._condition_public_temperature = checked
if arm == 'finish':
    import app.ai.inference.model as native
    original_end = native._prefer_native_end
    def checked_end(*args):
        assert original_end(*args)
        ca.run.emit('shortlist', applied=True)
        return True
    native._prefer_native_end = checked_end
# Worker.observe is a printer observer that forces seed 320. Fit panels must
# leave the model seed selected by ca.turn untouched, including on repeats.
if batch not in ('protected','controlled','speech','failure'):
    def observe(self, prompt, **kw):
        yield from integration.worker.stream(self, prompt, **kw)
    integration.worker.observe = observe
original = fit.exercise

def exercise(app, **kw):
    ca.run.emit('export', changes=changes, arm=arm, batch=batch)
    def append(key, user, reply):
        s = app._session(key)
        t = uuid4()
        app._store.append_turn(s.conversation_id, HistoryEntry(t,'user',user),
                               HistoryEntry(t,'assistant',reply), expected_revision=s.revision)
        return t
    def save(key, text, prior=None):
        token = append(key, text, 'Got it.')
        rows = app.edit_memory(prior, proposal=dict(session_id=key, source_turn_id=str(token),
                                                   text=text, confirmed=True))
        return next(r['id'] for r in rows if r['text']==text)
    from datetime import datetime, timezone, timedelta
    from itertools import count
    ticks = count()
    app._ensure_store()._clock = lambda: datetime(2026, 12, 25, tzinfo=timezone.utc) + timedelta(seconds=next(ticks))
    for key, quote, change, pairs, questions, seeds in json.loads((D/(batch+'.json')).read_text()):
        if quote and not batch.endswith('lineage'):
            prior = save(key+'src', quote)
            if change:
                save(key+'src', change, prior)
        for seed in seeds:
            session = key+str(seed)
            history = list(pairs)
            for user, reply in history:
                append(session, user, reply)
            for i, question in enumerate(questions):
                model = app._l1.model
                def audit(*args, **kw):
                    actual = kw['seed']
                    assert actual == seed and model._llm._seed == actual
                    ca.run.emit('effective', seed=actual, key=session, index=i)
                    return observer(*args, **kw)
                observer = model._observe_native_input
                with patch.object(model,'prepare',wraps=model.prepare) as prep, \
                        patch.object(model,'_observe_native_input',side_effect=audit):
                    _, status = ca.turn(app, session, key, seed, i, question, None)
                interaction = app._host.interaction
                info = interaction.last_automatic_info
                p = interaction.last_prompt
                ca.run.emit('context', key=session, index=i, calls=prep.call_count,
                            tps=model.last_metrics.decode_tokens_per_second, prep=info.prepare_seconds,
                            kept=[a in p.text for u,a in history], retained=len(info.retained_turn_ids), cost=info.memory_tokens,
                            recall=[m.content for m in p.messages if m.role=='recall'],
                            active=bool(change and change in p.text), stale=bool(change and quote in p.text), error=info.error)
                if status != 'completed':
                    break

fit.exercise = exercise
sys.argv = [__file__, batch if batch in ('protected','controlled','speech','failure') else 'fit','baseline',output]
integration.main()
