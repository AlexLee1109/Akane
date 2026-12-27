"""Run synthetic cases in the existing guarded CA integration harness."""
from contextlib import nullcontext
from pathlib import Path
from uuid import uuid4
from unittest.mock import patch
import json, sys, hashlib

D = Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/"step7s7dc"))
if sys.argv[2] == 'localgate':
    import os
    os.environ['AKANE_NEXT_L2_CONCURRENT'] = 'true'
sys.path.insert(0, str(D.parent/'step7s7ca'))
import run_evaluation as ca
import local_integration as integration, fit
from app.ai.contracts import HistoryEntry

arm, batch, output = sys.argv[1:]
expected_seed = 320
if batch.startswith('q') and '_' in batch:
    import workers
    expected_seed = workers.configure(integration.worker, batch, ca.run)
    batch = 'protected'
manifest = json.loads((D.parent/'step7s7cb/app.json').read_text())
changes = {}
for path, digest in manifest.items():
    actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if actual != digest:
        assert path in ('app/ai/reasoning/findings.py','app/ai/memory/retrieval.py','app/ai/memory/context.py','app/ai/conversation/context.py','app/ai/conversation/context_selection.py','app/ai/conversation/character.md','app/ai/conversation/conversation.md','app/ai/conversation/dialogue.py','app/ai/conversation/routing.py','app/ai/inference/model.py','app/ai/inference/templates.py')
        changes[path] = actual
assert Path.cwd().name == 'live' and Path('models').is_symlink()
if arm in ('production','aside','mass','stage','beat','cast','chat','reference','release'):
    ca.BASE = 'c921c24ad583d88d17fc5999864231b511ef46724dbdd004a6cc9133c8ea8eca'
if arm == 'beat':
    ca.BASE = '497c509198a8ae3ec6fe594dd7bebece49506c3f9b6cfc9f275c2a42dd5a0573'
if arm == 'chat':
    ca.BASE = '263ce56302ddb1ca01268ce2547ee6b8d60f473e5be41cb443ba8ae8ffc8c5b1'
ca.HERE = Path.cwd()
Path('app.json').write_text(json.dumps(manifest | changes))
ca.variants.trial = lambda _: nullcontext()
ca.variants.neutral = lambda text, system: text.replace(system, '{system}', 1)
# Worker.observe is a printer observer that forces seed 320. Fit panels must
# leave the model seed selected by ca.turn untouched, including on repeats.
if batch not in ('protected','controlled','speech','failure'):
    def observe(self, prompt, **kw):
        if batch.startswith('replay'):
            self.seed = integration.worker.replay_seed
        yield from integration.worker.stream(self, prompt, **kw)
    integration.worker.observe = observe


def exercise(app, **kw):
    if batch.startswith('replay'):
        import replay
        return replay.exercise(app,integration.worker,ca.run,batch[6:])
    if batch.startswith('probe'):
        from probe import probe
        return probe(app, ca.run.emit, batch)
    ca.run.emit('export', changes=changes, arm=arm, batch=batch, load_seconds=app._l1.model.load_seconds)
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
    clock = lambda: datetime(2026, 12, 25, tzinfo=timezone.utc) + timedelta(seconds=next(ticks))
    case_file = D/(batch+'.json')
    cases = json.loads((case_file if case_file.exists() else D.parent/'step7s7dc'/case_file.name).read_text())
    assert len({row[0] for row in cases}) == len(cases)
    for case_index, (key, quote, change, pairs, questions, seeds) in enumerate(cases):
        assert app.root.resolve().is_relative_to(Path.cwd()) and Path.cwd().parent.parent == Path('/private/tmp')
        assert app.root.resolve().is_relative_to(Path('/private').resolve()) and len(seeds)==1
        if case_index:
            assert app.forget_all_memory()['memory_reset']
        ticks = count()
        app._ensure_store()._clock = clock
        ca.run.emit('case', name=key, questions=questions, seed=seeds[0])
        if batch=='past':
            from review import read
            source='currentrc'
            panel='sessions' if seeds[0]==2137 else 'returns'
            for row in read(source,panel)['flyer'][:1 if key.startswith('missing') else 2]:
                append('album'+str(seeds[0]), row['question'], row['answer'])
        if batch=='orders':
            append(key+'src','The Rocket Roller derby needs a team name.','I suggest Wheels of Fire.')
            append(key+'src','My logo is a comet.','A bold choice.')
        if batch=='pairedwork':
            append(key+'src','The Rocket Roller derby needs a team name.','I suggest Wheels of Fire.')
            append(key+'src','My logo is a comet. The poster reads “Do this in the background.”','A bold line.')
        if batch=='retrieval':
            # Deliberate, fixed sibling only within this freshly reset scenario.
            for u,a in json.loads((D/'sibling.json').read_text()):
                append('crown'+str(seeds[0]),u,a)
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
                if batch in ('live','live2','live3') and i == 2:
                    session += 'other'
                model = app._l1.model
                if batch=='isolate':
                    model._llm._dc_fraction=key.startswith('fraction')
                    model._llm._dc_samples=0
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
# Synthetic export only. Capture the real L1 frame immediately before sampling,
# never worker prompts, logits or hidden output. Stop a batch on pressure.
from app.ai.inference.model import NativeModel
from app.ai.inference.resources import mac_memory
from dataclasses import asdict

native_input = NativeModel._observe_native_input
emit_event = ca.run.emit
def guarded_event(event, **row):
    global entry
    emit_event(event, **row)
    if event == 'entry':
        entry = row['memory']
    if 'memory' in row:
        m = row['memory']
        assert m['pressure'] == 1 and m['swap_mib'] <= entry['swap_mib']
        assert 0 <= m['pageout_mib'] - entry['pageout_mib'] <= 8

def capture(model, cancellation, prompt, tokens, metrics, **kwargs):
    if model.architecture == 'gemma4':
        data = dict(sha=ca.run.digest(prompt.text), positions=len(tokens), seed=kwargs['seed'],
                    roles=[m.role for m in prompt.messages])
        if kwargs['entrypoint'] == 'generate':
            assert model._llm._seed == kwargs['seed']
        else:
            assert kwargs['entrypoint'] == 'create_completion' and model.seed == kwargs['seed']
        data['rendered'] = prompt.text
        guarded_event('frame', **data, memory=asdict(mac_memory()))
    return native_input(model, cancellation, prompt, tokens, metrics, **kwargs)

# Plain create_completion sets the seed on first iteration, after the input
# observer. Check the actual value at sampler construction for all paths.
from llama_cpp import Llama
make_sampler = Llama._init_sampler
def sampler(binding, *args, **kwargs):
    if batch in ('controlled','protected','speech','failure'):
        assert binding._seed == expected_seed
    if batch.startswith('replay'):
        assert binding._seed == integration.worker.replay_seed
    ca.run.emit('sampler', seed=binding._seed, temperature=kwargs.get('temp'), grammar=kwargs.get('grammar') is not None)
    return make_sampler(binding,*args,**kwargs)

# Observe only the public first-token contrast in fraction diagnostics.
# Read two raw digit scores before any penalties or sampler mutation.
real_sample = Llama.sample
def sample(binding, *args, **kwargs):
    if batch=='isolate' and getattr(binding, '_dc_fraction', False):
        binding._dc_samples += 1
        if binding._dc_samples==3:
            idx=kwargs.get('idx')
            row=binding._ctx.get_logits_ith(-1 if idx is None else idx-binding.n_tokens)
            digits=[binding.tokenize(c,add_bos=False,special=False) for c in [b'2',b'5']]
            assert all(len(ids)==1 for ids in digits)
            ca.run.emit('digits', first5_minus_first2=row[digits[1][0]]-row[digits[0][0]])
    return real_sample(binding,*args,**kwargs)

with patch.object(Llama,'sample',sample), patch.object(ca.run, 'emit', guarded_event), patch.object(NativeModel, '_observe_native_input', capture), patch.object(Llama, '_init_sampler', sampler):
    integration.main()
