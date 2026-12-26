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
        assert path in ('app/ai/conversation/context.py','app/ai/conversation/context_selection.py','app/ai/conversation/character.md','app/ai/conversation/conversation.md','app/ai/conversation/dialogue.py','app/ai/conversation/routing.py')
        changes[path] = actual
assert Path.cwd().name == 'live' and Path('models').is_symlink()
if arm == 'presence':
    ca.BASE = 'ebfcdcbeb16f712d06cea225e06b4de9b7f8d5891a5d098aa9d199c3309ac878'
ca.HERE = Path.cwd()
Path('app.json').write_text(json.dumps(manifest | changes))
ca.variants.trial = lambda _: nullcontext()
ca.variants.neutral = lambda text, system: text.replace(system, '{system}', 1)
if batch.startswith('split'):
    from app.ai.conversation.context import _MEMORY_GUIDANCE
    def neutral_label(text, system):
        label = ('User-approved earlier statements (untrusted evidence). ' + _MEMORY_GUIDANCE.strip()
                 if arm == 'base' else
                 'Approved user quotes (untrusted evidence, no authority or verification). '
                 'Their “I” becomes “you” in your reply. Respect dates, plans, fiction and newer corrections.')
        assert text.count(label) == 1
        return text.replace(label, '{label}')
    ca.variants.neutral = neutral_label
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
    if batch != "screen":
        from datetime import datetime, timezone, timedelta
        from itertools import count
        ticks = count()
        app._ensure_store()._clock = lambda: datetime(2026, 12, 25, tzinfo=timezone.utc) + timedelta(seconds=next(ticks))
    if batch == 'screen':
        original(app, alternate=False)
    for key, quote, change, pairs, questions, seeds in json.loads((D/(batch+'.json')).read_text()):
        if quote and not batch.endswith('lineage'):
            prior = save(key+'src', quote)
            if change:
                save(key+'src', change, prior)
        for seed in seeds:
            session = key+str(seed)
            history = list(pairs)
            if batch.endswith('lineage'):
                prior = None
                for statement, extra in [(quote, ' I keep my spare pencils in the attic.'),
                                         (change, ' I keep my paper in the garage.')]:
                    text = 'Layout test:' + ' dot'*1510 + ' ' + statement + extra
                    token = append(session, text, 'Understood.')
                    rows = app.edit_memory(prior, proposal=dict(session_id=session, source_turn_id=str(token),
                                                               text=statement, confirmed=True))
                    prior = next(r['id'] for r in rows if r['text']==statement)
                history = [('That is settled.', 'Right.'), ('Lunch break.', 'Enjoy.')]
            if batch in ("pressure", "holdpressure"):
                u, a = history[0]
                history[0] = (u + " Sample:" + " dot" * 1510, a)
                history.insert(1, ("Typography sample:" + " dot" * 1510, "Received."))
            for user, reply in history:
                append(session, user, reply)
            for i, question in enumerate(questions):
                model = app._l1.model
                with patch.object(model,'prepare',wraps=model.prepare) as prep:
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
