"""Vocabulary-only capacity checks in a private export. No sampling or task publication."""
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
import json

from app.ai.inference import resources as r
from app.ai.reasoning import findings
from app.ai.reasoning.tasks import BackgroundLimits
from scripts import evaluate_step7s5g4 as g

assert __debug__ and not Path('.git').exists() and Path('models').is_symlink()
check, base = g.preflight('L2')
token = g.token()
with r.guard_sequential_work(token, read=r.mac_memory, memory_policy=check, baseline=base), g.b.vocabulary('L2') as model:
    rows = []
    for n in (3,9,14,21):
        task = 'For each factory give the unit total and compare it with the 75 unit requirement. ' + ' '.join(
            f'Factory {i} makes {i+1} batches of {i+3} units.' for i in range(n))
        text = ' '.join(f'Factory {i} produces {i+1} × {i+3} = {(i+1)*(i+3)} units, '
                       + ('meets' if (i+1)*(i+3)>=75 else 'below') + ' target.' for i in range(n))
        raw = json.dumps({'text':text},ensure_ascii=False)
        assert findings._finding_text(raw,2048)==text
        size = len(model._llm.tokenize(raw.encode(),add_bos=False,special=False))+1
        for cap in (256,384,512):
            limits = BackgroundLimits(max_output_tokens=cap,max_seconds=120)
            p = findings.prepare_automatic_finding(model,task,[SimpleNamespace(text=task)],limits,
                                                   deliberate=True,bounded_reasoning=True)
            assert task in p.text and len(p.tokens)+p.reasoning_tokens+p.max_tokens<=2048
            rows.append(dict(factories=n,cap=cap,prompt=len(p.tokens),private_budget=p.reasoning_tokens,
                             answer_with_terminator=size, fits=size<=cap))
    print(json.dumps(rows))
r.check_model_holders(dict(g.b.SETTINGS.model_files())['L2'])
