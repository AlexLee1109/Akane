"""Token-only gates. Never starts an inference context."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from workloads import g, gemma, request, task, qprompt, B, ContextBudgetExceeded

def fit(engine,store,session,label,query):
    req = request(store,session,query,g.token())
    history = engine.recent.context(req.conversation_id,req.context.snapshot)
    try:
        prompt,_ = engine._assemble(req,history)
        print(json.dumps(dict(role='G',ctx=model.context_size,label=label,positions=len(prompt.tokens),
                         history=len(history),amber='amber' in prompt.text,fit=True)))
    except ContextBudgetExceeded:
        print(json.dumps(dict(role='G',ctx=model.context_size,label=label,fit=False)))

with g.b.vocabulary('L1') as model:
    for model.context_size in (4096,8192):
        with TemporaryDirectory() as root, g.b.JSONContinuityStore(Path(root).resolve(),g.PROFILE) as store:
            gemma(store,model,fit,expansion=True)
with g.b.vocabulary('L2') as model:
    for model.context_size in (2048,4096):
        for n in (0,52,88,108):
            query = B if n==0 else task(n)
            prompt=qprompt(model,query)
            print(json.dumps(dict(role='Q',ctx=model.context_size,rows=n,positions=len(prompt.tokens),
                raw=len(model._llm.tokenize(query.encode(),add_bos=False,special=False)),
                private=prompt.reasoning_tokens,final=prompt.max_tokens,seconds=prompt.reasoning_seconds)))
