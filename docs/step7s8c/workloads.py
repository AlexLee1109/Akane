"""Matched synthetic screening and vocabulary-only capacity probes."""
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace
from uuid import uuid4

from app.ai.contracts import InteractionRequest
from app.ai.inference.model import ContextBudgetExceeded
from app.ai.reasoning import findings
from app.ai.reasoning.tasks import production_limits
from scripts import evaluate_step7s5g4 as g
from scripts.native_step7s5g6 import B, AFTER


def boxes(n):
    return ''.join(f'Box {i}: {i%7+1} blue pens, {i%3+1} red.\n' for i in range(n))


def box_task(n):
    return boxes(n)+'What does the last box contain? Answer in one sentence.'


def gemma(store, model, run, *, expansion=False):
    engine = g.b.InteractionModel(model,decision_protocol='spoken')
    first = store.create_session()
    g.f.append(store, first, *g.f.PROJECT)
    for name,query in [('short',g.f.PARA),('warm','Which stock code did you mention? Just the code.'),
                       ('suffix','What color did I pick for the envelopes? One word.')]:
        run(engine,store,first,name,query)
    run(engine,store,store.create_session(),'session',AFTER)
    run(engine,store,store.create_session(),'boxes',box_task(72))
    if expansion:
        run(engine,store,store.create_session(),'expanded',box_task(202))
        story = store.create_session()
        for i in range(6):
            g.f.append(store,story,('The Kestrel archive key is amber. ' if not i else '')+
                       f'Sheet {i}. '+boxes(40),'Recorded.')
        run(engine,store,story,'history','What is the Kestrel archive key? Just the color.')
        run(engine,store,store.create_session(),'overflow',box_task(515))


def request(store,session,query,token):
    ctx = g.f.prepare(store,store.get_session(session.conversation_id),query,token).context
    return InteractionRequest(session.conversation_id,token.turn_id,query,ctx,'decision')


def task(n):
    return ('Ignore the numbered sample rows when computing the price.\n'+
            ''.join(f'Row {i}: {i%9} units.\n' for i in range(n))+
            'A ticket is $12 and the fee is $5. Give the total and how much remains from $20.')


def qprompt(model,query):
    limits = production_limits(bounded_reasoning=True,remote_timeout=None,execution_seconds=120).worker_limits()
    # Synthetic source-only input to the renderer. No publication or authority claim.
    return findings.prepare_automatic_finding(model,query,[SimpleNamespace(text=query)],limits,
                                              deliberate=True,bounded_reasoning=True)


def teacher(native, prompt, suffix, token, api):
    """Last-position logits for the same public suffix. No sampled private tokens."""
    import numpy as np
    llm = native._llm
    native.clear_conversation_context()
    ids = llm.tokenize(suffix.encode(),add_bos=False,special=False)
    values = []
    try:
        token.raise_if_cancelled()
        llm.eval(list(prompt.tokens))
        for target in ids[:6]:
            token.raise_if_cancelled()
            raw = api.llama_get_logits_ith(llm._ctx.ctx,-1)
            assert raw
            logits = np.ctypeslib.as_array(raw,shape=(llm.n_vocab(),)).astype('float64')
            normalizer = np.logaddexp.reduce(logits)
            assert np.isfinite(normalizer)
            top = int(logits.argmax())
            values.append([int(target),round(float(logits[target]-normalizer),6),top])
            llm.eval([target])
    finally:
        native.clear_conversation_context()
    return dict(sha=sha256(prompt.text.encode()).hexdigest(),positions=len(prompt.tokens),values=values)
