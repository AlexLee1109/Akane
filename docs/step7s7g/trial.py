"""Synthetic process only. Preserve F's native checks, cut and public decoder."""
import inspect
import textwrap
from app.ai.inference import model

def install(arm):
    assert arm in ('cue','source','echo')
    if arm=="source": return install_source()
    if arm=="echo": return install_echo()
    cls=model.NativeModel
    spoken=textwrap.dedent(inspect.getsource(cls._sample_spoken))
    exchange=textwrap.dedent(inspect.getsource(cls._exchange_tokens))
    def change(src, before, after):
        assert src.count(before)==1
        return src.replace(before,after)
    # Resume the verified cut before disposing of the detached greedy sampler.
    spoken=change(spoken, 'if exchange:\n', '''if exchange:
            output = self._exchange_tokens(tokens, separator, cancellation, stop_on_cancel, prompt)
            charge = next(output)
''')
    spoken=change(spoken, '        output = self._exchange_tokens(tokens, separator, cancellation, stop_on_cancel)', '        assert charge < prompt.max_tokens - 2')
    spoken=change(spoken,'prompt.max_tokens - 2,','prompt.max_tokens - 2 - (charge if exchange else 0),')
    exchange=change(exchange,'separator, cancellation, stop_on_cancel):','separator, cancellation, stop_on_cancel, prompt):')
    exchange=change(exchange,'    token = separator', '''    token = separator
    if eligible(prompt):
        token,charge = condition(self, prompt, separator, len(tail), cancellation, stop_on_cancel)
        yield charge
    else:
        yield 0''')
    ns=dict(vars(model),eligible=eligible,condition={'cue':cue}.get(arm))
    assert ns['condition']
    exec(spoken+'\n'+exchange,ns)
    cls._sample_spoken=ns['_sample_spoken']
    cls._exchange_tokens=ns['_exchange_tokens']

def eligible(prompt):
    return all(m.role in ('system','user','assistant','tool','routing') for m in prompt.messages)

def cue(owner,prompt,separator,space,cancel,stop):
    b=owner._llm
    ids=lambda s:b.tokenize(s.encode(),add_bos=False,special=True)
    start=ids('<|channel>thought\nMy instinct:')
    end=ids('\n<channel|>')
    assert len(ids('<|channel>'))==len(ids('<channel|>'))==1
    assert len(start)+len(end)+4 <= space and prompt.max_tokens>=16
    feed=[separator,*start]
    draws=0
    for _ in range(4):
        cancel.raise_if_cancelled()
        b.eval(feed)
        cancel.raise_if_cancelled()
        token=b.sample()
        draws+=1
        if stop(None,None):
            cancel.raise_if_cancelled()
        feed=[]
        if token in owner._spoken_stops or owner._spoken_private_token(token) or token==separator:
            break
        feed=[token]
    cancel.raise_if_cancelled()
    b.eval(feed+end[:-1])
    import run
    run.emit('condition',draws=draws,extra=b.n_tokens+1-(len(prompt.tokens)-space))
    return end[-1],draws

def install_source():
    from app.ai.conversation import context,dialogue
    from app.ai.inference.templates import _quote
    original=context._dialogue
    def addressed(system,history,current,application,**kw):
        msgs=original(system,history,current,application,**kw)
        if (dialogue._EXCHANGE_POLICY not in system or any(kw.values()) or len(history)%2
            or any(e.role!=('user' if i%2==0 else 'assistant') or e.outcome!='completed'
                   for i,e in enumerate(history))):
            return msgs
        from dataclasses import replace
        out=list(msgs)
        for i in range(0,len(history)+1,2):
            m=msgs[i+1]
            assert m.role=='user'
            when='says to you now' if i==len(history) else 'said before your reply'
            out[i+1]=replace(m,content=f'Your friend {when} #{i//2+1}: '+_quote(m.content))
        return tuple(out)
    context._dialogue=addressed

def install_echo():
    cls=model.NativeModel
    src=textwrap.dedent(inspect.getsource(cls._sample_spoken))
    where='            output = self._exchange_tokens('
    assert src.count(where)==1
    src=src.replace(where, '            if eligible(prompt):\n                contrast(self,prompt)\n'+where)
    ns=dict(vars(model),eligible=eligible,contrast=contrast)
    exec(src,ns)
    cls._sample_spoken=ns['_sample_spoken']

def contrast(owner,prompt):
    import math
    import run
    binding=owner._llm
    sampler=binding._sampler
    api=owner._grammar_chain_api
    n=api.llama_sampler_chain_n(sampler.sampler)
    last=api.llama_sampler_chain_get(sampler.sampler,n-1)
    assert api.llama_sampler_name(last)==b'dist' and not sampler.custom_samplers
    def literal(m):
        return binding.tokenize(m.content.encode(),add_bos=False,special=False)
    def form(idx):
        return binding.detokenize([idx]).strip().lower()
    current=next(m for m in reversed(prompt.messages) if m.role=='user')
    previous=[m for m in prompt.messages if m.role=='assistant'][-3:]
    heard={form(t) for t in literal(current)[-96:]}
    heard.update(form(t) for m in previous for t in literal(m)[:12])
    heard.discard(b'')
    step=0
    def adjust(ptr):
        nonlocal step
        if step>=8: return
        step+=1
        a=ptr.contents
        if not 1<a.size<=40: return
        logits=[a.data[i].logit for i in range(a.size)]
        top=max(logits)
        mass=[math.exp(v-top) for v in logits]
        echo=[i for i in range(a.size) if form(a.data[i].id) in heard]
        if not echo or len(echo)==a.size: return
        novel=1-sum(mass[i] for i in echo)/sum(mass)
        for i in echo:
            a.data[i].logit-=2*novel
        a.sorted=False
    rng=api.llama_sampler_chain_remove(sampler.sampler,n-1)
    assert rng
    try:
        sampler.add_custom(adjust)
    finally:
        api.llama_sampler_chain_add(sampler.sampler,rng)
    run.emit('contrast',heard=len(heard))
