"""Decision-only diagnostics. Reuse actual fixed synthetic frames under a single model lease."""
from pathlib import Path
import json
from contextlib import closing
from dataclasses import asdict
from app.ai.inference.resources import mac_memory
from app.ai.inference.templates import EXCHANGE_PREFILL

D=Path(__file__).resolve().parent
def probe(app, emit, tag):
    model = app._l1.model
    binding = model._llm
    assert model.supports_exchange
    inputs = {}
    for r in map(json.loads,open(D/'base-gate.jsonl')):
        if r['event']=='case':
            key = r['name']
        if r['event']=='frame' and r['roles'][-1]=='routing':
            inputs[key]=r['rendered'].split('<turn|>',1)[1].rsplit('Decision (R or D): ',1)[0]
    header=next(r['rendered'].split('<turn|>',1)[0] for r in map(json.loads,open(D/'echo-route.jsonl')) if r['event']=='frame')
    mappings = json.load(open(D/(tag+'.json')))
    for key, frame in inputs.items():
        report={}
        for name, (suffix, direct, work) in mappings.items():
            def token(text):
                ids = binding.tokenize(text.encode(),add_bos=False,special=False)
                assert len(ids)==1 and binding.detokenize(ids).decode()==text
                return ids[0]
            r,d=token(direct),token(work)
            prompt = binding.tokenize((header+'<turn|>'+frame+suffix).encode(),add_bos=False,special=True)
            assert len(prompt)<3840
            binding.set_seed(320)
            grammar=model._raw_grammar_factory(f'root ::= <[{r}]> <[{model._spoken_ids[1]}]> | <[{d}]>')
            with closing(binding.generate(prompt,temp=0,grammar=grammar)) as it:
                choice=next(it)
                assert choice in (r,d)
                report[name]='D' if choice==d else 'R'
            model._release_sampler()
        emit('probe', key=key, report=report, memory=asdict(mac_memory()))
    model.clear_conversation_context()
