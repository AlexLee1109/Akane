"""Assemble a reviewable, version-guarded release patch from an eligible fixture."""
import subprocess,sys,tempfile,textwrap
from pathlib import Path
from difflib import unified_diff

D=Path(__file__).resolve().parent
arm=sys.argv[1]
assert arm in ('current','select','unprimed')
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    names=['app/ai/'+f for f in ('conversation/dialogue.py','inference/templates.py','inference/model.py')]
    before={}
    for f in names:
        before[f]=subprocess.check_output(['git','show','d1c37a8:'+f]).decode()
        (root/f).parent.mkdir(parents=True,exist_ok=True)
        (root/f).write_text(before[f])
    subprocess.run(['patch','-s','-F0','-p1','-d',tmp],input=(D/(arm+'.patch')).read_bytes(),check=True)
    d,t,m=[(root/f).read_text() for f in names]

def wrap(s,name):
    import ast
    rhs=s.split(name+' = ',1)[1]
    node=ast.parse(rhs.split('\n\n\ndef ',1)[0],mode='eval')
    value=ast.literal_eval(node)
    body='(\n'+''.join('    '+repr(line)+'\n' for line in textwrap.wrap(value,width=97,drop_whitespace=False,replace_whitespace=False))+')'
    assert ast.literal_eval(body)==value
    return s.replace(rhs,body,1)

# Keep every byte of the tested conditioning, including paragraph breaks.
for field in ('_EXCHANGE','_EXCHANGE_POLICY'):
    start=d.index(field+' = ')
    stop=d.index('\n_EXCHANGE_POLICY',start) if field=='_EXCHANGE' else d.index('\n\n\ndef ',start)
    d=d[:start]+wrap(d[start:stop],field)+d[stop:]
d=d.replace('_local_exchange(request, history)','_local_exchange(request)').replace('def _local_exchange(request):','''def _local_exchange(request):
    """Only ordinary automatic dialogue can use the local speaker frame.

    Evidence, receipts and incomplete turns keep their qualified instructions.
    Do this before fitting so all reservations are measured on the final frame.
    """''')
d=d.replace('        if prompt.messages and prompt.messages[-1] == ChatMessage(\'routing\', EXCHANGE_PREFILL):',"""        exchange = bool(prompt.messages and prompt.messages[-1] == ChatMessage('routing', EXCHANGE_PREFILL))
        if exchange:""")
d=d.replace("'conversation': {'source': 'app/ai/conversation/conversation.md',","""'conversation': {'source': ('app/ai/conversation/dialogue.py' if exchange else
                                                          'app/ai/conversation/conversation.md'),""")
m=m.replace('            self._exchange_verified = bool(profile and profile.reason', '''            # The suspended iterator and single-row logits are binding-specific.
            self._exchange_verified = bool(
                profile and profile.reason''').replace("                                           and self.template_sha256 == '241c50d86bdfe5e43307da87f559cd2416aacd67a8de46c15acc0105ef2200b7')","""                and self.template_sha256 == '241c50d86bdfe5e43307da87f559cd2416aacd67a8de46c15acc0105ef2200b7'
            )""")
m=m.replace("and self.supports_static_prefill and callable(getattr(self._llm, '_init_sampler', None))","""and self.supports_static_prefill
                and callable(getattr(self._llm, '_init_sampler', None))""")
m=m.replace("        settings = {'temp': 0.0} if exchange else _L1_SPOKEN_SAMPLING","""        if exchange and (not self.supports_exchange or not prompt.text.endswith(EXCHANGE_PREFILL)):
            raise ValueError('Unsupported native exchange boundary.')
        settings = {'temp': 0.0} if exchange else _L1_SPOKEN_SAMPLING""")
m=m.replace('                previous = next(','''                # Model speech alone may prime repetition penalties. Literal
                # tokenization prevents historical markup from becoming controls.
                previous = next(''')
m=m.replace('        if (cut <= 0 or tokens[cut:]','        if (cut <= 0 or tokens[cut:]')
m=m.replace('                binding._sampler = binding._init_sampler(**_L1_SPOKEN_SAMPLING)', '''                binding._sampler = binding._init_sampler(**_L1_SPOKEN_SAMPLING)
                if binding._sampler is None:
                    raise ValueError('Could not start native speech sampling.')''')
m=m.replace("                'l1_spoken_sampling':", """                'local_exchange': {'decision_temp': 0.0, 'speech_rng': 'fresh',
                                   'priming': 'PRIME'} if gemma and self.supports_exchange else None,
                'l1_spoken_sampling':""".replace('PRIME',{'current':'previous_opening_12','select':'previous_window','unprimed':'none'}[arm]))
patch=''.join(''.join(unified_diff(before[path].splitlines(True),s.splitlines(True),'a/'+path,'b/'+path)) for path,s in zip(names,[d,t,m]))
(D/(arm+'rc.patch')).write_text(patch)
