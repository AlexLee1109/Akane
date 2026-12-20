"""Single stock Gemma control of the exact P1 public synthesis request."""
import os
from pathlib import Path

os.environ.update(AKANE_NEXT_L1_EMBEDDING='auto', AKANE_NEXT_L1_OUTPUTS='stock')
prefix = Path(__file__).with_name('gemma.py').read_text().split('def verify(')[0]
prefix = prefix.replace("('G1',)", "('S1',)").replace("cfg.next_l1_embedding == 'on'", "cfg.next_l1_embedding == 'auto'")
exec(compile(prefix,'observer','exec'))


def application():
    rows = [json.loads(line) for line in (here/'P1.jsonl').read_text().splitlines()]
    assert rows[-1]['event']=='complete'
    frozen, = [r for r in rows if r['event']=='frozen']
    synthetic = Path('../synthetic-P1/public-synthesis.json')
    raw = json.loads(synthetic.read_text())
    assert sha256(raw['text'].encode()).hexdigest()==frozen['digest']
    assert sha256(json.dumps(raw['tokens']).encode()).hexdigest()==frozen['token_digest']
    raw['tokens'] = tuple(raw['tokens'])
    raw['stops'] = tuple(raw['stops'])
    prompt = model.PreparedPrompt(messages=(),**raw)
    assert prompt.max_tokens==384 and not prompt.reasoning_tokens
    emit('plan',case=case,policy=asdict(review),harness=sha256(Path(__file__).read_bytes()).hexdigest(),
         code={str(p):sha256(p.read_bytes()).hexdigest() for p in sorted(Path('app').rglob('*.py'))})
    present('before')
    first = resources.mac_memory()
    emit('first_check',memory=asdict(first))
    review.check(first,first,entry=True,minimum_vm_bytes=11000*M)
    time.sleep(2)
    review.check(resources.mac_memory(),first,entry=True,minimum_vm_bytes=11000*M)
    app = session.Application(native_memory_policy=review)
    assert app.root.resolve().is_relative_to(root)
    try:
        checkpoint('admission')
        app.start()
        status = app.runtime_status()['l1']
        llm = app._l1.model._llm
        assert llm.model_params.lazy_mode == api.LLAMA_LAZY_MODE_AUTO and llm.context_params.n_outputs_max == 0
        assert status['embedding']=='auto' and status['outputs']=='stock'
        assert any('284.51 MiB' in s for s in allocations)
        emit('effective',status=status,token_digest=frozen['token_digest'])
        with app._host._foreground_lease(uuid4(),g.token()) as lease:
            bos, = [b for b in (False,True) if tuple(llm.tokenize(prompt.text.encode(),add_bos=b,special=True)) == prompt.tokens]
            original, = [r['task'] for r in rows if r['event']=='authorized']
            assert prompt.text.count(original) == 3
            for name in ('Q1','P1'):
                target = [json.loads(line) for line in (here/(name+'.jsonl')).read_text().splitlines()]
                task_id, = [r['task'] for r in target if r['event']=='authorized']
                expected, = [r for r in target if r['event']=='input' and r['reserve']==384]
                text = prompt.text.replace(original, task_id)
                assert sha256(text.encode()).hexdigest()==expected['digest'] and expected['seed']==320
                ids = tuple(llm.tokenize(text.encode(),add_bos=bos,special=True))
                assert len(ids)==expected['tokens']
                result = ''.join(app._l1.model.stream(replace(prompt,text=text,tokens=ids),cancellation=lease))
                assert result and app._l1.model.last_metrics.finish_reason=='stop'
                emitted, = [r['public'] for r in target if r['event']=='delivery']
                emit('synthesis',target=name,public=result,same=result==emitted)
                review.check(resources.mac_memory(),first)
            present('after')
            checkpoint('warm_idle')
    finally:
        app.close()
        emit('drained',owners=sorted(live),ready=app.ready)


with patch.object(resources.LazyL2,'acquire',side_effect=AssertionError("No Qwen control load")):
    main()
assert not denied and not live
emit('complete',case=case)
