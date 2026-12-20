"""7S8F production startup, application lease, synthetic turns and restore. Private export only."""
import json
import os
from pathlib import Path
import sys

case, = sys.argv[1:]
if not __debug__ or case not in ('G1',):
    raise SystemExit('Require registered case ID with assertions enabled')
here = Path(os.environ['D']).resolve()
assert Path.cwd().name == 'base' and not Path('.git').exists() and here.parents[1] != Path.cwd()
assert Path('../file_pages').is_file()
os.environ['B_LEDGER'] = str(here / (case + '.jsonl'))
sys.argv[1:] = ['application']
observer = Path('docs/step7s8a/run.py').read_text()
assert 'series_at' in observer and "Path('../synthetic')" in observer
observer = observer.replace("Path('../synthetic')", "Path('../synthetic-'+case)")
observer = observer.replace("r'buffer size|KV self", "r'n_outputs_max|lazy read|enabling prefetch|madvise|buffer size|KV self")
exec(compile(observer.rsplit("\nmain()", 1)[0], 'B-observer', 'exec'))

from workloads import gemma, request, teacher
from app.ai.contracts import ReplyTextDelta

M = 2**20
paths = dict(cfg.model_files())
path = paths['L1']
inventory = json.loads(Path('docs/step7s8f0/inventory.json').read_text())
assert {p.name:p.stat().st_size for p in paths.values()} == inventory['models_bytes']
assert model._supported_binding(lc) and cfg.next_l1_embedding == 'on'
base = resources.local_native_memory(paths['L1'], paths['L2'], 4096, 2048)
assert asdict(base) == json.loads(Path('docs/step7s8b/policy-before.json').read_text())
review = replace(base, gemma_allocation_bytes=base.gemma_allocation_bytes+512*M,
                 cold_load_allowance_bytes=base.cold_load_allowance_bytes+512*M)


def present(stage):
    page, total, count, ple, hit = map(int,check_output(['../file_pages',str(path)],text=True,timeout=3).split())
    emit('file_pages',stage=stage,page_bytes=page,total=total,present=count,ple_pages=ple,ple_present=hit)


def verify(app, stage, begin):
    status = app.runtime_status()
    native = app._l1.model
    llm = native._llm
    ptr = llm._ctx.ctx
    dims = [int(fn(ptr)) for fn in (api.llama_n_ctx, api.llama_n_batch, api.llama_n_ubatch,
                                    api.llama_n_threads, api.llama_n_threads_batch)]
    logs = '\n'.join(allocations)
    chosen = [line for line in allocations if 'lazy read enabled' in line]
    emit('effective',stage=stage,shape=dims,lazy=llm.model_params.lazy_mode,load=llm.model_params.load_mode,
         selected=chosen,acquire=now()-begin,l1=status['l1'],policy=status['l2']['execution_policy'])
    assert status['l1']['embedding'] == 'on' and status['l2']['execution_policy'] == 'sequential'
    assert llm.model_params.lazy_mode == api.LLAMA_LAZY_MODE_ON and llm.model_params.load_mode == api.LLAMA_LOAD_MODE_MMAP
    assert ('MTL0' in native.device and 'offloaded 43/43' in logs and re.search(r'flash_attn\s+= enabled',logs)
            and 'MTL0 compute buffer size' in logs and logs.count('MTL0 KV buffer size') == 2 and 'madvise' not in logs)
    assert dims == [4096,512,256,6,6] and llm.context_params.offload_kqv and llm.context_params.op_offload
    assert len(chosen) == 1 and 'per_layer_token_embd.weight' in chosen[0]
    assert "enabling prefetch for 'per_layer_token_embd.weight'" in logs


def application():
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
        acquired = now()
        app.start()
        verify(app,'start',acquired)
        answers = []
        with app._host._foreground_lease(uuid4(),g.token()) as lease:
            native = app._l1.model
            prompts = {}
            def turn(engine, store, conversation, label, query):
                lease.raise_if_cancelled()
                emit('case',label=label)
                t = now()
                req = request(store,conversation,query,lease)
                first_delta, pieces = None, []
                with closing(engine.stream(req,cancellation=lease)) as events:
                    for event in events:
                        if isinstance(event,ReplyTextDelta):
                            first_delta = first_delta or now()
                            pieces.append(event.text)
                lease.raise_if_cancelled()
                assert type(event).__name__ == 'ReplyCompleted' and pieces
                assert native.last_metrics.finish_reason == 'stop'
                prompts[label] = engine.last_prompt
                answers.append(''.join(pieces))
                emit('answer',label=label,public=answers[-1],first_delta=first_delta-t,
                     since_acquisition=first_delta-acquired,elapsed=now()-t)
                if label in ('short','warm','boxes'):
                    present(label)
                    checkpoint('after_turn',label=label)
                review.check(resources.mac_memory(),first)
            with Store(root/'work',g.PROFILE) as store:
                gemma(store,native,turn)
            emit('teacher',**teacher(native,prompts['boxes'],'Box 71 contains two blue pens.',lease,api))
            checkpoint('warm_idle')
        assert answers == json.loads(Path('docs/step7s8f0/comparison.json').read_text())['ST']['answers']
        # Pre-borrow worker exit exercises the genuine protected release and restore with no Q load.
        review.check(resources.mac_memory(),first)
        begin = now()
        with app._local_worker_lease(g.token()):
            assert app._l1.model is None and not app._l2.model.ready
            checkpoint('parked')
        assert app.foreground_ready and app._l1.model is not native and not app._l2.model.ready
        verify(app,'restore',begin)
        key = 'popup'
        active = app.reserve(key,'after',include_messages=True,text=AFTER)
        chunks = []
        app.run_turn(active,AFTER,skip_memory=True,on_delta=chunks.append)
        assert chunks and ''.join(chunks)==app.messages(key)[-1]['content']
        emit('followup', public=''.join(chunks))
        present('restored')
        review.check(resources.mac_memory(),first)
    finally:
        app.close()
        emit('drained',owners=sorted(live),ready=app.ready)


with patch.object(resources.LazyL2,'acquire',side_effect=AssertionError('Gemma case excludes Qwen')):
    main()
assert not denied and not live
emit('complete',case=case)
