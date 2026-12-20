"""Single-use local production journey. Execute only in the prepared synthetic export."""
import os
from pathlib import Path
import sys

case, = sys.argv[1:]
if not __debug__ or case not in ('Q1',):
    raise SystemExit("Require registered case ID and assertions")
here = Path(os.environ['D']).resolve()
assert Path.cwd().name == 'base' and not Path('.git').exists() and here.parents[1] != Path.cwd()
os.environ['B_LEDGER'] = str(here / (case + '.jsonl'))
sys.argv[1:] = ['application']
observer = Path('docs/step7s8a/run.py').read_text()
assert 'series_at' in observer and "Path('../synthetic')" in observer
observer = observer.replace("Path('../synthetic')", "Path('../synthetic-'+case)")
observer = observer.replace("r'buffer size|KV self", "r'n_outputs_max|lazy read|enabling prefetch|madvise|buffer size|KV self")
observer = observer.replace("if app.foreground_ready and", "if not denied and app.foreground_ready and")
observer = '\n'.join(line for line in observer.splitlines()
    if not line.lstrip().startswith(("later('generation_start'", "later('draw_sample'", "later('after_generation'")))
exec(compile(observer.rsplit("\nmain()",1)[0], 'B-observer', 'exec'))

from llama_cpp._internals import LlamaBatch
from workloads import qprompt, task, teacher
M = 2**20
paths = dict(cfg.model_files())
assert model._supported_binding(lc) and model._last_row_supported(lc)
base = resources.local_native_memory(paths['L1'], paths['L2'], 4096, 2048)
assert asdict(base) == json.loads(Path('docs/step7s8b/policy-before.json').read_text())
assert cfg.next_l1_embedding == 'on' and cfg.next_l1_outputs == cfg.next_l2_outputs == 'last'
emit('plan',case=case,policy=asdict(base),harness=sha256(Path(__file__).read_bytes()).hexdigest(),
     code={str(p):sha256(p.read_bytes()).hexdigest() for p in sorted(Path('app').rglob('*.py'))})
counts = {}
original_batch = LlamaBatch.set_batch
original_construct = construct
original_observe = observe
original_application = application


def check_batch(self, batch, n_past, logits_all):
    assert not logits_all and batch
    result = original_batch(self,batch,n_past,logits_all)
    assert self.batch.logits[len(batch)-1] and sum(bool(self.batch.logits[i]) for i in range(len(batch))) == 1
    counts[id(self)].append(len(batch))
    return result


def present(stage):
    page,total,count,ple,hit = map(int,check_output(['../file_pages',str(paths['L1'])],text=True,timeout=3).split())
    emit('file_pages',stage=stage,page_bytes=page,total=total,present=count,ple_pages=ple,ple_present=hit)


def construct(self,path,**kw):
    original_construct(self,path,**kw)
    try:
        llm = self._llm
        counts[id(llm._batch)] = []
        ptr = llm._ctx.ctx
        worker = self.architecture == 'qwen35'
        dims = [int(fn(ptr)) for fn in (api.llama_n_ctx, api.llama_n_batch, api.llama_n_ubatch,
                                        api.llama_n_threads, api.llama_n_threads_batch)]
        logs = '\n'.join(allocations)
        pairs = re.findall(r'K \((\w+)\):.*?V \((\w+)\):',logs)
        emit('effective',arch=self.architecture,shape=dims,lazy=llm.model_params.lazy_mode,
             outputs=llm.context_params.n_outputs_max,pairs=pairs,device=self.device)
        assert dims == [2048 if worker else 4096,512,256,6,6]
        assert llm.context_params.offload_kqv and llm.context_params.op_offload
        assert llm.model_params.load_mode==api.LLAMA_LOAD_MODE_MMAP and 'MTL0' in self.device
        assert 'offloaded '+('33/33' if worker else '43/43') in logs and re.search(r'flash_attn\s+= enabled',logs)
        assert 'MTL0 compute buffer size' in logs and len(pairs)==(1 if worker else 2)
        assert all(x.upper()==y.upper()=='Q8_0' for x,y in pairs)
        assert llm.context_params.n_outputs_max == 1 and re.search(r'n_outputs_max += 1$',logs,re.M)
        if worker:
            assert 'MTL0 RS buffer size' in logs and llm.model_params.lazy_mode==api.LLAMA_LAZY_MODE_AUTO
        else:
            assert "enabling prefetch for 'per_layer_token_embd.weight'" in logs
            present('constructed')
    except BaseException:
        self.close()
        raise


def observe(self,prompt,**kw):
    calls = counts[id(self._llm._batch)]
    index = len(calls)
    yield from original_observe(self,prompt,**kw)
    part = calls[index:]
    emit('batch_contract',arch=self.architecture,calls=len(part),largest=max(part,default=0),rows=1)
    if self.architecture=='qwen35' and self.last_metrics.finish_reason=='stop':
        assert (prompt.reasoning_tokens,prompt.reasoning_seconds,prompt.max_tokens)==(1024,72,256)
        # After generation on the same worker thread, still under the same lease and guard.
        check_prompt = qprompt(self,task(52))
        emit('teacher',**teacher(self,check_prompt,'The total is 17 dollars.',kw['cancellation'],api))


def application():
    present('before')
    first = resources.mac_memory()
    emit('first_check',memory=asdict(first))
    base.check(first,first,entry=True,minimum_vm_bytes=12000*M)
    time.sleep(2)
    base.check(resources.mac_memory(),first,entry=True,minimum_vm_bytes=12000*M)
    original_application()


with patch.object(LlamaBatch,'set_batch',check_batch):
    main()
assert not denied and not live
emit('complete',case=case)
