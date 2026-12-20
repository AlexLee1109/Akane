"""One D3 arm in the private, B-instrumented archive only. See VERIFICATION.md."""
import json
import os
from pathlib import Path
import sys

if not __debug__ or len(sys.argv) != 2 or sys.argv[1] not in ("LZ", "ST"):
    raise SystemExit("require one approved D3 case")
case = sys.argv[1]
here = Path(os.environ["D"]).resolve()
assert Path.cwd().name == "base" and not (Path.cwd()/".git").exists()
assert here.parents[1] != Path.cwd() and not (here/(case+".jsonl")).exists()
assert Path("../file_pages").is_file()
os.environ["B_LEDGER"] = str(here/(case+".jsonl"))
sys.argv[1:] = ["application"]
observer = Path("docs/step7s8a/run.py").read_text()
assert "series_at" in observer and "Path('../synthetic')" in observer
observer = observer.replace("Path('../synthetic')", "Path('../synthetic-'+case)")
# Same observer as E. Retain allocation and loader messages, omit extra draw probes.
observer = observer.replace("r'buffer size|KV self", "r'lazy read|enabling prefetch|madvise|buffer size|KV self")
observer = "\n".join(line for line in observer.splitlines()
                     if not line.lstrip().startswith(("later('generation_start'", "later('draw_sample'", "later('after_generation'")))
exec(compile(observer.rsplit("\nmain()",1)[0], "B-observer", "exec"))

from workloads import gemma, request
from app.ai.contracts import ReplyTextDelta

M = 2**20
paths = dict(cfg.model_files())
path = paths["L1"]
spec = json.loads((here/"native.json").read_text())
inventory = json.loads((here/"inventory.json").read_text())
assert lc.__version__ == spec["wheel"]["binding"] == "0.3.38"
assert api.llama_supports_mmap() and api.llama_model_default_params().lazy_mode == api.LLAMA_LAZY_MODE_AUTO
assert {p.name:p.stat().st_size for p in paths.values()} == inventory["models_bytes"]
for name, digest in inventory["working_app_sha256"].items():
    if name.startswith("app/ai/") or name in ("app/session.py","app/config.py","app/server.py"):
        assert sha256(Path(name).read_bytes()).hexdigest() == digest
assert path.name.startswith("gemma-4-") and path.stat().st_size == 4215695776
assert asdict(resources.local_native_memory(paths["L1"], paths["L2"], 4096, 2048)) == json.loads(
    Path("docs/step7s8b/policy-before.json").read_text())
base = resources.UNIFIED_NATIVE_MEMORY
review = replace(base, gemma_allocation_bytes=base.gemma_allocation_bytes+512*M,
                  cold_load_allowance_bytes=base.cold_load_allowance_bytes+512*M)
expected = api.LLAMA_LAZY_MODE_ON if case == "LZ" else api.LLAMA_LAZY_MODE_AUTO
load_original = model._load_with_checkpoints


def select(llama, lib, cancelled, **kw):
    assert Path(kw["model_path"]).resolve() == path.resolve() and kw["use_mmap"]
    if case == "LZ":
        class Explicit(llama):
            def __setattr__(self, name, value):
                if name == "model_params":
                    assert value.lazy_mode == lib.LLAMA_LAZY_MODE_AUTO
                    value.lazy_mode = lib.LLAMA_LAZY_MODE_ON
                super().__setattr__(name, value)
        llama = Explicit
    return load_original(llama, lib, cancelled, **kw)


def present(stage):
    fields = list(map(int, check_output(["../file_pages",str(path)], text=True, timeout=3).split()))
    emit("file_pages",stage=stage,page_bytes=fields[0],total=fields[1],present=fields[2],
         ple_pages=fields[3],ple_present=fields[4])


def application():
    emit("plan", case=case, requested=expected, policy=asdict(review),
         base=inventory["head"], harness=sha256((here/"compare_gemma.py").read_bytes()).hexdigest())
    present("before")
    for role, p in paths.items():
        holders(p, name=role)
    first = resources.mac_memory()
    emit("first_check", memory=asdict(first))
    review.check(first,first, entry=True, minimum_vm_bytes=11000*M)
    time.sleep(2)
    last = resources.mac_memory()
    review.check(last,first, entry=True, minimum_vm_bytes=11000*M)
    scheduler = InferenceScheduler()
    native = None
    try:
        with scheduler.foreground(g.PROFILE,uuid4(),cancellation=g.token()) as lease:
            checkpoint("admission")
            acquired = now()
            native = resources.load_model(Native,path,4096,"L1",guard=resources.guarded_l2_load,
                cancellation=lease,on_abort=lambda:emit("abort"),exact_context=True,name="Gemma L1",
                memory_policy=review,allocation_bytes=review.gemma_allocation_bytes)
            ready = now()
            llm = native._llm
            ptr = llm._ctx.ctx
            dims = [int(fn(ptr)) for fn in (api.llama_n_ctx, api.llama_n_batch, api.llama_n_ubatch,
                                            api.llama_n_threads, api.llama_n_threads_batch)]
            logs = "\n".join(allocations)
            chosen = [l for l in allocations if "lazy read enabled" in l]
            emit("effective", shape=dims, lazy=llm.model_params.lazy_mode, load=llm.model_params.load_mode,
                 selected=chosen, acquire=ready-acquired, vocab=llm.n_vocab(), score_bytes=llm.scores.nbytes)
            assert llm.model_params.lazy_mode == expected and llm.model_params.load_mode == api.LLAMA_LOAD_MODE_MMAP
            assert ("MTL0" in native.device and "offloaded 43/43" in logs
                    and re.search(r"flash_attn\s+= enabled",logs) and "MTL0 compute buffer size" in logs
                    and logs.count("MTL0 KV buffer size") == 2 and "madvise" not in logs)
            assert dims == [4096,512,256,6,6] and llm.context_params.offload_kqv and llm.context_params.op_offload
            assert (len(chosen) == 1 and "per_layer_token_embd.weight" in chosen[0]) if case=="LZ" else not chosen
            with resources.guard_sequential_work(lease,read=resources.mac_memory,memory_policy=review,baseline=first):
                def turn(engine, store, conversation, label, query):
                    lease.raise_if_cancelled()
                    emit("case",label=label)
                    t = now()
                    req = request(store,conversation,query,lease)
                    first_delta, pieces = None, []
                    with closing(engine.stream(req,cancellation=lease)) as events:
                        for event in events:
                            if isinstance(event,ReplyTextDelta):
                                if first_delta is None:
                                    first_delta = now()
                                pieces.append(event.text)
                    lease.raise_if_cancelled()
                    assert type(event).__name__ == "ReplyCompleted" and pieces
                    assert native.last_metrics.finish_reason == "stop"
                    emit("answer",label=label,public="".join(pieces),first_delta=first_delta-t,
                         since_acquisition=first_delta-acquired,elapsed=now()-t)
                    if label in ("short","warm","boxes"):
                        present(label)
                        checkpoint("after_turn",label=label)
                    review.check(resources.mac_memory(),first)
                with Store(root/"work",g.PROFILE) as store:
                    gemma(store,native,turn)
                checkpoint("warm_idle")
    finally:
        try:
            if native is not None:
                native.close()
        finally:
            scheduler.shutdown()
            emit("drained",active=scheduler._active is not None,owners=sorted(live))


with patch.object(model,"_load_with_checkpoints",select):
    main()
assert not denied and not live
emit("complete",case=case)
