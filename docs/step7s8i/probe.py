"""Bounded 7S8I observer. Use PYTHONPATH=. and an isolated process per case."""
import ctypes
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from contextlib import closing
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter as now, sleep
from uuid import UUID, uuid4

case, mode, helper = sys.argv[1:]
assert __debug__ and case.isalnum() and mode in ('lazy', 'stock', 'graph', 'matched', 'mixed', 'recall', 'qualified')
tmp = tempfile.TemporaryDirectory()
root = Path(tmp.name).resolve()
os.environ.update(HOME=str(root), AKANE_NEXT_DATA_DIR=str(root/'memory'), AKANE_DATA_DIR=str(root/'legacy'),
                  AKANE_NEXT_L2_CONCURRENT='true', AKANE_NEXT_L2_IDLE_UNLOAD_SECONDS='60')
from app import session
from app.ai.inference import resources as r
from app.ai.inference.model import NativeModel, ChatMessage
from app.ai.inference.cancellation import TurnCancellationOwner
from llama_cpp import llama_cpp as api
import llama_cpp

here = Path(__file__).resolve().parent
paths = dict(session.SETTINGS.model_files())
profile = session._PROFILE_ID
libhash = sha256(Path(api._lib._name).read_bytes()).hexdigest()
installed = '59bfc54712707c8df2e3599f9c5a69918bb498edc8b9a2e83b7938f814eccc35'
if mode in ('graph', 'lazy', 'stock'):
    assert libhash == os.environ['I_BUILD_HASH'] and libhash != installed
elif not os.getenv('LLAMA_CPP_LIB_PATH'):
    assert libhash == installed
else:
    from app.ai.inference.model import _EFFICIENT_LLAMA
    assert libhash == _EFFICIENT_LLAMA
assert not os.getenv('AKANE_I_SINGLE') and not os.getenv('AKANE_I_LAZY')
if mode == 'lazy':
    os.environ['AKANE_I_LAZY'] = '1'

out = (here/(case+'.jsonl')).open('x')
start, lock = now(), threading.Lock()
lib = ctypes.CDLL('/usr/lib/libSystem.dylib')
task = ctypes.c_uint32.in_dll(lib, 'mach_task_self_')
info = lib.task_info
info.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]


def emit(event, **fields):
    with lock:
        data = (ctypes.c_uint64 * 128)()
        count = ctypes.c_uint32(ctypes.sizeof(data)//4)
        assert not info(task, 22, data, ctypes.byref(count)) and count.value >= 38
        print(json.dumps(dict(event=event, t=round(now()-start, 6), rss=data[2], physical=data[18],
                              compressed=data[15], **fields), default=str), file=out, flush=True)


def pages(role):
    fields = subprocess.check_output([helper, paths[role]], text=True, timeout=4).split()
    emit('pages', role=role, counts=list(map(int, fields)))


def clear():
    for role, path in paths.items():
        r.check_model_holders(path, name=role)
    emit('clear', reading=asdict(r.mac_memory()))


@api.llama_log_callback
def log(level, text, _):
    line = text.decode(errors='replace').strip() if text else ''
    if re.search('lazy read|use fusion|fusion stats|: - .*: [1-9]|offloaded |n_outputs_max|flash_attn |compute buffer size|graph nodes|graph splits|CPU_Mapped|KV buffer size|RS buffer size|output buffer size', line):
        emit('native', line=line[:240])


def watch():
    check, construct, release = r.NativeMemoryPolicy.check, NativeModel.__init__, NativeModel.close

    query = subprocess.check_output

    def timed_query(args, **kw):
        t = now()
        result = query(args, **kw)
        if args[0] in ('/usr/bin/memory_pressure', '/usr/sbin/sysctl', '/usr/bin/vm_stat'):
            emit('counter', command=args[0], ms=1000*(now()-t))
        return result

    if mode == 'matched':
        subprocess.check_output = timed_query

    def checked(self, reading, baseline, **kw):
        try:
            return check(self, reading, baseline, **kw)
        finally:
            emit('guard', reading=asdict(reading), entry=kw.get('entry', False))

    def opened(self, path, **kw):
        role = 'L1' if path == paths['L1'] else 'L2'
        emit('construct', role=role)
        construct(self, path, **kw)
        self.seed = 42
        llm = self._llm
        assert llm.context_params.n_outputs_max == 1 and 'MTL' in self.device
        assert self.context_size == (4096 if role == 'L1' else 2048)
        emit('open', role=role, device=self.device, seconds=self.load_seconds, context=self.context_size,
             lazy=llm.model_params.lazy_mode, outputs=llm.context_params.n_outputs_max)
        instrument(self, role)

    def closed(self):
        t = now()
        release(self)
        emit('close', role=self.architecture, seconds=now()-t)

    r.NativeMemoryPolicy.check = checked
    NativeModel.__init__, NativeModel.close = opened, closed


def instrument(model, role):
    binding = model._llm
    stream, evaluate, sample = model._stream, binding.eval, binding.sample
    tokenize, prepare = binding.tokenize, model._prepare_context
    draws = []
    sampled = []
    token_ms = 0

    def timed_tokenize(*args, **kw):
        nonlocal token_ms
        t = now()
        result = tokenize(*args, **kw)
        token_ms += 1000*(now()-t)
        return result

    def timed_prepare(prompt):
        t = now()
        result = prepare(prompt)
        emit('prune', role=role, reused=result[1], ms=1000*(now()-t))
        return result

    def timed_eval(tokens):
        t = now()
        evaluate(tokens)
        submitted = now()
        if mode != 'mixed':
            model.synchronize()
        end = now()
        draws.append([len(tokens), 1000*(submitted-t), 1000*(end-submitted), None])

    def timed_sample(*args, **kw):
        t = now()
        result = sample(*args, **kw)
        draws[-1][-1] = 1000*(now()-t)
        sampled.append(result)
        return result

    def observed(prompt, **kw):
        nonlocal token_ms
        draws.clear()
        sampled.clear()
        if role == 'L1':
            assert len(model._system_tokens) == 753 and prompt.tokens[:753] == model._system_tokens
        emit('generation', role=role, tokens=len(prompt.tokens), prompt=sha256(str(prompt.tokens).encode()).hexdigest(),
             token_ms=token_ms, routing=bool(prompt.raw_grammar), retain=prompt.retain_prefix)
        token_ms = 0
        prior = api.llama_perf_context(binding._ctx.ctx).n_reused
        try:
            yield from stream(prompt, **kw)
        finally:
            perf = api.llama_perf_context(binding._ctx.ctx)
            emit('exit', role=role, sample_digest=sha256(str(sampled).encode()).hexdigest(), reused_graphs=perf.n_reused-prior, draws=draws[:4] if mode=='mixed' else draws,
                 metrics=asdict(model.last_metrics), tps=model.last_metrics.decode_tokens_per_second)
            token_ms = 0

    binding.eval, binding.sample, binding.tokenize = timed_eval, timed_sample, timed_tokenize
    model._prepare_context, model._stream = timed_prepare, observed


def solo():
    from app.ai.reasoning.findings import AUTOMATIC_FINDING_SCHEMA
    path = paths['L2']
    prof = NativeModel.native_profile('L2', path, 2048, 'last')
    assert prof.reason == 'qualified'
    policy = r.local_native_memory(paths['L1'], path, 4096, 2048)
    token = TurnCancellationOwner().begin(uuid4())
    pages('L2')
    base = r.mac_memory()
    assert base.free_file_bytes >= path.stat().st_size
    with closing(r.guarded_l2_load(lambda stop: NativeModel(path, context_size=2048, profile=prof, load_cancelled=stop),
                 token, lambda: None, model_path=path, memory_policy=policy, allocation_bytes=policy.qwen_allocation_bytes)) as q:
        with r.guard_sequential_work(token, memory_policy=policy, baseline=base):
            pages('L2')
            prompt = q.prepare((ChatMessage('system', 'Solve concisely.'),
                                ChatMessage('user', 'How many packs of 25 cover 160 people? Explain.')),
                               max_tokens=128, reasoning_tokens=128, reasoning_seconds=20)
            prompt = replace(prompt, json_schema=AUTOMATIC_FINDING_SCHEMA, bounded_reasoning=True)
            for _ in range(2 if mode == 'qualified' else 1):
                text = ''.join(q.stream(prompt, cancellation=token))
                emit('output', text=json.loads(text))
            pages('L2')


def run():
    emit('start', mode=mode, library=libhash, binding=llama_cpp.__version__, flags=api.llama_print_system_info().decode())
    clear()
    watch()
    api.llama_log_set(log, None)
    try:
        if mode in ('lazy', 'stock', 'qualified'):
            solo()
        else:
            from workload import journey
            app = session.Application()
            assert app.root.resolve() == root/'memory'
            try:
                journey(sys.modules[__name__], app)
            finally:
                schedulers = [x.scheduler for x in app._runtimes()]
                app.close()
                assert all(not s._active and not s._background and not (s._thread and s._thread.is_alive()) for s in schedulers)
    finally:
        api.llama_log_set(llama_cpp._logger.llama_log_callback, None)
        clear()


run()
emit('end')
