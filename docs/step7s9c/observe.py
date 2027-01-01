"""Process-local instrumentation of the retained API. Run from the root with PYTHONPATH=."""
import asyncio
import base64
import ctypes
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
from time import monotonic, sleep
from uuid import UUID, uuid4

tier, label = sys.argv[1:]
assert __debug__ and tier in ('A', 'B', 'C') and label.isalnum()
home = tempfile.TemporaryDirectory()
root = Path(home.name).resolve()
os.environ.update(HOME=str(root), AKANE_NEXT_DATA_DIR=str(root/'memory'),
                  AKANE_NEXT_L2_CONCURRENT=str(tier == 'C').lower())
from app import session, server
from app.ai.inference import resources as r, model
from app.ai.speech import tts
import llama_cpp

tts._PREFERENCE = root/'.akane-tts.json'
tts.set_enabled(True)
here = Path(__file__).parent
out = (here/f'{label}.jsonl').open('x')
origin = monotonic()
lock = threading.Lock()
paths = dict(session.SETTINGS.model_files())
mach = ctypes.CDLL('/usr/lib/libSystem.dylib')
task = ctypes.c_uint32.in_dll(mach, 'mach_task_self_')
fault = threading.Event()
stop = threading.Event()


def log(event, **fields):
    with lock:
        data = (ctypes.c_uint64 * 128)()
        n = ctypes.c_uint32(ctypes.sizeof(data)//4)
        assert not mach.task_info(task, 22, data, ctypes.byref(n)) and n.value >= 38
        print(json.dumps(dict(t=round(monotonic()-origin, 5), event=event, rss=data[2],
                              footprint=data[18], compressed=data[15], **fields),
                         default=str, separators=(',', ':')), file=out, flush=True)


def memory(event):
    m = r.mac_memory()
    stats = subprocess.check_output(['/usr/bin/vm_stat'], text=True, close_fds=False)
    pages = {k:int(v) for k,v in re.findall(
        r'^(Pages free|File-backed pages|Anonymous pages|Pages occupied by compressor|Pages stored in compressor|Pageouts|Swapouts):\s+(\d+)', stats, re.M)}
    log(event, **asdict(m), pages=pages, phase=app._residency.phase,
        worker=app._l2.model.snapshot()['lifecycle_state'] if app._l2 else None)
    return m


def watch():
    try:
        while not stop.wait(2):
            m = memory('sample')
            if m.pressure != 1:
                fault.set()
                return
    except Exception:
        fault.set()
        raise


def clear():
    for role, path in paths.items():
        r.check_model_holders(path, name=role)
    log('no_holders')


def preflight(*, foreground_only=False):
    settings = session.SETTINGS
    assert app.root.resolve() == root/'memory' and settings.qualified_local_l2 and settings.deliberate_l2
    assert app.policy.periodic_interval_seconds == 300 and settings.next_l2_idle_unload_seconds == 60
    build = model._supported_binding(llama_cpp)
    assert build == (model._EFFICIENT_LLAMA if tier == 'B' else model._STOCK_LLAMA)
    config = settings.runtime_configuration()
    for key in ('l1_model_path','l2_model_path'):
        config[key] = Path(config[key]).name
    log('config', utc=datetime.now(timezone.utc), tier=tier, settings=config,
        execution=settings.l2_execution_seconds, binding=llama_cpp.__version__, library=build,
        policy=asdict(r.OPTIMIZED_NATIVE_MEMORY), voice=tts.VOICE, speed=tts.SPEED,
        python=sys.version.split()[0])
    clear()
    m = memory('empty')
    p = r.OPTIMIZED_NATIVE_MEMORY
    allocation = p.gemma_allocation_bytes if foreground_only else p.qwen_allocation_bytes
    p.check(m, m, entry=True, allocation_bytes=allocation)
    assert m.free_file_bytes >= (allocation if foreground_only else paths['L2'].stat().st_size)
    assert r.calibrated_host()


def observe():
    native = model.NativeModel
    construct, close, stream = native.__init__, native.close, native._stream
    check = r.NativeMemoryPolicy.check

    def checked(self, reading, baseline, **kw):
        try:
            result = check(self, reading, baseline, **kw)
        except r.L2ResourceError as exc:
            log('guard', reason=str(exc), reading=asdict(reading))
            if not isinstance(exc, r.L2CapacityError):
                fault.set()
            raise
        if kw.get('entry'):
            allocation = kw.get('allocation_bytes')
            log('entry', reading=asdict(reading), allocation=allocation)
            # For protected work require this extra evidence at actual cold
            # admission, once Gemma is released. Never substitute a projected value.
            if allocation == self.qwen_allocation_bytes and (
                    reading.free_file_bytes is None or reading.free_file_bytes < max(paths['L2'].stat().st_size, 6200*2**20)):
                log('insufficient', free_file=reading.free_file_bytes)
                fault.set()
                raise r.L2ResourceError('Observer deferred cold worker at insufficient file headroom.')
        return result

    def opened(self, path, **kw):
        log('construct', name=path.name)
        construct(self, path, **kw)
        self.seed = 42
        llm = self._llm
        log('open', arch=self.architecture, load=self.load_seconds, device=self.device,
            context=self.context_size, lazy=llm.model_params.lazy_mode, rows=llm.context_params.n_outputs_max)
        assert llm.context_params.n_outputs_max == 1 and 'MTL' in self.device

    def closed(self):
        t = monotonic()
        close(self)
        log('close', arch=self.architecture, seconds=monotonic()-t)

    def observed(self, prompt, **kw):
        prefix = None
        if self.architecture == 'gemma4':
            assert len(self._system_tokens) == 753 and prompt.tokens[:753] == self._system_tokens
            prefix = sha256(str(self._system_tokens).encode()).hexdigest()
        log('generate', arch=self.architecture, prefix=prefix, tokens=len(prompt.tokens),
            grammar=bool(prompt.raw_grammar))
        try:
            yield from stream(self, prompt, **kw)
        except ValueError as error:
            log('native_failure', arch=self.architecture, kind=type(error).__name__,
                control=str(error)=='Unexpected native control token in the public reply.')
            raise
        finally:
            m = self.last_metrics
            if m:
                log('exit', arch=self.architecture, metrics=asdict(m), tps=m.decode_tokens_per_second)

    native.__init__, native.close, native._stream = opened, closed, observed
    r.NativeMemoryPolicy.check = checked
    init, synth, run = tts.SpeechStream.__init__, tts.synthesize, app.run_turn

    def speech(self, *args, **kw):
        init(self, *args, **kw)
        put = self._queue.put

        def admit(value):
            if value and value.strip():
                log('segment', depth=self._queue.qsize()+1)
            put(value)
        self._queue.put = admit

    def timed(text):
        t = monotonic()
        samples, rate = synth(text)
        log('synth', wall=monotonic()-t, audio=len(samples)/rate)
        return samples, rate

    def chat(*args, on_delta, **kw):
        parts = []

        def delta(text):
            if not parts:
                log('public')
            parts.append(text)
            on_delta(text)
        result = run(*args, on_delta=delta, **kw)
        log('reply', outcome=result['outcome'], reply=result.get('reply'), task=result.get('task'))
        assert ''.join(parts) == result.get('reply')
        return result

    tts.SpeechStream.__init__, tts.synthesize, app.run_turn = speech, timed, chat


def safe():
    if fault.is_set():
        raise RuntimeError('Stopped on guard or host telemetry')


def until(predicate, timeout):
    end = monotonic()+timeout
    while not predicate():
        safe()
        if monotonic() >= end:
            raise TimeoutError('Condition missed')
        sleep(.1)


def play_overlap_sample(pcm):
    """Play one real mixed-workload chunk through macOS, independently of WebKit."""
    import wave
    sample = root / 'studio.wav'
    with wave.open(str(sample), 'wb') as stream:
        stream.setparams((1, 2, 24000, 0, 'NONE', 'NONE'))
        stream.writeframes(pcm)
    with subprocess.Popen(['/usr/bin/afplay', '-v', '0.2', str(sample)]) as player:
        log('play', duration=len(pcm)/48000)
        deadline = monotonic()+len(pcm)/48000+5
        while player.poll() is None:
            if fault.is_set() or monotonic()>deadline:
                player.terminate()
                break
            sleep(.05)
        log('played', code=player.wait())


async def receive(key, message, **kwargs):
    payload = dict(session_id=key, message=message, request_id=str(uuid4()), **kwargs)
    words, chunks = [], []
    log('send', key=key, message=message, voice=tts.enabled(), **kwargs)
    async for raw in server.stream_events(app, payload):
        e = json.loads(raw)
        if e['type']=='audio':
            pcm = base64.b64decode(e['pcm'], validate=True)
            assert e['rate']==24000 and pcm and len(pcm)%2 == 0 and any(pcm)
            chunks.append(len(pcm)/48000)
            log('pcm', duration=chunks[-1], index=len(chunks))
            if tier=='C' and key=='studio' and len(chunks)==1:
                threading.Thread(target=play_overlap_sample, args=(pcm,)).start()
        if e['type']=='delta':
            if not words:
                log('visible')
            words.append(e['content'])
        if e['type']=='error':
            log('error', message=e['error'], retry=e.get('retry_input'))
            if e.get('retry_input'):
                return None
            raise RuntimeError(e['error'])
    assert e['type']=='done' and ''.join(words)==e['reply'] and bool(chunks)==tts.enabled()
    assert not re.search(r'<[|](?:channel|turn|think)|<[/]?think>|<start_of_turn>', e['reply'])
    log('done', chunks=len(chunks), words=len(words), task='task' in e)
    return e


def say(key, message, **kw):
    safe()
    return asyncio.run(receive(key, message, **kw))


def start():
    app.start()
    assert app.ready and app._residency.experimental == (tier == 'C')
    assert app._residency.policy == r.OPTIMIZED_NATIVE_MEMORY
    assert app._qwen_profile.lazy_input == (tier == 'B') and len(app._l1.model._system_tokens)==753
    log('startup', runtime=app.runtime_status())
    memory('gemma')


app = session.Application()
