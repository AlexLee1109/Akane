"""From root with PYTHONPATH=. and NODE_PATH pointing to playwright-core."""
import base64, json, os, re, socket, subprocess, sys, threading, time, wave
from pathlib import Path
from types import SimpleNamespace
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, HTMLResponse, FileResponse
import tempfile
store = tempfile.TemporaryDirectory()
os.environ.update(PLAYWRIGHT_BROWSERS_PATH=str(Path.home()/'Library/Caches/ms-playwright'), HOME=str(Path(store.name).resolve()), AKANE_NEXT_DATA_DIR=str(Path(store.name).resolve())+'/memory', AKANE_NEXT_L2_CONCURRENT='false')
from app.server import stream_events, tts, Application

here = Path(__file__).parent
label = sys.argv[1]
cases = {
    'casual': "Hey, it's Akane!",
    'playful': "You beat me again! Best two out of three?",
    'serious': "I'm sorry. Take your time. I'll stay here.",
    'technical': "When the CPU finishes preparing the next block of audio, the browser schedules it against the same clock so the samples stay in order.",
    'price': "Dr. Lee paid $12.50 at 3:15 p.m. for two tickets.",
    'names': "Akane, Yuki and Maya can't meet John on January 3, 2026. Is version 3.14 of the API ready?",
}
web = FastAPI()
tts.enabled = lambda: True
clock = lambda: time.time_ns()/1e6
rows = {}
original = tts.synthesize
push = tts.SpeechStream.push


def observed(self, text):
    if not hasattr(self, 'observed'):
        self.observed = True
        put = self._queue.put

        def admit(value):
            if value:
                row['queue'].append([clock(), value, self._queue.qsize()+1])
            put(value)
        self._queue.put = admit
    push(self, text)


def synth(text):
    t, cpu = clock(), time.process_time()
    samples, rate = original(text)
    end = clock()
    import numpy as np
    nz = np.flatnonzero(abs(samples) > .01)
    assert rate == 24000 and nz.size and np.isfinite(samples).all()
    row['synth'].append(dict(start=t,end=end,cpu_ms=1000*(time.process_time()-cpu),
                             ms=len(samples)/24, head=nz[0]/24, tail=(len(samples)-1-nz[-1])/24))
    return samples, rate


tts.SpeechStream.push = observed
tts.synthesize = synth


class Replay:
    def reserve(self, *args, **kw):
        return SimpleNamespace(previous=[], turn_id='test')

    def run_turn(self, active, message, *, on_delta, **kw):
        for part in re.findall(r'\S+\s*', message):
            time.sleep(.035)
            row.setdefault('first', clock())
            on_delta(part)
        return dict(outcome='completed', reply=message)


@web.get('/')
def page():
    return HTMLResponse('<script src="/voice.js"></script>')


@web.get('/voice.js')
def script():
    return FileResponse('app/ui/static/voice.js')


@web.get('/test/{key}')
def test(key: str):
    async def events():
        global row
        row = rows[key] = dict(queue=[], synth=[], sent=[])
        with wave.open(str(here/f'{label}-{key}.wav'), 'wb') as f:
            f.setparams((1,2,24000,0,'NONE',''))
            async for raw in stream_events(companion,dict(message=cases[key],request_id=key)):
                event = json.loads(raw)
                if event['type']=='audio':
                    row['sent'].append(clock())
                    f.writeframes(base64.b64decode(event['pcm']))
                if event['type']=='done':
                    row['reply'] = event['reply']
                yield raw
            if live:
                metrics = companion._l1.model.last_metrics
                row['native_first_ms'] = metrics.first_token_seconds*1000
                row['generation_ms'] = metrics.total_seconds*1000
    return StreamingResponse(events())


live = label.startswith('live')
companion = Application() if live else Replay()
if live:
    from app.ai.inference import resources
    from app import session
    for role,path in session.SETTINGS.model_files():
        resources.check_model_holders(path,name=role)
    assert companion.root.resolve() == Path(store.name,'memory').resolve()
    companion.start()
    model = companion._l1.model
    assert len(model._system_tokens)==753 and model.context_size==4096
    model.seed = 42
    run = companion.run_turn
    def observe(*args, on_delta, **kw):
        def delta(text):
            row.setdefault('first',clock())
            on_delta(text)
        return run(*args,on_delta=delta,**kw)
    companion.run_turn = observe
    cases = dict(paint='I just started a watercolor of a lighthouse by the sea.',
                 sky='What color would you paint the sky? One sentence.')

with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    server = uvicorn.Server(uvicorn.Config(web,log_level='warning'))
    thread = threading.Thread(target=server.run,kwargs=dict(sockets=[sock]),daemon=True)
    thread.start()
    while not server.started:
        time.sleep(.01)
    try:
        data = subprocess.check_output(['node',here/'client.cjs',str(sock.getsockname()[1]),*cases],timeout=110)
        for key, client in json.loads(data).items():
            assert client.pop('text') == rows[key]['reply']
            rows[key].update(client)
        (here/f'{label}.json').write_text(json.dumps(rows,indent=2)+'\n')
    finally:
        server.should_exit = True
        thread.join()
        if live:
            companion.close()
