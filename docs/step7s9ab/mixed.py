"""One guarded experimental request. Stop at a shortage or after delivery."""
import json, os, resource, tempfile, time, sys
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4, UUID

protected = "--protected" in sys.argv
temp = tempfile.TemporaryDirectory()
root = Path(temp.name).resolve()
os.environ.update(HOME=str(root), AKANE_NEXT_DATA_DIR=str(root/'memory'),
                  AKANE_NEXT_L2_CONCURRENT='false' if protected else 'true', AKANE_NEXT_L2_IDLE_UNLOAD_SECONDS='60')
from app import session
from app.ai.inference import resources
from app.ai.speech import tts

paths = dict(session.SETTINGS.model_files())
app = session.Application()
assert app.root.resolve() == root/'memory'
clock = time.monotonic
origin = clock()
out = open(sys.argv[1], 'x')


def log(event, **kw):
    print(json.dumps(dict(event=event,t=clock()-origin,peak_rss=resource.getrusage(0).ru_maxrss,
                          cpu=time.process_time(),memory=asdict(resources.mac_memory()),**kw)), file=out, flush=True)


def say(key, text):
    shown, public, audio = [], [], []
    stream = tts.SpeechStream(lambda **data: audio.append(clock()),shown.append)
    start = clock()
    try:
        turn = app.reserve(key,str(uuid4()),include_messages=True,text=text)
        def delta(s):
            public.append(s)
            stream.push(s)
        response = app.run_turn(turn,text,skip_memory=False,on_delta=delta)
        end = clock()
        assert response['outcome']=='completed'
        stream.finish()
        assert ''.join(public)==''.join(shown)==response['reply'] and audio
        log(key, reply=response['reply'], pcm=audio[0]-start,generation=end-start,
            native=None if protected else app._l1.model.last_metrics.first_token_seconds)
        return response.get('task')
    finally:
        stream.stop()


def run():
    for role,path in paths.items():
        resources.check_model_holders(path,name=role)
    app.start()
    assert app.ready and app._residency.experimental != protected and len(app._l1.model._system_tokens)==753
    app._l1.model.seed = 42
    owner = app._l2.model
    paint = 'I just started a watercolor of a lighthouse by the sea.'
    log('start')
    t = clock()
    tts.engine()
    log('engine',seconds=clock()-t)
    if protected:
        delivery(owner, paint)
        return
    say('first',paint)
    say('solo',paint)
    reading = resources.mac_memory()
    if reading.free_file_bytes < paths['L2'].stat().st_size:
        log('shortfall',required=paths['L2'].stat().st_size,observed=reading.free_file_bytes)
        return
    policy = app._residency.policy
    policy.check(reading,reading,entry=True,allocation_bytes=policy.qwen_allocation_bytes)
    delivery(owner, paint)


def delivery(owner, paint):
    task = say('order','In the background, compare five $8 passes with a $45 group ticket and tell me which is cheaper and by how much.')
    job = UUID(task['task_id'])
    deadline = clock()+36
    while clock()<deadline:
        _, m = owner.generation_metrics()
        if m and m.reasoning_tokens and m.sampled_tokens>=8 and not m.generator_exit_monotonic:
            before=m.sampled_tokens
            if protected:
                shown, audio = [], []
                stream = tts.SpeechStream(lambda **data: audio.append(clock()),shown.append)
                start = clock()
                stream.push(paint)
                stream.finish()
                assert ''.join(shown)==paint
                log('replay',pcm=audio[0]-start,decision=app._residency.decision)
            else:
                say('overlap',paint)
            log('progress',before=before,after=m.sampled_tokens,private=m.reasoning_boundary is None)
            assert m.sampled_tokens>before
            break
        time.sleep(.05)
    result = app._l2.scheduler.wait_result(session._PROFILE_ID,job,timeout=135)
    log('result',status=result.status.value,error=str(result.error),owner=owner.snapshot())
    assert result.status.value=='COMPLETED'
    with app._lock:
        assert app._lock.wait_for(lambda: app.task('order',job)['status']=='consumed', timeout=40)
    messages=app.messages('order')
    assert len(messages)==3
    log('delivery',reply=messages[-1]['content'],finding=result.payload.findings[0].text)


try:
    run()
finally:
    app.close()
    log('closed')
