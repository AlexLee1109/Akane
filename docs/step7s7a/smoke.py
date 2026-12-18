"""Run via python - < docs/step7s7a/smoke.py in a clean model-linked export."""
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import UUID, uuid5

from scripts.native_step7s5g6 import B

def emit(**fields):
    print(json.dumps(fields, ensure_ascii=False), flush=True)

def fingerprint(prompt):
    return sha256(prompt.text.encode()).hexdigest()

with TemporaryDirectory() as tmp:
    data = Path(tmp).resolve()/'synthetic'
    os.environ.update(AKANE_NEXT_DATA_DIR=str(data), AKANE_DATA_DIR=str(data.parent/'legacy'),
                      AKANE_NEXT_L2_CONCURRENT='false', AKANE_TIMING='false')
    from app import session
    from scripts import evaluate_step7s5g4 as g
    policy, first = g.preflight('L1')
    samples = [first]
    saved = {}
    with closing(session.Application()) as app:
        assert app.root == data and not app.settings.next_l2_remote_url and not app.settings.next_l2_concurrent
        app.start()
        model = app._l1.model
        assert model.context_size == 4096 and model.supports_spoken_decisions
        with app._l2.scheduler.pause_background(cancellation=g.token()):
            for i, text in enumerate([
                B, 'Hello', 'What are you doing?', 'Do you like who you are?', 'Who are you?',
                'I made a little cardboard crown for my desk fan. It blew it straight off.',
                'I’m calling that a formal abdication. What would you call it?',
                'Wait, which bit was my idea and which was yours?',
                'What would you put on your own crown?',
                'Back to you for a second. Who am I talking to, really?',
                'Could you take a picture of my desk for me?',
            ]):
                key = 'social' if i else 'popup'
                samples.append(g.mac_memory())
                policy.check(samples[-1], first, foreground=True)
                model.seed = 320 if i < 5 else 947
                turn = uuid5(app._session_uuid(key), text)
                with patch.object(session, 'uuid4', return_value=turn):
                    active = app.reserve(key, str(turn), include_messages=False, text=text)
                pieces = []
                with patch.object(model, 'stream_spoken', wraps=model.stream_spoken) as observe:
                    result = app.run_turn(active, text, skip_memory=False, on_delta=pieces.append)
                    decision = observe.call_args.args[0]
                task = result.get('task')
                if task:
                    app.task(key, UUID(task['task_id']), cancel=True)
                reply = result['reply']
                prompt = app._host.interaction.last_prompt
                emit(question=text, answer=reply, seed=model.seed, route='D' if task else 'R',
                     decision=fingerprint(decision), prompt=fingerprint(prompt), tokens=len(prompt.tokens),
                     reserve=prompt.max_tokens, deltas=len(pieces), outcome=result['outcome'],
                     finish=model.last_metrics.finish_reason)
                assert result['outcome'] == 'completed' and model.last_metrics.finish_reason == 'stop'
                assert ''.join(pieces) == reply == app.messages(key)[-1]['content']
                saved.setdefault(key, []).extend([text, reply])
    with g.b.JSONContinuityStore(data, session._PROFILE_ID) as store:
        for key, expected in saved.items():
            entries = store.transcript(app._session_uuid(key))
            assert [entry.text for entry in entries] == expected
        assert not g.b.JSONMemoryStore(store).list_active().records
    for role, path in session.SETTINGS.model_files():
        g.check_model_holders(path, name=role)
    emit(reopened={k:len(v) for k,v in saved.items()}, released=True, approvals=0,
         peak_pressure=max(s.pressure for s in samples), min_pool=min(s.available_vm_bytes for s in samples),
         swap_growth=max(s.swap_mib for s in samples)-first.swap_mib)
