"""Run one role per process from a clean export with linked GGUFs. Synthetic fixtures."""
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4


def run(root, role):
    os.environ.update(AKANE_NEXT_DATA_DIR=str(root/'memory'), AKANE_DATA_DIR=str(root/'legacy'),
                      AKANE_NEXT_L2_CONCURRENT='false', AKANE_TIMING='false')
    from app.companion.next_adapter import NextCompanion, SETTINGS as cfg, _PROFILE_ID
    from scripts import evaluate_step7s5g4 as g, evaluate_step7s5f as f
    from scripts.native_step7s5g6 import B, CHAT

    cfg.validate_model_files(headers=True)
    assert cfg.next_l2_lazy_load and cfg.next_auto_delegation and cfg.deliberate_l2
    assert not cfg.next_l2_concurrent and not cfg.next_l2_remote_url
    case = next(x for x in g.cases('dev') if x[0] == 'press-good')
    for name, path in cfg.model_files():
        g.check_model_holders(path, name=name)
    try:
        if role == 'L2':
            g.worker(root, root/'worker', [case])
            row, = map(json.loads, (root/'worker/results.jsonl').read_text().splitlines())
            print({k: row.get(k) for k in ('status','finding','input','private','final','boundary',
                                          'finish','cancel_origin','sha256')})
            assert row['fields']['task'] == case[1] and row['finish'] == 'stop' and row['finding']
            return
        assert role == 'L1'
        # G.4 builds the explicitly synthetic validated receipt with vocabularies only.
        g.prepare(root, [case])
        quote = 'My preferred tea is jasmine tea.'
        with f.JSONContinuityStore(root/'memory', _PROFILE_ID) as store:
            sibling = store.create_session()
            turn = f.append(store, sibling, quote, 'Acknowledged.')
            memory = f.JSONMemoryStore(store)
            proposal = memory.propose(sibling.conversation_id, turn, quote)
            approval = f.MemoryApproval(_PROFILE_ID, proposal.memory_id, 'admit', datetime.now(timezone.utc), True)
            memory.approve(proposal, approval=approval, expected_revision=0)
        policy, first = g.preflight('L1')
        with closing(NextCompanion()) as app:
            assert app.root == root/'memory'
            app.start()
            model = app._native_model
            assert model.supports_spoken_decisions
            with app._scheduler.pause_background(cancellation=g.token()):
                for key, question in [('art', CHAT[0]), ('art', 'What did I just finish?'),
                                      ('identity', 'Who are you?'), ('direct', CHAT[3]),
                                      ('recall', 'Which tea do I prefer?'), ('route', B)]:
                    policy.check(g.mac_memory(), first, foreground=True)
                    model.seed = 320
                    active = app.reserve(key, str(uuid4()), include_messages=False, text=question)
                    chunks = []
                    answer = app.run_turn(active, question, skip_memory=False, on_delta=chunks.append)
                    reply = answer['reply']
                    task = answer.get('task')
                    prompt = app._host.interaction.last_prompt
                    print(key, 'D' if task else 'R', answer['outcome'], model.last_metrics.finish_reason,
                          len(prompt.tokens), sha256(prompt.text.encode()).hexdigest(), repr(reply))
                    if task:
                        stopped = app.task(key, UUID(task['task_id']), cancel=True)
                        assert stopped['status'] == 'cancelled' and not stopped['execution']['inference_started']
                        job = app._host.delegation_status()['authorized'].request
                        assert job.task == job.source_context[0].text == question and job.request_id == active.turn_id
                    assert answer['outcome'] == 'completed' and reply and ''.join(chunks) == reply
                    assert app.messages(key)[-1]['content'] == reply
                policy.check(g.mac_memory(), first, foreground=True)
                model.seed = 320
                with f.JSONContinuityStore(root/'source'/case[0], g.PROFILE) as store:
                    guard = lambda token: g.guard_sequential_work(token, memory_policy=policy, foreground=True)
                    prompt, text, error = g.deliver(store, case[0], model, guard)
                    print('synthetic synthesis', len(prompt.tokens), prompt.max_tokens,
                          sha256(prompt.text.encode()).hexdigest(), model.last_metrics.finish_reason, repr(text), error)
                    assert text and not error and prompt.max_tokens == 384
                assert not app.runtime_status()['l2']['loaded']
        with f.JSONContinuityStore(root/'memory', _PROFILE_ID) as store:
            assert f.JSONMemoryStore(store).list_active(repair=False).records[0].memory_id == proposal.memory_id
            assert store.transcript(NextCompanion._session_uuid('recall'))
    finally:
        for name, path in cfg.model_files():
            g.check_model_holders(path, name=name)
        print('released', g.mac_memory())


with TemporaryDirectory() as tmp:
    run(Path(tmp).resolve(), sys.argv[1])
