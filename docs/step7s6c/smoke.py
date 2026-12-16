"""One guarded L1 residency in a linked archive. Synthetic store, no worker dispatch."""
from contextlib import closing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

with TemporaryDirectory() as tmp:
    root = Path(tmp).resolve()
    os.environ.update(AKANE_NEXT_DATA_DIR=str(root/'memory'), AKANE_DATA_DIR=str(root/'legacy'),
                      AKANE_NEXT_L2_CONCURRENT='false', AKANE_TIMING='false')
    from app.companion.next_adapter import NextCompanion, SETTINGS as cfg, _PROFILE_ID
    from app.ai.background.l2_memory import check_model_holders, mac_memory
    from app.ai.conversation.decisions import DelegateDecision
    from app.ai.prompt_diagnostics import capture_prompt_diagnostics
    from scripts import evaluate_step7s5d as d, evaluate_step7s5g4 as g4
    from scripts.native_step7s5g6 import B, CHAT

    assert cfg.next_auto_delegation and cfg.next_async_delegation and cfg.next_l2_lazy_load
    assert cfg.next_runtime == 'independent' and not cfg.next_l2_concurrent and not cfg.next_l2_remote_url
    assert (cfg.next_l1_context_size, cfg.next_l2_context_size) == (4096, 2048)
    cfg.validate_model_files(headers=True)
    with d.JSONContinuityStore(root/'memory', _PROFILE_ID) as store:
        previous = store.create_session(NextCompanion._session_uuid('reopen'))
        d.publish(store, previous, 'Compare the two fares.', 'Silver saves $2.', public='Silver saves $2.')

    policy, baseline = g4.preflight('L1')
    print('minimum', policy.gemma_entry_bytes, flush=True)
    with closing(NextCompanion()) as app:
        assert app.root.resolve() == root/'memory'
        app.start()
        assert app._native_model.supports_spoken_decisions
        assert app.runtime_status()['l2']['execution_policy'] == 'sequential'
        cases = [('popup', CHAT[0]), ('popup', 'What did I just finish?'), ('direct', CHAT[3]),
                 ('reopen', 'What did you say about Silver?'), ('analysis', B)]
        with app._scheduler.pause_background(cancellation=g4.token()):
            for key, text in cases:
                policy.check(mac_memory(), baseline, foreground=True)
                rid = str(uuid4())
                active = app.reserve(key, rid, include_messages=False, text=text)
                chunks, trace = [], []
                with capture_prompt_diagnostics(request_id=rid, generation_id=active.turn_id,
                        session_id=app._host.session.conversation_id, profile_id=_PROFILE_ID,
                        observer=trace.append, include_exact=True):
                    result = app.run_turn(active, text, skip_memory=False, on_delta=chunks.append)
                native = [e for e in trace if e['stage'] == 'native_input']
                audit = app._host.delegation_status()
                route = 'D' if isinstance(audit['passes'][0]['decision'], DelegateDecision) else 'R'
                reply = result.get('reply', '')
                print(key, route, result['outcome'], [(e['input_token_count'], e['output_reservation']) for e in native],
                      repr(reply), flush=True)
                if task := result.get('task'):
                    stopped = app.task(key, UUID(task['task_id']), cancel=True)
                    assert stopped['status'] == 'cancelled' and not stopped['execution']['inference_started']
                    job = audit['authorized'].request
                    assert job.task == job.source_context[0].text == text and job.request_id == active.turn_id
                    print('exact task, cancelled before dispatch', flush=True)
                assert result['outcome'] == 'completed' and reply.strip() and ''.join(chunks) == reply
                assert app.messages(key)[-1]['content'] == reply
                frame = native[0]['rendered_prompt']
                assert text in frame and native[0]['entrypoint'] == 'generate'
                if key == 'reopen':
                    print('adjacent in native input', 'Accepted.\n\nSilver saves $2.' in frame, flush=True)
                assert not app.runtime_status()['l2']['loaded']
    for role, path in cfg.model_files():
        check_model_holders(path, name=role)
    print('released', mac_memory())
