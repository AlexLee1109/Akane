"""One guarded Gemma turn in the vocabulary-linked export. Disposable profile only."""
from contextlib import closing
from datetime import datetime, timezone
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

with TemporaryDirectory() as temp:
    root = Path(temp).resolve()
    os.environ.update(AKANE_NEXT_DATA_DIR=str(root / 'memory'), AKANE_DATA_DIR=str(root / 'legacy'),
                      AKANE_NEXT_L2_CONCURRENT='false', AKANE_TIMING='false')
    from app.companion.next_adapter import NextCompanion, SETTINGS as cfg, _PROFILE_ID
    from app.ai.background.l2_memory import check_model_holders, mac_memory
    from app.ai.prompt_diagnostics import capture_prompt_diagnostics
    from scripts import evaluate_step7s5f as f, evaluate_step7s5g4 as g

    assert cfg.next_auto_delegation and cfg.next_async_delegation and cfg.next_l2_lazy_load
    assert cfg.next_runtime == 'independent' and not cfg.next_l2_concurrent and not cfg.next_l2_remote_url
    assert (cfg.next_l1_context_size, cfg.next_l2_context_size) == (4096, 2048)
    cfg.validate_model_files(headers=True)
    quote = 'My preferred tea is jasmine tea.'
    key, query = 'popup', 'Which tea do I prefer?'
    with f.JSONContinuityStore(root / 'memory', _PROFILE_ID) as store:
        sibling = store.create_session()
        turn = f.append(store, sibling, quote, 'Acknowledged.')
        memories = f.JSONMemoryStore(store)
        proposal = memories.propose(sibling.conversation_id, turn, quote)
        approval = f.MemoryApproval(_PROFILE_ID, proposal.memory_id, 'admit', datetime.now(timezone.utc), True)
        memories.approve(proposal, approval=approval, expected_revision=0)

    policy, baseline = g.preflight('L1')
    print('Gemma admission minimum', policy.gemma_entry_bytes, flush=True)
    with closing(NextCompanion()) as app:
        assert app.root == root / 'memory'
        app.start()
        assert app.runtime_status()['l2']['execution_policy'] == 'sequential'
        with app._scheduler.pause_background(cancellation=g.token()):
            policy.check(mac_memory(), baseline, foreground=True)
            rid = str(uuid4())
            active = app.reserve(key, rid, include_messages=False, text=query)
            chunks, trace = [], []
            with capture_prompt_diagnostics(request_id=rid, generation_id=active.turn_id,
                    session_id=app._host.session.conversation_id, profile_id=_PROFILE_ID,
                    observer=trace.append, include_exact=True):
                result = app.run_turn(active, query, skip_memory=False, on_delta=chunks.append)
            if task := result.get('task'):
                app.task(key, UUID(task['task_id']), cancel=True)
            reply = result.get('reply', '')
            native = [e for e in trace if e['stage'] == 'native_input']
            print('inputs', [(e['input_token_count'], e['output_reservation'],
                              e['rendered_prompt'].count(quote)) for e in native],
                  'outcome', result['outcome'], 'recall', 'jasmine' in reply.lower(),
                  'delegated', bool(task), flush=True)
            assert not app.runtime_status()['l2']['loaded']
            assert result['outcome'] == 'completed' and reply.strip() and ''.join(chunks) == reply
    for role, path in cfg.model_files():
        check_model_holders(path, name=role)
    with f.JSONContinuityStore(root / 'memory', _PROFILE_ID) as store:
        history = store.transcript(NextCompanion._session_uuid(key))
        assert history[-2].text == query and history[-1].text == reply
        assert f.JSONMemoryStore(store).list_active(repair=False).records[0].memory_id == proposal.memory_id
    print('cold reopen and holder release passed', flush=True)
    assert not task and 'jasmine' in reply.lower()
    assert native and native[-1]['rendered_prompt'].count(quote) == 1
