"""Regression for task status blocked by a mismatched finding archive."""
from datetime import timedelta
from hashlib import sha256
import json
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest

from app.ai.contracts import ContextRecord, ContextSnapshot, DelegationRequest, DetachedBinding, HistoryEntry
from app.ai.continuity.json_store import JSONContinuityStore, _timestamp
from app.ai.continuity.store import ContinuityConflict
from app.ai.continuity.task_findings import archive_finding, recover_findings
from app.ai.conversation.cancellation import CancellationToken
from app.ai.host import ConversationHost
from app.ai.provenance import SourceAttribution


@pytest.mark.parametrize('mismatch', ['session_created_at', 'conversation_id'])
def test_foreign_archive_does_not_block_new_finding(tmp_path, mismatch):
    root = tmp_path / 'state'
    profile_id = uuid4()
    with JSONContinuityStore(root, profile_id) as store:
        session = store.create_session()
        turn = uuid4()
        epoch = uuid4()
        task = 'Calculate the fixture result.'
        user = HistoryEntry(turn, 'user', task, attribution=SourceAttribution('user', f'{turn}:user'))
        store.append_turn(session.conversation_id, user, HistoryEntry(turn, 'assistant', 'I will check.'),
                          expected_revision=0, expected_created_at=session.created_at)
        current = store.get_session(session.conversation_id)
        directory = root / 'profiles' / str(profile_id) / 'findings'
        directory.mkdir(mode=0o700)
        filename = directory / f'{session.conversation_id}.json'
        stale = {'schema_version': 1, 'conversation_id': str(session.conversation_id),
                 'session_created_at': _timestamp(session.created_at), 'findings': {'old': {'private': 'preserve'}}}
        stale[mismatch] = (str(uuid4()) if mismatch == 'conversation_id'
                           else _timestamp(session.created_at - timedelta(seconds=1)))
        raw = json.dumps(stale).encode()
        filename.write_bytes(raw)
        filename.chmod(0o600)
        # Reading a stale archive cannot register its data or mutate the file.
        assert recover_findings(store, current, epoch) == ()
        assert filename.read_bytes() == raw
        request = DelegationRequest(turn, session.conversation_id, turn, task,
            ContextSnapshot(session.conversation_id, 0, profile_id=profile_id),
            source_turn_id=turn, source_context=(ContextRecord(task, (user.source,)),),
            session_created_at=session.created_at,
            detached=DetachedBinding(epoch, sha256(task.encode()).hexdigest()))
        finding = ContextRecord('The result is five.', (SourceAttribution('l2', f'model-generated:{turn}'), user.source))
        cancellation = CancellationToken(turn, Event())
        archive_finding(store, request, finding, cancellation)
        archive_finding(store, request, finding, cancellation)
        preserved = list(directory.glob(f'{session.conversation_id}.orphaned-*.json'))
        assert len(preserved) == 1 and preserved[0].read_bytes() == raw
        archive = json.loads(filename.read_bytes())
        assert archive['conversation_id'] == str(session.conversation_id)
        assert archive['session_created_at'] == _timestamp(session.created_at)
        assert set(archive['findings']) == {str(turn)}
        recovered = recover_findings(store, current, uuid4())
        assert len(recovered) == 1 and recovered[0][0].request_id == turn
        assert recovered[0][1].findings == (finding,)
        assert recover_findings(store, current, epoch) == ()
        assert store.get_session(session.conversation_id).revision == 1


def test_recovery_conflict_does_not_escape_into_live_status():
    session = SimpleNamespace(conversation_id=uuid4(), created_at=object())
    host = SimpleNamespace(_async=True, _recovered_sessions={}, store=object(), runtime_epoch=uuid4(),
                           background_scheduler=Mock())
    with patch('app.ai.host.recover_findings', side_effect=ContinuityConflict('Invalid archived finding.')) as recover:
        ConversationHost.restore_task_findings(host, session)
        ConversationHost.restore_task_findings(host, session)
        assert recover.call_count == 1
    host.background_scheduler.restore_detached.assert_not_called()
    assert host._recovered_sessions[(session.conversation_id, session.created_at)] is None
