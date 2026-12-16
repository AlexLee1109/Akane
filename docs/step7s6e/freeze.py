"""Run from the D or E archive via python - < freeze.py. Only synthetic data."""
from contextlib import redirect_stdout
from datetime import datetime, timezone
from hashlib import sha256
from io import StringIO
from itertools import count
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import uuid

from scripts import evaluate_step7s5b as b, evaluate_step7s5f as f

when = datetime(2025, 5, 1, tzinfo=timezone.utc)
counter = count(1)
def key():
    return uuid.UUID(int=next(counter))

def snapshot(label, path):
    print(label, sha256(path.read_bytes()).hexdigest())

with TemporaryDirectory() as tmp:
    root = Path(tmp).resolve()
    profile, cid = key(), key()
    f.publish.__globals__['uuid4'] = key
    f.uuid4 = key
    def open_store():
        return b.JSONContinuityStore(root, profile, single_profile=True, clock=lambda: when)
    with open_store() as store:
        snapshot('empty-profile', root/'profile.json')
        session = store.create_session(cid)
        path = root/'sessions'/f'{cid}.json'
        snapshot('new-session', path)
        second = store.create_session(key())
        f.append(store, second, 'Sibling', 'Acknowledged.')
        snapshot('sibling', root/'sessions'/f'{second.conversation_id}.json')
        mem = b.JSONMemoryStore(store)
        m = root/'memories.json'
        snapshot('empty-memory', m)
        def approval(proposal, action):
            return b.MemoryApproval(profile, proposal.memory_id, action, when, True)
        def proposal(text):
            turn = f.append(store, session, text, 'Acknowledged.')
            return mem.propose(cid, turn, text, memory_id=key())
        first = proposal('Blue notebook.')
        mem.approve(first, approval=approval(first, 'admit'), expected_revision=0)
        snapshot('approved', m)
        newer = proposal('Green notebook.')
        mem.supersede(first.memory_id, newer, approval=approval(newer, 'supersede'), expected_revision=1)
        snapshot('superseded', m)
        mem.delete(newer.memory_id, approval=approval(newer, 'delete'), expected_revision=2)
        snapshot('withdrawn', m)
        snapshot('active', path)
        original = path.read_bytes()
        try:
            with patch.object(os, 'replace', side_effect=OSError('interrupted')):
                f.append(store, session, 'Lost', 'Never stored')
        except OSError:
            pass
        assert original == path.read_bytes() and not list(path.parent.glob('*.tmp'))
        snapshot('interrupted', path)
        token = b.TurnCancellationOwner().begin(key())
        for i in range(4):
            f.append(store, session, f'Entry {i}.', 'OK.')
        summaries, limits = b.JSONSummaryStore(store), b.CompactionLimits()
        capture = summaries.capture_segment(cid, max_exchanges=1, limits=limits, cancellation=token)
        candidate = b.SegmentCandidate('Blue notebook.', 1, when, 'fixture', None, 256, 64, b.GenerationInfo(300,64,64,1,2))
        summaries.commit_segment(capture, candidate, checkpoint_id=key(), limits=limits, cancellation=token)
        snapshot('segment', root/'summaries'/f'{cid}.segments.json')
        pending = f.publish(store, session, 'Pending', 'One', deliver=False)
        archive = root/'findings'/f'{cid}.json'
        snapshot('pending', archive)
        f.publish(store, session, 'Consumed', 'Two')
        snapshot('consumed', path)
        other = f.publish(store, session, 'Withdrawn', 'Three', deliver=False)
        f.withdraw_finding(store, other)
        snapshot('withdrawn-finding', archive)
    with open_store() as store:
        session = store.get_session(cid)
        def recover():
            with redirect_stdout(StringIO()):
                return [r.request_id for r, _, _ in f.recover_findings(store, session, key())]
        assert recover() == [pending.request_id]
        snapshot('reopened', path)
        saved = archive.read_bytes()
        for case in ('foreign', 'malformed', 'undated'):
            data = json.loads(saved)
            if case == 'foreign':
                data['conversation_id'] = str(second.conversation_id)
            elif case == 'undated':
                del data['findings'][str(pending.request_id)]['completed_at']
            archive.write_bytes(b'{' if case == 'malformed' else json.dumps(data).encode())
            snapshot(case, archive)
            before = archive.read_bytes()
            assert not recover() and archive.read_bytes() == before
        archive.write_bytes(saved)
        data = json.loads(m.read_bytes())
        for row in data['records']:
            if row.get('deletion'):
                row['deletion'].pop('excluded_turn', None)
        m.write_bytes(json.dumps(data).encode())
        snapshot('legacy-redaction', m)
        assert not b.JSONMemoryStore(store).list_active(repair=False).records

# V1 omits per-source outcomes. V2 preserves them.
if Path('app/ai/memory/compaction.py').exists():
    from app.ai.memory.compaction import SummaryCandidate, SummaryEntry
else:
    from app.ai.continuity.compaction_contracts import SummaryCandidate, SummaryEntry
for version in (1, 2):
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        with open_store() as store:
            session = store.create_session(cid)
            ids = [f.append(store, session, str(i), 'OK') for i in range(3)]
            ss = b.JSONSummaryStore(store)
            prefix = ss.capture(cid, ids[0], limits=limits, cancellation=token, include_diagnostics=version == 2)
            item = SummaryEntry('mixed', 'First exchange.', ('u1', 'a1'))
            candidate = SummaryCandidate((item,), when, 'fixture', None, 256, 64, b.GenerationInfo(300,64,64,1,2))
            ss.commit(prefix, candidate, checkpoint_id=key(), limits=limits, cancellation=token)
            snapshot(f'checkpoint-v{version}', root/'summaries'/f'{cid}.json')
        with open_store() as store:
            assert b.JSONSummaryStore(store).get(cid).schema_version == version
