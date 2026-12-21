"""Snapshot reuse must never authorize stale content."""
from datetime import datetime, timezone
import os
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.ai.memory.files import _publish
from app.ai.memory.retrieval import _lexical_candidates
from app.ai.memory.storage import CancellationToken, HistoryEntry, JSONContinuityStore


def test_sibling_requires_current_private_bytes(tmp_path):
    sid = uuid4()
    now = datetime.now(timezone.utc)
    with JSONContinuityStore(tmp_path, uuid4(), clock=lambda: now) as store, store._locked():
        doc = store._new_session(sid)
        for _ in range(64):
            turn = uuid4()
            for role in ('user', 'assistant'):
                doc['turns'].append(store._record(HistoryEntry(turn, role, 'melon'), sid, now))
        doc['revision'] = 64
        _publish(store._sessions_dir, str(sid)+'.json', doc, None)
        data, first = store._load(sid, sibling=True)
        data['turns'].clear()
        fresh, second = store._load(sid, sibling=True)
        assert first is second and len(fresh['turns']) == 128
        path, = tmp_path.rglob(str(sid)+'.json')
        info = path.stat()
        path.write_bytes(path.read_bytes().replace(b'melon', b'lemon'))
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
        assert store._load(sid, sibling=True)[1][0].text == 'lemon'
        path.chmod(0o644)
        with pytest.raises(ValueError, match='private'):
            store._load(sid, sibling=True)
        assert not store._sibling_cache
        path.chmod(0o600)
        store._load(sid, sibling=True)
        assert store._sibling_cache
    assert not store._sibling_cache


def test_postings_recheck_scope_and_replacements():
    records = tuple(SimpleNamespace(memory_id=i, status='active', supersedes=55 if i == 7 else None,
                                    content='melon' if i == 9 else 'coffee',
                                    details=SimpleNamespace(topics=('melon',)) if i == 21 else None)
                    for i in range(512))
    allowed = {r.memory_id: r for r in records}
    index = {}

    def candidates():
        return [r.memory_id for r in _lexical_candidates(records, allowed, {'melon'}, index, CancellationToken(uuid4(), Event()))]

    assert candidates() == [7, 9, 21]
    del allowed[9]
    assert candidates() == [7, 21]
    index.update(oversize=True)
    assert candidates() == list(allowed)
