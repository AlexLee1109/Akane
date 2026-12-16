"""Run via python - < ... from the qualified C or D archive root."""
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from uuid import UUID

from app.ai.contracts import ContextRecord, ContextSnapshot, DelegationRequest, DetachedBinding
from app.ai.conversation.cancellation import CancellationToken
from app.ai.host import ConversationHost
from app.ai.provenance import SourceAttribution
from app.companion.next_adapter import NextCompanion

if Path('app/ai/reasoning/tasks.py').exists():
    from app.ai.reasoning.tasks import (AutoDelegationLimits, BackgroundJob, BackgroundLimits,
                                        PRODUCTION_AUTODELEGATION_LIMITS, TaskState)
else:
    from app.ai.background.contracts import BackgroundJob, TaskState
    from app.ai.background.native import BackgroundLimits
    from app.ai.delegation import AutoDelegationLimits, PRODUCTION_AUTODELEGATION_LIMITS

profile, session, turn, epoch = (UUID(int=i) for i in range(1, 5))
now = datetime(2025, 1, 1, tzinfo=timezone.utc)
task = 'bounded   task ' * 10
source = ContextRecord(task, (SourceAttribution('user', f'{turn}:user'),))
request = DelegationRequest(turn, session, turn, task, ContextSnapshot(session, profile_id=profile),
                            source_context=(source,), session_created_at=now, source_turn_id=turn,
                            detached=DetachedBinding(epoch, sha256(task.encode()).hexdigest()))
base = BackgroundJob(turn, profile, request, now, 20, CancellationToken(turn, Event()))
scheduler = SimpleNamespace(get_result=lambda *_: None, background_progress=lambda *_: None)
adapter = SimpleNamespace(_host=ConversationHost, _l2=SimpleNamespace(scheduler=scheduler), _remote=None)
if hasattr(NextCompanion, '_task_data'):
    adapter._task_data = NextCompanion._task_data
rows = [asdict(x) for x in (BackgroundLimits(), AutoDelegationLimits(), PRODUCTION_AUTODELEGATION_LIMITS)]
for state in TaskState:
    for changes in ({}, dict(invalidated=True), dict(delivered_turn_id=turn), dict(load_aborting=True),
                    dict(acquired_monotonic=1), dict(acquired_monotonic=1, cancellation_requested_monotonic=2)):
        job = replace(base, status=state, **changes)
        receipt = job.receipt() if hasattr(job, 'receipt') else ConversationHost._receipt(job)
        rows.append([asdict(receipt), NextCompanion._task_status(adapter, job)])
print(len(rows), sha256(json.dumps(rows, default=str, sort_keys=True).encode()).hexdigest())
