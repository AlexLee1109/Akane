"""Bounded scheduler telemetry. Never serialize a request, output or exception."""
import logging
from math import isfinite
from uuid import UUID

from app.ai.memory.files import DIAGNOSTICS_FILE, _publish, _read

_LIMIT = 32
_LOG = logging.getLogger(__name__)
DETAIL = {
    'admission_refused': 'Check available memory and other model owners before trying again.',
    'construction_failed': 'Check model files and the Metal runtime before retrying.',
    'memory_pressure': 'Memory pressure interrupted work. Free memory first.',
    'paging_guard': 'Paging exceeded the safe limit. Wait for memory use to settle.',
    'invalid_counters': 'The system could not confirm safe memory readings.',
    'execution_deadline': 'The execution deadline elapsed. Split the task into smaller parts.',
    'reasoning_incomplete': 'Private reasoning ended without a valid boundary.',
    'finding_exhausted': 'The final answer hit its token limit. Request a shorter result.',
    'context_exhausted': 'The authorized task does not fit. Shorten the request.',
    'missing_end_turn': 'The model did not terminate its answer correctly.',
    'malformed_finding': 'The answer failed structured validation. No partial result was used.',
    'native_exception': 'The local model could not finish generation.',
    'user_cancelled': 'The task was cancelled.',
    'foreground_preemption': 'The task stopped to make the foreground available.',
    'shutdown': 'The companion stopped before the task finished.',
    'stale_task': 'The original request or its permitted sources changed.',
    'delivery_failed': 'The result could not be delivered. Check the original conversation.',
    'queue_expired': 'The task expired before a worker was available.',
    'worker_failed': 'The worker failed before a verified result was available.',
}
_ENUMS = {
    'status': {'completed','cancelled','failed'},
    'failure': {*DETAIL, None},
    'termination': {None, 'length', 'stop', 'cancelled', 'failed', 'closed', 'reasoning_limit',
                    'reasoning_timeout', 'reasoning_incomplete'},
    'policy': {'sequential','concurrent_when_admitted','shared','remote','independent'},
    'lease': {'protected','simultaneous','independent','cooperative','blocked','refused',
              'interrupted','idle',None},
    'residency': {'warm','cold','resident','unloaded','unload_failed','ready','unknown',None},
}
_NUMBERS = ('queue_seconds','load_seconds','execution_seconds','reasoning_seconds','finding_seconds',
            'total_seconds','reasoning_tokens','finding_tokens','sampled_tokens','pressure',
            'available_vm_bytes','swap_mib','pageout_mib','available_percent','completed_at')


def _clean(row):
    # Rebuild from a closed schema even when reopening a hand-edited file.
    clean = {key:str(UUID(row[key])) for key in ('task_id','runtime_epoch')}
    for key, choices in _ENUMS.items():
        if row[key] not in choices:
            raise ValueError('Unknown diagnostic state.')
        clean[key] = row[key]
    for key in _NUMBERS:
        n = row.get(key)
        clean[key] = n if type(n) in (int,float) and isfinite(n) and n >= 0 else None
    clean['detail'] = DETAIL.get(clean['failure'])
    return clean


def _classify(entry, reason):
    job, result = entry.job, entry.result
    if job.delivery_error:
        return 'delivery_failed'
    if result.status.value == 'COMPLETED':
        return None
    if result.execution_timed_out:
        return 'execution_deadline'
    origin = getattr(result.cancellation_cause, 'origin', None)
    if origin == 'shutdown':
        return 'shutdown'
    if job.invalidated:
        return 'stale_task'
    if origin == 'foreground_preemption':
        return 'foreground_preemption'
    if result.status.value == 'CANCELLED' and origin != 'native_resource_guard':
        return 'user_cancelled'
    error = result.error or ''
    resource = error.startswith(('L2ResourceError:', 'L2CapacityError:', 'L2LoadTimeout:'))
    if resource or origin == 'native_resource_guard':
        detail = (error + ' ' + reason).lower()
        if 'counter' in detail:
            return 'invalid_counters'
        if 'swap' in detail or 'pageout' in detail:
            return 'paging_guard'
        if 'pressure level' in detail or origin == 'native_resource_guard':
            return 'memory_pressure'
        if 'initialization failed' in detail or error.startswith('L2LoadTimeout:'):
            return 'construction_failed'
        return 'admission_refused'
    if job.acquired_monotonic is None:
        return 'queue_expired'
    if error.startswith('Finding archive failed'):
        return 'delivery_failed'
    if 'stale or mismatched' in error:
        return 'stale_task'
    return entry.failure_stage or 'worker_failed'


def _elapsed(end, start):
    if end is not None and start is not None:
        return round(max(0, end-start), 5)


class TerminalHistory:
    """One writer under the scheduler condition. Replace immutable snapshots on update."""
    def __init__(self, directory, residency, policy):
        self.directory, self.residency, self.policy = directory, residency, policy
        self.rows = ()
        self.writable = True
        try:
            data = _read(directory, DIAGNOSTICS_FILE, limit=65536)
            self.rows = tuple(_clean(row) for row in data['tasks'][-_LIMIT:])
        except FileNotFoundError:
            pass
        except (OSError, TypeError, KeyError, ValueError, AttributeError, OverflowError, RecursionError):
            self.writable = False
            _LOG.warning('Unusable L2 diagnostic history preserved. Recording in memory only.')

    def record(self, entry, now):
        job, result, m = entry.job, entry.result, entry.metrics
        lease, reason = self.residency.decision if job.acquired_monotonic is not None else (None, '')
        failure = _classify(entry, reason)
        previous = result.terminal
        if previous:
            row = _clean(dict(previous, failure=failure))
        else:
            reading = self.residency.last_reading if lease else None
            start = getattr(m, 'started_monotonic', None)
            boundary = getattr(m, 'finding_started_monotonic', None)
            end = getattr(m, 'generator_exit_monotonic', None)
            acquired = job.acquired_monotonic
            row = _clean(dict(
                task_id=str(job.job_id), runtime_epoch=str(job.request.detached.runtime_epoch),
                completed_at=result.completed_at.timestamp(), status=result.status.value.lower(),
                failure=failure, policy=self.policy, lease=lease, residency=entry.residency,
                queue_seconds=_elapsed(acquired if acquired is not None else now, entry.submitted),
                load_seconds=entry.load_seconds, execution_seconds=_elapsed(entry.ended, entry.started),
                total_seconds=_elapsed(now, entry.submitted),
                reasoning_seconds=_elapsed(boundary or end, start) if getattr(m,'reasoning_tokens',None) is not None else None,
                finding_seconds=_elapsed(end, boundary), termination=getattr(m,'finish_reason',None),
                reasoning_tokens=getattr(m,'reasoning_tokens',None), finding_tokens=getattr(m,'finding_tokens',None),
                sampled_tokens=getattr(m,'sampled_tokens',None), pressure=getattr(reading,'pressure',None),
                available_percent=getattr(reading,'available',None), swap_mib=getattr(reading,'swap_mib',None),
                pageout_mib=getattr(reading,'pageout_mib',None), available_vm_bytes=getattr(reading,'available_vm_bytes',None)))
        self.rows = (*[r for r in self.rows if r['task_id'] != row['task_id']], row)[-_LIMIT:]
        if self.writable:
            try:
                _publish(self.directory, DIAGNOSTICS_FILE, {'tasks': self.rows}, None)
            except (ValueError, OSError):
                self.writable = False
                _LOG.warning('L2 diagnostics could not be saved. Recording in memory only.')
        return row
