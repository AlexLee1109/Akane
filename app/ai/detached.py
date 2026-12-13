"""Verify detached task provenance at the worker and receipt boundaries."""

from dataclasses import dataclass

from .background.contracts import validate_finding_text
from .background.worker import BackgroundIntelligence
from .contracts import required_finding_sources
from .continuity.json_store import JSONContinuityStore
from .continuity.task_findings import archive_finding, check_history_sources, checked_task_origin, checked_task_pair


def committed_origin(store, request, *, used=()):
    if not used and request.supporting_source is None and not request.reasoning_context.recent:
        pair = store.committed_pair(request.conversation_id, request.session_created_at, request.snapshot.revision + 1)
        return checked_task_pair(store, request, pair)
    with store._locked():
        data, entries = store._load(request.conversation_id)
        pair = checked_task_origin(store, data, entries, request)
        check_history_sources(store, data, entries, used)
        return pair


def validated_finding(request, result, max_characters):
    if (result is None or result.status != 'completed'
            or (result.request_id, result.conversation_id, result.turn_id) !=
            (request.request_id, request.conversation_id, request.turn_id)
            or len(result.findings) != 1):
        raise ValueError('Detached findings do not match the authorized worker source.')
    finding = result.findings[0]
    validate_finding_text(finding.text, max_characters)
    required = required_finding_sources(request)
    authorized = request.detached.context_sources
    used = finding.sources[len(required):]
    # The native worker may omit optional evidence. A recovered receipt binds
    # exactly the evidence recorded at publication, with no projection to fit.
    expected = tuple(source for source in authorized if source in used) if request.reasoning_context.sources else authorized
    if finding.sources != (*required, *expected):
        raise ValueError('Detached findings do not match the authorized worker source.')
    return finding


@dataclass(frozen=True, slots=True)
class DetachedExecutor:
    store: JSONContinuityStore
    executor: BackgroundIntelligence
    max_result_characters: int

    def commit_finding(self, request, result, cancellation):
        finding = validated_finding(request, result, self.max_result_characters)
        archive_finding(self.store, request, finding, cancellation)

    def execute(self, request, *, cancellation):
        cancellation.raise_if_cancelled()
        committed_origin(self.store, request)
        result = self.executor.execute(request, cancellation=cancellation)
        if result.status == 'completed':
            cancellation.raise_if_cancelled()
            validated_finding(request, result, self.max_result_characters)
            committed_origin(self.store, request)
        return result
