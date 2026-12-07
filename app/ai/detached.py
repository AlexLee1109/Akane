"""Verify detached task provenance at the worker and receipt boundaries."""

from dataclasses import dataclass

from .background.worker import BackgroundIntelligence
from .continuity.json_store import JSONContinuityStore
from .continuity.task_findings import archive_finding, checked_task_origin, checked_task_pair
from .provenance import SourceAttribution


def committed_origin(store, request):
    if request.supporting_source is None and not request.reasoning_context.recent:
        pair = store.committed_pair(request.conversation_id, request.session_created_at, request.snapshot.revision + 1)
        return checked_task_pair(store, request, pair)
    with store._locked():
        data, entries = store._load(request.conversation_id)
        return checked_task_origin(store, data, entries, request)


def validated_finding(request, result, max_characters):
    expected = (SourceAttribution('l2', f'model-generated:{request.request_id}'),
                *request.evidence_sources)
    if (result is None or result.status != 'completed'
            or (result.request_id, result.conversation_id, result.turn_id) !=
            (request.request_id, request.conversation_id, request.turn_id)
            or len(result.findings) != 1 or result.findings[0].sources != expected
            or not result.findings[0].text.strip() or len(result.findings[0].text) > max_characters):
        raise ValueError('Detached findings do not match the authorized worker source.')
    return result.findings[0]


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
