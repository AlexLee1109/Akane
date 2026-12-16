"""Controlled handlers for test and rehearsal scenarios only."""

from collections.abc import Callable

from app.ai.contracts import ContextRecord, DelegationRequest, DelegationResult
from app.ai.conversation.cancellation import CancellationToken, GenerationCancelled


DelegationHandler = Callable[
    [DelegationRequest, CancellationToken], tuple[ContextRecord, ...]
]


class BackgroundWorker:
    """Runs only a supplied task handler; executing it is an explicit action.

    A handler must observe cancellation. It may not call the dialogue model
    concurrently, emit interaction events, mutate identity, or persist memory.
    """

    def __init__(self, handler: DelegationHandler) -> None:
        self._handler = handler

    def execute(
        self, request: DelegationRequest, *, cancellation: CancellationToken
    ) -> DelegationResult:
        if cancellation.turn_id != request.turn_id:
            raise ValueError("Cancellation token belongs to another turn.")
        try:
            cancellation.raise_if_cancelled()
            findings = self._handler(request, cancellation)
            cancellation.raise_if_cancelled()
            return DelegationResult(
                request.request_id, request.conversation_id, request.turn_id,
                "completed", findings,
            )
        except GenerationCancelled:
            return DelegationResult(
                request.request_id, request.conversation_id, request.turn_id, "cancelled"
            )
        except Exception as error:
            return DelegationResult(
                request.request_id, request.conversation_id, request.turn_id,
                "failed", error=str(error),
            )
