"""Controlled handlers for test and rehearsal scenarios only."""

from collections.abc import Callable
from contextlib import contextmanager

from app.ai.contracts import ContextRecord, DelegationRequest, DelegationResult
from app.ai.inference.cancellation import CancellationToken, GenerationCancelled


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


@contextmanager
def worker_listener(app):
    import socket
    from threading import Thread
    from time import monotonic, sleep

    import uvicorn

    with socket.create_server(('127.0.0.1', 0)) as sock:
        server = uvicorn.Server(uvicorn.Config(app, log_level='warning', access_log=False))
        worker = Thread(target=server.run, kwargs={'sockets': [sock]})
        port = sock.getsockname()[1]
        worker.start()
        try:
            until = monotonic() + 5
            while not server.started and worker.is_alive() and monotonic() < until:
                sleep(.01)
            if not server.started:
                raise RuntimeError('Loopback worker did not start.')
            yield f'http://127.0.0.1:{port}'
        finally:
            server.should_exit = True
            worker.join(5)
            if worker.is_alive():
                raise RuntimeError('Loopback worker did not shut down.')
