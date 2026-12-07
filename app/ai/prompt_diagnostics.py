"""Opt-in, request-scoped observations of the existing L1 input path."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from inspect import getsource, isfunction, ismethod
import json
from uuid import UUID


def text_fingerprint(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def diagnostic_fingerprint(value) -> str:
    return text_fingerprint(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')))


@lru_cache(maxsize=32)
def _implementation_identity(implementation) -> dict:
    try:
        digest = text_fingerprint(getsource(implementation))
    except (OSError, TypeError):
        digest = None
    return {'name': f'{implementation.__module__}.{implementation.__qualname__}', 'sha256': digest}


def implementation_identity(callable_) -> dict:
    implementation = (callable_.__func__ if ismethod(callable_) else
                      callable_ if isfunction(callable_) or isinstance(callable_, type) else type(callable_))
    return _implementation_identity(implementation)


@dataclass(slots=True)
class _PromptCapture:
    request_id: str
    generation_id: UUID
    session_id: UUID
    profile_id: UUID
    observer: Callable[[dict], None]
    model_sha256: str | None
    include_exact: bool
    pass_index: int = 1
    preparing: bool = False
    prompt: object | None = None
    configuration_sha256: str | None = None
    prompt_mode: str | None = None
    active: bool = True

    def finish_pass(self) -> None:
        self.preparing = False
        self.prompt = None
        self.configuration_sha256 = None
        self.prompt_mode = None
        self.pass_index += 1


_capture: ContextVar[_PromptCapture | None] = ContextVar('prompt_capture', default=None)


@contextmanager
def capture_prompt_diagnostics(*, request_id: str, generation_id: UUID, session_id: UUID, profile_id: UUID,
                               observer: Callable[[dict], None], model_sha256: str | None = None,
                               include_exact: bool = False) -> Iterator[None]:
    """Attach a local observer for one generation. Exact capture is for synthetic evaluators only."""
    scope = _PromptCapture(request_id, generation_id, session_id, profile_id, observer, model_sha256, include_exact)
    token = _capture.set(scope)
    try:
        yield
    finally:
        scope.active = False
        scope.prompt = None
        _capture.reset(token)


def get_prompt_capture(generation_id: UUID, *, session_id: UUID | None = None,
                       profile_id: UUID | None = None) -> _PromptCapture | None:
    scope = _capture.get()
    if (scope is not None and scope.active and scope.generation_id == generation_id
            and (session_id is None or scope.session_id == session_id)
            and (profile_id is None or scope.profile_id == profile_id)):
        return scope
    return None


def preparing_prompt_capture() -> _PromptCapture | None:
    scope = _capture.get()
    return scope if scope is not None and scope.active and scope.preparing else None


def emit_prompt_diagnostic(generation_id: UUID, stage: str, build: Callable[[_PromptCapture], dict],
                           *, session_id: UUID | None = None, profile_id: UUID | None = None) -> None:
    scope = get_prompt_capture(generation_id, session_id=session_id, profile_id=profile_id)
    if scope is not None:
        try:
            details = build(scope)
            scope.observer({
                **details, 'request_id': scope.request_id, 'generation_id': str(generation_id),
                'session_id': str(scope.session_id), 'profile_id': str(scope.profile_id),
                'pass_index': scope.pass_index, 'stage': stage,
            })
        except Exception:
            # Diagnostics have no effect on the inference or persistence path.
            pass
