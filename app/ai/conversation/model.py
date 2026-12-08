"""The local dialogue model boundary; no backend is imported or loaded here."""

from collections.abc import Generator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, Protocol
from uuid import UUID

from .cancellation import CancellationToken

INITIAL_MODEL_FILENAME = "Qwen3.5-9B-Q4_K_M.gguf"


@dataclass(frozen=True, slots=True)
class ChatMessage:
    # Gemma can place per-turn recall and state after the live history.
    role: Literal["system", "user", "assistant", "tool", "reference", "recall", "state", "routing"]
    content: str


@dataclass(frozen=True, slots=True)
class PreparedPrompt:
    messages: tuple[ChatMessage, ...]
    text: str
    tokens: tuple[int, ...]
    max_tokens: int
    stops: tuple[str, ...] = ()
    json_schema: str | None = None
    # Only L1 attaches the validated L3 profile, session, and creation time.
    reuse_scope: tuple[UUID, UUID, datetime] | None = None
    # Actual tokens rendered from fixed application text. Mode changes can
    # reuse only an exact prefix of these IDs. An attachment cannot donate state.
    static_prefix: tuple[int, ...] = ()
    retain_prefix: bool = True
    raw_grammar: str | None = None
    # Optional renderer observations travel with the candidate they describe.
    render_evidence: dict | None = field(default=None, compare=False, repr=False)
    reasoning_tokens: int = 0
    reasoning_seconds: float = 0.0
    bounded_reasoning: bool = False


class ContextBudgetExceeded(ValueError):
    """Identity, current input, and output reservation cannot fit together."""


class DialogueModel(Protocol):
    """One local model, borrowed from its runtime owner.

    The adapter receives a complete prompt for each call and does not own
    conversation history. Calls are serialized by the model's scheduler. Check the
    token before inference and between generated pieces, raising
    GenerationCancelled when cancellation is observed. It must release active
    generation resources when the iterator closes or raises.
    """

    @property
    def model_path(self) -> Path:
        """The explicitly supplied, existing local GGUF file."""
        ...

    @property
    def context_size(self) -> int:
        ...

    def prepare(
        self, messages: tuple[ChatMessage, ...], *, max_tokens: int
    ) -> PreparedPrompt:
        """Render the embedded template and tokenize exactly, without sampling."""
        ...

    def stream(
        self, prompt: PreparedPrompt, *, cancellation: CancellationToken
    ) -> Generator[str, None, None]:
        """Yield visible reply text. Any reused native state must match the current prompt."""
        ...

    def close(self) -> None:
        """Release the model after active generation has stopped."""
        ...

