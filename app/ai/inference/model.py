"""The local Metal adapter. Native dependencies are imported only on construction."""

from collections.abc import Callable, Generator
from codecs import getincrementaldecoder
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import datetime
import ctypes
from functools import partial
import hashlib
from math import isfinite
from pathlib import Path
import os
import platform
from secrets import randbits
from stat import S_ISREG
from threading import Lock
from time import perf_counter
from typing import Literal, Protocol
from uuid import UUID

from ..contracts import DelegateDecision
from .cancellation import CancellationToken
from .templates import (
    END_TURN, EXCHANGE_PREFILL, QWEN_THINKING_PREFIX, SPOKEN_DELEGATE, SPOKEN_REPLY_SEPARATOR,
    SPOKEN_REPLY_TOKEN, diagnostic_fingerprint, emit_prompt_diagnostic, format_gemma, get_prompt_capture,
    implementation_identity, preparing_prompt_capture, qwen_protocol, renderer_policy_sha256, reserved_token, text_fingerprint,
)


INITIAL_MODEL_FILENAME = "Qwen3.5-9B-Q4_K_M.gguf"


@dataclass(frozen=True, slots=True)
class ChatMessage:
    # Gemma can place per-turn recall after the live history.
    role: Literal["system", "user", "assistant", "tool", "reference", "recall", "routing"]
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


_SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_STRING = 8
_ARRAY = 9
_METADATA_BYTES = 64 * 1024 * 1024
_METADATA_FIELDS = 4096
_STRING_ARRAY_ITEMS = 2_000_000


ROLE_FAMILY = {'L1': 'gemma4', 'L2': 'qwen35'}


def validate_gguf_files(files):
    """Check file identities before scanning any metadata or allocating native handles."""
    checks = []
    identities = {}
    for role, path, setting in files:
        architectures = tuple(ROLE_FAMILY.values()) if role == 'Shared' else (ROLE_FAMILY[role],)
        label = f'{role} model file {path} (expected {" or ".join(architectures)})'
        hint = f'Set {setting} or the corresponding model path in Runtime Settings.'
        try:
            status = path.stat()
        except (FileNotFoundError, NotADirectoryError):
            raise FileNotFoundError(f'{label} does not exist. {hint}') from None
        except OSError as error:
            raise OSError(f'{label} could not be accessed. {hint}') from error
        if not S_ISREG(status.st_mode):
            raise ValueError(f'{label} is not a regular file. {hint}')
        identity = (status.st_dev, status.st_ino)
        if identity in identities:
            raise ValueError(f'Independent L1 and L2 require distinct GGUF files. '
                             f'{identities[identity]} and {label} resolve to the same file. {hint}')
        identities[identity] = label
        checks.append((path, label, architectures, hint))

    for path, label, architectures, hint in checks:
        try:
            architecture = gguf_architecture(path)
        except OSError as error:
            raise OSError(f'{label} could not be read. {hint}') from error
        except ValueError as error:
            raise ValueError(f'{label} has {error}. {hint}') from error
        if architecture not in architectures:
            reason = ('wrong-role' if architecture in ROLE_FAMILY.values() else 'unsupported')
            raise ValueError(f'{label} has {reason} architecture {architecture!r}. {hint}')


def gguf_architecture(path: Path) -> str:
    with path.open('rb') as stream:
        header = stream.read(8)
        if len(header) != 8 or header[:4] != b'GGUF':
            raise ValueError('invalid GGUF header')
        version = int.from_bytes(header[4:], 'little')
        if version not in (2, 3):
            raise ValueError(f'unsupported GGUF version {version} (expected 2 or 3)')

        remaining = min(os.fstat(stream.fileno()).st_size - len(header), _METADATA_BYTES)

        def consume(size):
            nonlocal remaining
            if size > remaining:
                raise ValueError('truncated GGUF metadata or metadata beyond the inspection limit')
            remaining -= size

        def read(size):
            consume(size)
            value = stream.read(size)
            if len(value) != size:
                raise ValueError('truncated GGUF metadata')
            return value

        def integer(size):
            return int.from_bytes(read(size), 'little')

        def skip(size):
            consume(size)
            stream.seek(size, os.SEEK_CUR)

        read(8)  # Tensor count. The tensor table and payload are outside this preflight.
        fields = integer(8)
        if fields > _METADATA_FIELDS:
            raise ValueError('GGUF metadata field count exceeds the inspection limit')
        architecture = None
        string_items_left = _STRING_ARRAY_ITEMS
        for _ in range(fields):
            key_size = integer(8)
            if not 0 < key_size <= 65535:
                raise ValueError('malformed GGUF metadata key length')
            key = read(key_size)
            if not key.isascii():
                raise ValueError('malformed GGUF metadata key')
            kind = integer(4)
            if key == b'general.architecture':
                if architecture is not None or kind != _STRING:
                    raise ValueError('malformed general.architecture GGUF metadata')
                size = integer(8)
                if not 0 < size <= 128:
                    raise ValueError('malformed general.architecture GGUF metadata')
                value = read(size)
                if not value.isascii():
                    raise ValueError('malformed general.architecture GGUF metadata')
                architecture = value.decode('ascii')
                if not architecture.isprintable() or any(char.isspace() for char in architecture):
                    raise ValueError('malformed general.architecture GGUF metadata')
            elif kind == _STRING:
                skip(integer(8))
            elif kind == _ARRAY:
                item_kind, count = integer(4), integer(8)
                if item_kind in _SCALAR_SIZE:
                    skip(count * _SCALAR_SIZE[item_kind])
                elif item_kind == _STRING:
                    if count > string_items_left:
                        raise ValueError('GGUF metadata string array exceeds the inspection limit')
                    string_items_left -= count
                    if count > remaining // 8:
                        raise ValueError('truncated GGUF string array metadata')
                    for _ in range(count):
                        skip(integer(8))
                else:
                    raise ValueError('unsupported GGUF metadata array type')
            elif kind in _SCALAR_SIZE:
                skip(_SCALAR_SIZE[kind])
            else:
                raise ValueError('unsupported GGUF metadata type')

        if architecture is None:
            raise ValueError('missing general.architecture GGUF metadata')
        return architecture


_THINKING = False
_TEMPERATURE = 0.8
_SAMPLING = {'top_k': 40, 'top_p': 0.95, 'min_p': 0.05, 'repeat_penalty': 1.05}
# Production L1 spoken sampling, independent of reasoning sampling.
_L1_SPOKEN_SAMPLING = {'temp': 0.8, 'top_k': 40, 'top_p': 0.95,
                       'min_p': 0.05, 'repeat_penalty': 1.10}

_QWEN_THINKING_SAMPLING = {'temp': 1.0, 'top_k': 20, 'top_p': .95, 'min_p': 0.0,
                           'repeat_penalty': 1.0, 'presence_penalty': 1.5}
def _checked_grammar(grammar, vocab, api):
    """Reject failed native parsing before the binding can chain a null sampler.

    Use the exposed init/free API and a borrowed valid vocabulary. Completion
    still builds its own sampler; this does not take over or patch that chain.
    """
    sampler = api.llama_sampler_init_grammar(vocab, grammar._grammar.encode(), grammar._root.encode())
    if not sampler:
        raise ValueError('Native grammar initialization failed; constrained generation was not started.')
    try:
        return grammar
    finally:
        api.llama_sampler_free(sampler)


def _metal_device(llama_cpp) -> str:
    """Require an accessible Metal device, rather than a CPU fallback."""
    llama_cpp.llama_backend_init()
    library = llama_cpp._lib
    for name, arguments, result in (
        ("ggml_backend_dev_count", [], ctypes.c_size_t),
        ("ggml_backend_dev_get", [ctypes.c_size_t], ctypes.c_void_p),
        ("ggml_backend_dev_name", [ctypes.c_void_p], ctypes.c_char_p),
        ("ggml_backend_dev_description", [ctypes.c_void_p], ctypes.c_char_p),
    ):
        function = getattr(library, name)
        function.argtypes, function.restype = arguments, result
    for index in range(library.ggml_backend_dev_count()):
        device = library.ggml_backend_dev_get(index)
        name = library.ggml_backend_dev_name(device).decode()
        description = library.ggml_backend_dev_description(device).decode()
        if name.startswith("MTL") and description:
            return f"{name}: {description}"
    raise RuntimeError("No accessible Metal GPU. Run from a terminal with GPU access.")


@dataclass(frozen=True, slots=True)
class NativeProfile:
    """Resolved once per local owner. No GGUF payload reads to determine eligibility."""
    requested_embedding: str
    embedding: str = 'auto'
    reason: str = 'stock'
    identity: tuple | None = None
    requested_outputs: str = 'stock'
    outputs: str = 'stock'
    lazy_input: bool = False
    library_sha256: str | None = None

    def status(self):
        return dict(requested_embedding=self.requested_embedding, embedding=self.embedding,
                    requested_outputs=self.requested_outputs, outputs=self.outputs, profile_reason=self.reason,
                    lazy_input=self.lazy_input, library_sha256=self.library_sha256)


def _identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


_STOCK_LLAMA = '59bfc54712707c8df2e3599f9c5a69918bb498edc8b9a2e83b7938f814eccc35'
_EFFICIENT_LLAMA = '6beebcbd2c69c55ce021cf0b2a975f26a45af2fb4b5f630cec6ed80c07a6be82'


def _verified_library(path):
    with path.open('rb') as stream:
        build = hashlib.file_digest(stream, 'sha256').hexdigest()
    if build not in (_STOCK_LLAMA, _EFFICIENT_LLAMA):
        return None
    for name, digest in (
        ('libggml', 'cc3e0a54ba77ad224e9f3a2e6be29af43a6e1305eef90425f4a7862034e68740'),
        ('libggml-cpu', 'bb1116b87766b8a5d4bff3fbb83484a3bc33282cfd9156557e71668439e0e487'),
        ('libggml-blas', '5357782209d574f0e479c658128ca8851cffbd72b5314f25898d97af07475aed'),
        ('libggml-base', '259e0c68da131c62edc2f7b7ca6a4d7c0d363f14638412737059c6fbc8256506'),
        ('libggml-metal', '1b778c2a6af95b2408397c622f81c4fd8171f477ade3fa0c8ad6444642b572d8'),
    ):
        with path.with_name(name + '.1.dylib').open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                return None
    return build


def _supported_binding(binding):
    """Identify the selected library, including explicit LLAMA_CPP_LIB_PATH overrides."""
    if binding.__version__ != '0.3.38':
        return None
    api = binding.llama_cpp
    path = Path(api._lib._name)
    build = _verified_library(path)
    if (build and api.llama_supports_mmap() and api.LLAMA_LAZY_MODE_ON == 2
            and api.llama_model_default_params().lazy_mode == api.LLAMA_LAZY_MODE_AUTO == 1):
        return build
    return None


def _verified_binding_files(directory):
    for name, digest in (
        ('llama.py', '2e6cf4e2b1ed5ae04ecc57679c04240e0ef5bcec8932d07e068cc25fae05a2e0'),
        ('_internals.py', '349a1794a0061685ce1ad52e38aba0c9906a7907e83df1167cf36bfbbba0dd58'),
        ('llama_cpp.py', 'c7b8198ab2967476058c8b87f56fcf9be7ac20aab04fa58cd4917f72d64353d1'),
    ):
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            return False
    return True


def _last_row_supported(binding):
    # Only this text eval path has a verified single last-logits flag per submitted batch.
    try:
        if not _verified_binding_files(Path(binding.__file__).parent):
            return False
        params = binding.llama_cpp.llama_context_default_params()
        return params.n_seq_max == 1 and params.n_outputs_max == 0
    except (OSError, AttributeError):
        return False


_LAYOUTS = {
    'L1': ('gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf', 4096, 4215695776, 15822944,
           '50416df3c5b78c6d98dc9996cf87b30f64cdb13cdfc01ad7e89f95a25a8c9c44'),
    'L2': (INITIAL_MODEL_FILENAME, 2048, 5680522464, 10968288,
           'c2515f5348a9a29303199c28105682892c490aff4b8e26cebb062b1caed8a2e1'),
}


def _verified_layout(role, path, context):
    name, size, length, offset, expected = _LAYOUTS[role]
    identity = _identity(path)
    if context == size and identity[2] == length and path.name == name:
        with path.open('rb') as stream:
            if hashlib.sha256(stream.read(offset)).hexdigest() == expected:
                return identity
    return None


def select_local_library(settings):
    """Select only before the first binding import. Explicit paths remain caller-owned."""
    import sys
    from importlib import metadata, util

    selection = os.environ.get('AKANE_NATIVE_RUNTIME', 'auto')
    if selection not in ('auto', 'stock'):
        raise ValueError('AKANE_NATIVE_RUNTIME must be auto or stock.')
    if selection == 'stock':
        if 'LLAMA_CPP_LIB_PATH' in os.environ:
            raise ValueError('Unset LLAMA_CPP_LIB_PATH for explicit stock selection.')
        binding = sys.modules.get('llama_cpp')
        if binding is not None and _supported_binding(binding) != _STOCK_LLAMA:
            raise RuntimeError('Stock selection requires a fresh process with the verified stock binding.')
        return
    if ('LLAMA_CPP_LIB_PATH' in os.environ or 'llama_cpp' in sys.modules
            or not settings.qualified_local_l2 or not settings.deliberate_l2
            or not 120 <= settings.l2_execution_seconds <= 144
            or (settings.next_l1_embedding, settings.next_l1_outputs, settings.next_l2_outputs)
            != ('on', 'last', 'last')):
        return
    directory = settings.project_root / 'native' / '7s8i' / 'lib'
    try:
        if (sys.platform != 'darwin' or platform.machine() != 'arm64'
                or (directory / 'libllama.so').exists()
                or _verified_library(directory / 'libllama.dylib') != _EFFICIENT_LLAMA
                or metadata.version('llama-cpp-python') != '0.3.38'
                or not _verified_binding_files(Path(util.find_spec('llama_cpp').origin).parent)
                or not _verified_layout('L1', settings.next_l1_model_path, settings.next_l1_context_size)
                or not _verified_layout('L2', settings.next_l2_model_path, settings.next_l2_context_size)):
            return
    except (OSError, AttributeError, ImportError, TypeError):
        return
    os.environ.setdefault('LLAMA_CPP_LIB_PATH', str(directory))


def native_profile(role, path, context, outputs, *, embedding='auto'):
    if (role not in _LAYOUTS or embedding not in ('auto', 'on') or outputs not in ('stock', 'last')
            or role == 'L2' and embedding != 'auto'):
        raise ValueError('Invalid native text profile.')
    if embedding == 'auto' and outputs == 'stock':
        return NativeProfile(embedding)
    import llama_cpp
    try:
        if identity := _verified_layout(role, path, context):
            if build := _supported_binding(llama_cpp):
                if outputs == 'last' and not _last_row_supported(llama_cpp):
                    return NativeProfile(embedding, embedding, 'unsupported_batch', identity, outputs)
                return NativeProfile(embedding, embedding, 'qualified', identity, outputs, outputs,
                                     lazy_input=role == 'L2' and build == _EFFICIENT_LLAMA,
                                     library_sha256=build)
            return NativeProfile(embedding, reason='unsupported_binding', requested_outputs=outputs)
    except (OSError, AttributeError):
        return NativeProfile(embedding, reason='unverified', requested_outputs=outputs)
    return NativeProfile(embedding, reason='unsupported_artifact', requested_outputs=outputs)


def _require_text_batch(llm):
    ctx = llm.context_params
    if (llm._logits_all or llm.draft_model is not None or ctx.embeddings
            or ctx.n_seq_max != 1 or ctx.n_outputs_max != 1):
        raise ValueError('Single-output inference requires single-sequence last-logits text batches.')


def _load_with_checkpoints(llama, api, cancelled, *, profile=None, **kwargs):
    """Install per-instance callbacks in the pinned llama-cpp-python constructor."""
    last_only = profile is not None and profile.outputs == 'last'
    if last_only and (kwargs.get('logits_all') or kwargs.get('embedding') or kwargs.get('draft_model') is not None):
        raise ValueError('Incompatible request for single-output inference.')
    active_check = [cancelled]

    def stopping():
        check = active_check[0]
        return check is not None and check()

    progress = api.llama_progress_callback(lambda _progress, _data: not stopping())
    abort = api.ggml_abort_callback(lambda _data: stopping())

    class GuardedLlama(llama):
        def eval(self, tokens):
            if last_only:
                _require_text_batch(self)
            return super().eval(tokens)

        def __setattr__(self, name, value):
            if name == 'model_params':
                value.progress_callback = progress
                if profile is not None and (profile.embedding == 'on' or profile.lazy_input):
                    value.lazy_mode = api.LLAMA_LAZY_MODE_ON
            elif name == 'context_params':
                value.abort_callback = abort
                if last_only:
                    if value.n_outputs_max != 0 or value.n_seq_max != 1:
                        raise ValueError('Unexpected native context defaults.')
                    value.n_outputs_max = 1
            super().__setattr__(name, value)
            # In the pinned binding _model is assigned before creating the context.
            if name in ('model_params', '_model', '_ctx'):
                if checkpoint := getattr(active_check[0], 'checkpoint', None):
                    checkpoint(name)
                if stopping():
                    raise RuntimeError('Native L2 initialization stopped at an allocation checkpoint.')

    instance = GuardedLlama.__new__(GuardedLlama)
    try:
        instance.__init__(**kwargs)
        if last_only:
            _require_text_batch(instance)
        api.llama_set_abort_callback(instance._ctx.ctx, api.ggml_abort_callback(), None)
    except BaseException:
        if hasattr(instance, '_stack'):
            instance.close()
        raise
    finally:
        active_check[0] = None
    return instance


@dataclass(slots=True)
class GenerationMetrics:
    prompt_tokens: int
    output_reservation: int
    sampled_tokens: int = 0
    first_token_seconds: float | None = None
    first_text_seconds: float | None = None
    total_seconds: float = 0.0
    finish_reason: str = "closed"
    started_monotonic: float | None = None
    last_checkpoint_monotonic: float | None = None
    generator_exit_monotonic: float | None = None
    reused_prompt_tokens: int = 0
    reasoning_tokens: int | None = None
    reasoning_closed: bool = False
    finding_tokens: int | None = None
    reasoning_boundary: str | None = None
    finding_started_monotonic: float | None = None

    @property
    def decode_tokens_per_second(self) -> float | None:
        if self.first_token_seconds is None or self.sampled_tokens < 2:
            return None
        elapsed = self.total_seconds - self.first_token_seconds
        return (self.sampled_tokens - 1) / elapsed if elapsed > 0 else None


class NativeModel:
    _channel_opener: int | None = None
    supports_independent_overlap = False
    native_profile = staticmethod(native_profile)
    requires_exclusive_local_memory = True
    turns = None

    def __init__(self, model_path: Path, *, context_size: int = 4096,
                 load_cancelled: Callable[[], bool] | None = None, profile: NativeProfile | None = None,
                 turns=None) -> None:
        self.turns = turns
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        from llama_cpp import Llama, LlamaGrammar, StoppingCriteriaList, llama_cpp
        from llama_cpp.llama_chat_format import Jinja2ChatFormatter

        self.system_info = llama_cpp.llama_print_system_info().decode()
        if platform.system() != "Darwin" or "MTL" not in self.system_info:
            raise RuntimeError("A Metal-enabled llama-cpp-python build is required.")
        if not llama_cpp.llama_supports_gpu_offload():
            raise RuntimeError("The native backend cannot offload to Metal.")
        self.device = _metal_device(llama_cpp)
        self.model_path = model_path.resolve()
        self._slot = Lock()
        self._vocabulary = Lock()
        self._vocabulary_closed = False
        self._stopping_criteria = StoppingCriteriaList
        self.seed: int | None = None
        self.last_metrics: GenerationMetrics | None = None
        started = perf_counter()
        if profile and profile.identity is not None:
            if load_cancelled is None or _identity(self.model_path) != profile.identity:
                raise RuntimeError('Native profile requires a guarded load of the verified file.')
        load = Llama if load_cancelled is None else partial(
            _load_with_checkpoints, Llama, llama_cpp, load_cancelled, profile=profile)
        self._llm = load(
            model_path=str(self.model_path), n_ctx=context_size,
            n_gpu_layers=-1, flash_attn=True, offload_kqv=True, op_offload=True,
            type_k=llama_cpp.GGML_TYPE_Q8_0, type_v=llama_cpp.GGML_TYPE_Q8_0,
            n_batch=512, n_ubatch=256, n_threads=6, n_threads_batch=6,
            use_mmap=True, verbose=False,
        )
        try:
            # The vocabulary is borrowed for this owner's lifetime. Capturing the
            # owner here would retain the closed binding and its Python buffers.
            vocab = self._llm._model.vocab
            if profile and (profile.embedding == 'on' or profile.lazy_input) and (
                    self._llm.model_params.lazy_mode != llama_cpp.LLAMA_LAZY_MODE_ON
                    or self._llm.model_params.load_mode != llama_cpp.LLAMA_LOAD_MODE_MMAP):
                raise RuntimeError('The model did not retain the required lazy mmap parameters.')
            self._grammar_factory = lambda schema: _checked_grammar(
                LlamaGrammar.from_json_schema(schema, verbose=False), vocab, llama_cpp,
            )
            self._raw_grammar_factory = lambda grammar: _checked_grammar(
                LlamaGrammar.from_string(grammar, verbose=False), vocab, llama_cpp,
            )
            chain_calls = ('llama_sampler_chain_n', 'llama_sampler_chain_get', 'llama_sampler_chain_remove',
                           'llama_sampler_name', 'llama_sampler_free')
            self._grammar_chain_api = llama_cpp if all(callable(getattr(llama_cpp, name, None))
                                                       for name in chain_calls) else None
            template = self._llm.metadata.get("tokenizer.chat_template")
            if not template:
                raise RuntimeError("The GGUF has no embedded chat template.")
            family = self._llm.metadata.get("general.architecture")
            if family not in ROLE_FAMILY.values():
                raise RuntimeError(f"Unsupported GGUF architecture: {family!r}.")

            def special(token_id: int) -> str:
                return self._llm.detokenize([token_id], special=True).decode() if token_id >= 0 else ""

            formatter = Jinja2ChatFormatter(
                template, eos_token=special(self._llm.token_eos()),
                bos_token=special(self._llm.token_bos()),
            )
            self.spoken_token_grammar = None
            self._qwen_reasoning = None
            if family == "gemma4":
                end_turn = self._llm.tokenize(END_TURN.encode(), add_bos=False, special=True)
                if (len(end_turn) != 1 or special(end_turn[0]) != END_TURN
                        or not llama_cpp.llama_vocab_is_eog(self._llm._model.vocab, end_turn[0])):
                    raise RuntimeError("Gemma GGUF lacks a native end-of-turn token.")
                formatter = partial(format_gemma, formatter)
                if self._grammar_chain_api is not None and callable(getattr(self._llm, 'generate', None)):
                    words = (SPOKEN_REPLY_TOKEN, SPOKEN_REPLY_SEPARATOR, SPOKEN_DELEGATE)
                    choices = [self._llm.tokenize(word.encode(), add_bos=False, special=False) for word in words]
                    if all(len(ids) == 1 and special(ids[0]) == word and not llama_cpp.llama_vocab_is_eog(vocab, ids[0])
                           for word, ids in zip(words, choices)):
                        self._spoken_ids = tuple(ids[0] for ids in choices)
                        reply, separator, delegate = self._spoken_ids
                        grammar = f'root ::= <[{reply}]> <[{separator}]> | <[{delegate}]>'
                        try:
                            self._raw_grammar_factory(grammar)
                        except ValueError:
                            # The host rejects native routing without token rules.
                            pass
                        else:
                            self.spoken_token_grammar = grammar
                        self._spoken_stops = frozenset((*end_turn, self._llm.token_eos()))
                        self._spoken_private_token = reserved_token(llama_cpp, vocab)
                        channel = self._llm.tokenize(b'<|channel>', add_bos=False, special=True)
                        if (len(channel) == 1 and 0 <= channel[0] < self._llm.n_vocab()
                                and special(channel[0]) == '<|channel>' and self._spoken_private_token(channel[0])
                                and channel[0] not in self._spoken_stops):
                            self._channel_opener = channel[0]
            self._formatter = formatter
            self.architecture = family
            self.template = template
            self.template_sha256 = hashlib.sha256(template.encode()).hexdigest()
            self.context_size = self._llm.n_ctx()
            self._live_prompt_scope = None
            # The suspended iterator and single-row logits are binding-specific.
            self._exchange_verified = bool(
                profile and profile.reason == 'qualified' and profile.outputs == 'last'
                and self.template_sha256 == '241c50d86bdfe5e43307da87f559cd2416aacd67a8de46c15acc0105ef2200b7'
            )
            self._prefix_positions = None
            self._prefix_context = getattr(self._llm, '_ctx', None)
            memory = getattr(self._prefix_context, 'memory', None)
            first = getattr(llama_cpp, 'llama_memory_seq_pos_min', None)
            last = getattr(llama_cpp, 'llama_memory_seq_pos_max', None)
            full_window = getattr(getattr(self._llm, 'context_params', None), 'swa_full', False)
            if (family == 'gemma4' and full_window and memory is not None and first and last
                    and not (getattr(self._llm, '_is_recurrent', True) or getattr(self._llm, '_is_hybrid', True))):
                self._prefix_positions = lambda: (first(memory, 0), last(memory, 0))
        except BaseException:
            self._llm.close()
            raise
        self.load_seconds = perf_counter() - started

    def prepare(
        self, messages: tuple[ChatMessage, ...], *, max_tokens: int, reasoning_tokens: int = 0,
        reasoning_seconds: float = 0.0,
    ) -> PreparedPrompt:
        if max_tokens <= 0 or max_tokens >= self.context_size:
            raise ValueError("Output reservation must be positive and below context size.")
        if (type(reasoning_tokens) is not int or reasoning_tokens < 0
                or not isfinite(reasoning_seconds) or reasoning_seconds < 0
                or bool(reasoning_tokens) != bool(reasoning_seconds)):
            raise ValueError('Thinking requires finite positive token and time allowances.')
        if reasoning_tokens and getattr(self, '_qwen_reasoning', None) is None:
            self._qwen_reasoning = qwen_protocol(self._llm, getattr(self, 'architecture', None))
        capture = preparing_prompt_capture()
        options = {}
        if capture is not None and isinstance(self._formatter, partial) and self._formatter.func is format_gemma:
            options['evidence'] = {'exact': capture.include_exact}
        rendered = self._formatter(messages=[asdict(message) for message in messages],
                                   enable_thinking=bool(reasoning_tokens) or _THINKING, **options)
        tokens = self._llm.tokenize(
            rendered.prompt.encode("utf-8"), add_bos=not rendered.added_special, special=True,
        )
        if reasoning_tokens:
            if not rendered.prompt.endswith(QWEN_THINKING_PREFIX) or tuple(rendered.stop or ()) != ('<|im_end|>',):
                raise ValueError('Qwen did not render the expected thinking prefix and terminator.')
            reasoning_tokens = min(reasoning_tokens, self.context_size - len(tokens) - max_tokens)
            if reasoning_tokens < 1:
                raise ContextBudgetExceeded('No private reasoning room remains after reserving the complete finding.')
        return PreparedPrompt(
            messages, rendered.prompt, tuple(tokens), max_tokens,
            tuple(stop for stop in (rendered.stop or ()) if stop),
            render_evidence=options.get('evidence'),
            reasoning_tokens=reasoning_tokens, reasoning_seconds=reasoning_seconds,
        )

    def prompt_configuration(self):
        formatter = self._formatter
        gemma = isinstance(formatter, partial) and formatter.func is format_gemma
        return {'template_sha256': getattr(self, 'template_sha256', None),
                'formatter': implementation_identity(formatter.args[0] if gemma else formatter),
                'renderer': implementation_identity(formatter.func if isinstance(formatter, partial) else formatter),
                'renderer_policy_sha256': renderer_policy_sha256() if gemma else None,
                'thinking': _THINKING,
                'local_exchange': {'decision_temp': 0.0, 'speech_rng': 'fresh',
                                   'priming': 'previous_opening_12'} if gemma and self.supports_exchange else None,
                'l1_spoken_sampling': dict(_L1_SPOKEN_SAMPLING) if getattr(self, 'architecture', None) == 'gemma4' else None,
                'sampling': {'temperature': _TEMPERATURE, **_SAMPLING, 'seed': getattr(self, 'seed', None)}}

    def _observe_native_input(self, cancellation, prompt, tokens, metrics, *, seed, entrypoint):
        scope = get_prompt_capture(cancellation.turn_id)
        if scope is None or scope.prompt is not prompt:
            return

        def evidence(capture):
            row = {'prompt_mode': capture.prompt_mode,
                   'effective_configuration_sha256': capture.configuration_sha256,
                   'rendered_prompt_sha256': text_fingerprint(prompt.text),
                   'input_tokens_sha256': diagnostic_fingerprint(tokens), 'input_token_count': len(tokens),
                   'context_capacity': self.context_size, 'output_reservation': prompt.max_tokens,
                   'reused_prefix_tokens': metrics.reused_prompt_tokens,
                   'entrypoint': entrypoint, 'seed': seed}
            if capture.include_exact:
                row.update(rendered_prompt=prompt.text, input_tokens=tuple(tokens))
            return row

        emit_prompt_diagnostic(cancellation.turn_id, 'native_input', evidence)

    @property
    def supports_static_prefill(self) -> bool:
        return getattr(self, '_prefix_positions', None) is not None

    @property
    def supports_exchange(self) -> bool:
        return (getattr(self, '_exchange_verified', False) and self.supports_static_prefill
                and callable(getattr(self._llm, '_init_sampler', None))
                and callable(getattr(self._llm, 'eval', None))
                and callable(getattr(self._llm, 'sample', None))
                and callable(getattr(self._prefix_context, 'kv_cache_seq_rm', None)))

    def permanent_prefix(self, identity, reserve):
        """Verify the exact native system frame, independently of any user suffix."""
        anchor = self.prepare((ChatMessage('system', identity), ChatMessage('user', ''),
                               ChatMessage('routing', EXCHANGE_PREFILL)), max_tokens=reserve)
        frame = '<bos><|turn>system\n' + identity + END_TURN + '\n'
        ids = tuple(self._llm.tokenize(frame.encode(), add_bos=False, special=True))
        if not ids or not anchor.text.startswith(frame) or anchor.tokens[:len(ids)] != ids:
            raise ValueError('Native template did not preserve the complete system frame.')
        if len(anchor.tokens) + reserve > self.context_size:
            raise ContextBudgetExceeded('Permanent system instructions exceed the native budget.')
        if getattr(self, '_system_tokens', ids) != ids:
            raise ValueError('Cannot replace the permanent system frame on a live owner.')
        self._system_tokens = ids
        return ids

    def count_literal(self, text):
        # The worker borrows only immutable vocabulary, never context or sampler.
        with self._vocabulary:
            if self._vocabulary_closed:
                raise RuntimeError('The foreground vocabulary was released.')
            return len(self._llm.tokenize(text.encode(), add_bos=False, special=False))

    def discard_prefix(self) -> None:
        self._live_prompt_scope = None

    def clear_conversation_context(self) -> None:
        """Invalidate reusable dialogue tokens without closing model weights."""
        if not self._slot.acquire(blocking=False):
            raise RuntimeError('Stop generation before resetting conversation context.')
        try:
            self.discard_prefix()
            self._release_sampler()
            self._llm.reset()
            self.last_metrics = None
        finally:
            self._slot.release()

    def _prepare_context(self, prompt):
        previous = getattr(self, '_live_prompt_scope', None)
        self.discard_prefix()
        positions = getattr(self, '_prefix_positions', None)
        binding = self._llm
        if (positions is None or prompt.reuse_scope is None
                or getattr(self, '_prefix_context', binding._ctx) is not binding._ctx):
            binding.reset()
            return None, 0

        dialogue = prompt.json_schema is None and prompt.retain_prefix
        reservation = (prompt.raw_grammar, prompt.max_tokens) if dialogue else None
        # Continue exact tokens only within the same dialogue format and reserve.
        # Across formats only the verified system frame can be reused.
        current = (prompt.reuse_scope, reservation)
        donor = current if prompt.retain_prefix else None
        if previous and binding.n_tokens:
            same_scope = previous[0] == current[0]
            continuation = dialogue and previous == current
            previous_reservation = previous[1]
            same_format = (dialogue and previous_reservation is not None
                           and previous_reservation[0] == prompt.raw_grammar)
            static = () if same_format else prompt.static_prefix
            if not same_scope:
                # Only the immutable system frame may cross sessions. Never
                # trust a caller-provided prefix or matching dialogue alone.
                frame = getattr(self, '_system_tokens', ())
                old_profile, old_session, _ = previous[0]
                profile, session, _ = prompt.reuse_scope
                static = (frame if old_profile == profile and old_session != session
                          and prompt.static_prefix == frame else ())
            if (continuation or static) and positions() == (0, binding.n_tokens - 1):
                limit = min(binding.n_tokens, len(prompt.tokens) - 1)
                if not continuation:
                    limit = min(limit, len(static))
                prefix = 0
                for index in range(limit):
                    current_token = prompt.tokens[index]
                    if (binding.input_ids[index] != current_token
                            or (not continuation and static[index] != current_token)):
                        break
                    prefix += 1
                if (prefix and (same_scope or prefix == len(static))
                        and binding._ctx.kv_cache_seq_rm(0, prefix, -1)
                        and positions() == (0, prefix - 1)):
                    # The ordinary binding path constructs a fresh sampler and
                    # evaluates at least the last token for fresh logits.
                    binding.n_tokens = prefix
                    return donor, prefix
        binding.reset()
        return donor, 0

    def stream(
        self, prompt: PreparedPrompt, *, cancellation: CancellationToken
    ) -> Generator[str, None, None]:
        grammar = getattr(self, 'spoken_token_grammar', None)
        if grammar is not None and prompt.raw_grammar == grammar:
            raise ValueError('Private token decisions require the spoken stream.')
        yield from self._stream(prompt, cancellation=cancellation, exact_spoken=False)

    def stream_spoken(
        self, prompt: PreparedPrompt, *, cancellation: CancellationToken
    ) -> Generator[str | DelegateDecision, None, None]:
        if self.spoken_token_grammar is None or prompt.raw_grammar != self.spoken_token_grammar or prompt.json_schema:
            raise ValueError('The native decision grammar does not match the prepared prompt.')
        yield from self._stream(prompt, cancellation=cancellation, exact_spoken=True)

    def synchronize(self):
        from llama_cpp import llama_cpp
        llama_cpp.llama_synchronize(self._llm._ctx.ctx)

    def _worker_checkpoint(self, cancellation):
        if self.turns is not None:
            self.turns.checkpoint(cancellation, self.synchronize)

    def _stream(self, prompt, *, cancellation, exact_spoken):
        cancellation.raise_if_cancelled()
        if len(prompt.tokens) + prompt.reasoning_tokens + prompt.max_tokens > self.context_size:
            raise ContextBudgetExceeded("Prompt plus output reservation exceeds context size.")
        permanent = getattr(self, '_system_tokens', ())
        if permanent and prompt.tokens[:len(permanent)] != permanent:
            raise ValueError('Incorrect permanent prefix at native entry.')
        if not self._slot.acquire(blocking=False):
            raise RuntimeError("Native generation is already active.")
        metrics = GenerationMetrics(len(prompt.tokens), prompt.max_tokens)
        self.last_metrics = metrics
        started = perf_counter()
        metrics.started_monotonic = started
        last_sample_position = len(prompt.tokens) - 1

        def stop_on_cancel(_tokens, _scores) -> bool:
            nonlocal last_sample_position
            # The pinned binding also calls this predicate once with its full
            # current-input view during cleanup, repeating the last position.
            position = len(_tokens) if _tokens is not None else last_sample_position + 1
            capacity = self.context_size + bool(prompt.reasoning_tokens)
            if last_sample_position < position < capacity:
                last_sample_position = position
                metrics.sampled_tokens += 1
                metrics.last_checkpoint_monotonic = perf_counter()
                if metrics.first_token_seconds is None:
                    metrics.first_token_seconds = metrics.last_checkpoint_monotonic - started
            return cancellation.cancelled

        retained_scope = None
        try:
            self._worker_checkpoint(cancellation)
            scope, metrics.reused_prompt_tokens = self._prepare_context(prompt)
            if exact_spoken:
                yield from self._sample_spoken(prompt, metrics, stop_on_cancel, cancellation)
                cancellation.raise_if_cancelled()
                if metrics.finish_reason == 'stop' and metrics.first_text_seconds is not None:
                    retained_scope = scope
                return
            if permanent and not prompt.json_schema:
                # The host already owns the decision on receipt replay and
                # delivery. Keep plain sampling, with the same public ID gate.
                if prompt.raw_grammar or any(m.role == 'routing' for m in prompt.messages):
                    raise ValueError('Private routing requires a spoken decision.')
                tokens = list(prompt.tokens)
                seed = self._start_sampling()
                self._observe_native_input(cancellation, prompt, tokens, metrics, seed=seed, entrypoint='generate')
                with closing(self._llm.generate(tokens, temp=_TEMPERATURE, **_SAMPLING,
                             stopping_criteria=self._stopping_criteria([stop_on_cancel]))) as output:
                    yield from self._public_tokens(output, metrics, cancellation, prompt.max_tokens,
                                                   self._spoken_stops, self._spoken_private_token, finding=False)
                cancellation.raise_if_cancelled()
                if metrics.finish_reason == 'stop' and metrics.first_text_seconds is not None:
                    retained_scope = scope
                return
            if prompt.reasoning_tokens:
                yield from self._sample_reasoning(prompt, metrics, stop_on_cancel, cancellation)
                cancellation.raise_if_cancelled()
                return
            has_public_text = False
            constraint = {}
            if prompt.raw_grammar is not None:
                constraint['grammar'] = self._raw_grammar_factory(prompt.raw_grammar)
            elif prompt.json_schema is not None:
                constraint['grammar'] = self._grammar_factory(prompt.json_schema)
            cancellation.raise_if_cancelled()
            tokens = list(prompt.tokens)
            self._observe_native_input(cancellation, prompt, tokens, metrics,
                                       seed=self.seed, entrypoint='create_completion')
            output = self._llm.create_completion(
                prompt=tokens, stream=True, max_tokens=prompt.max_tokens,
                temperature=_TEMPERATURE, seed=self.seed, stop=list(prompt.stops),
                stopping_criteria=self._stopping_criteria([stop_on_cancel]), **_SAMPLING, **constraint,
            )
            with closing(output):
                while True:
                    self._worker_checkpoint(cancellation)
                    chunk = next(output, None)
                    if chunk is None:
                        break
                    cancellation.raise_if_cancelled()
                    choice = chunk["choices"][0]
                    if choice["finish_reason"] is not None:
                        metrics.finish_reason = choice["finish_reason"]
                    text = choice["text"]
                    if text:
                        has_public_text = has_public_text or bool(text.strip())
                        if metrics.first_text_seconds is None:
                            metrics.first_text_seconds = perf_counter() - started
                        yield text
            cancellation.raise_if_cancelled()
            if metrics.finish_reason == 'stop' and has_public_text:
                retained_scope = scope
        except Exception:
            metrics.finish_reason = "failed"
            raise
        finally:
            try:
                self._release_sampler()
                if not cancellation.cancelled:
                    self._live_prompt_scope = retained_scope
            finally:
                if cancellation.cancelled:
                    self._live_prompt_scope = None
                    metrics.finish_reason = "cancelled"
                metrics.total_seconds = perf_counter() - started
                metrics.generator_exit_monotonic = perf_counter()
                self._slot.release()
                scope = get_prompt_capture(cancellation.turn_id)
                if scope is not None and scope.prompt is prompt:
                    emit_prompt_diagnostic(cancellation.turn_id, 'native_result', lambda _: asdict(metrics))

    def _sample_reasoning(self, prompt, metrics, stop_on_cancel, cancellation):
        """Continue from a sampled Qwen boundary under a fresh final JSON sampler."""
        protocol = getattr(self, '_qwen_reasoning', None)
        if protocol is None or not prompt.json_schema or prompt.raw_grammar:
            raise ValueError('Private Qwen reasoning requires a structured final finding.')
        boundary, end, private = protocol
        binding = self._llm
        grammar = self._grammar_factory(prompt.json_schema)
        seed = self._start_sampling()
        deadline = perf_counter() + prompt.reasoning_seconds
        metrics.reasoning_tokens = metrics.finding_tokens = 0
        sampling = _QWEN_THINKING_SAMPLING if prompt.bounded_reasoning else {'temp': _TEMPERATURE, **_SAMPLING}
        private_slots = prompt.reasoning_tokens - int(prompt.bounded_reasoning)
        if private_slots < 1:
            metrics.finish_reason = 'reasoning_limit'
            return
        self._observe_native_input(cancellation, prompt, list(prompt.tokens), metrics, seed=seed, entrypoint='generate')

        deadline_reached = False

        def stop_reasoning(tokens, scores):
            nonlocal deadline_reached
            if stop_on_cancel(tokens, scores):
                return True
            deadline_reached = perf_counter() >= deadline
            return deadline_reached

        with closing(binding.generate(prompt.tokens, **sampling,
                                      stopping_criteria=self._stopping_criteria([stop_reasoning]))) as output:
            for _ in range(private_slots):
                self._worker_checkpoint(cancellation)
                token = next(output, None)
                cancellation.raise_if_cancelled()
                if token == boundary:
                    metrics.reasoning_boundary = 'sampled'
                    break
                if token is None and deadline_reached and prompt.bounded_reasoning and metrics.reasoning_tokens:
                    # The binding discarded its latest draw after evaluating
                    # the previous accepted token. The prefix is complete.
                    metrics.reasoning_boundary = 'application_deadline'
                    break
                if token is None or private(token):
                    metrics.finish_reason = 'reasoning_timeout' if perf_counter() >= deadline else 'reasoning_incomplete'
                    return
                metrics.reasoning_tokens += 1
            else:
                if not prompt.bounded_reasoning:
                    metrics.finish_reason = 'reasoning_limit'
                    return

        # The pinned generator leaves its last yielded token pending evaluation.
        if metrics.reasoning_boundary is None:
            cancellation.raise_if_cancelled()
            if binding.n_tokens != len(prompt.tokens) + metrics.reasoning_tokens - 1:
                raise ValueError('Native Qwen state does not match the private reasoning budget.')
            self._worker_checkpoint(cancellation)
            binding.eval([token])
            metrics.reasoning_boundary = 'application_budget'
        if binding.n_tokens != len(prompt.tokens) + metrics.reasoning_tokens:
            raise ValueError('Native Qwen state does not match the reasoning boundary.')
        metrics.reasoning_closed = True
        metrics.finding_started_monotonic = perf_counter()
        self._release_sampler()
        cancellation.raise_if_cancelled()
        with closing(binding.generate([boundary], reset=False, **sampling, grammar=grammar,
                                      stopping_criteria=self._stopping_criteria([stop_on_cancel]))) as output:
            yield from self._public_tokens(output, metrics, cancellation, prompt.max_tokens, (end,), private,
                                           finding=True)

    def _sample_spoken(self, prompt, metrics, stop_on_cancel, cancellation):
        """Read the private action as native IDs before opening the text decoder."""
        if prompt.max_tokens < 2:
            raise ValueError('Native decision requires room for a decision and a terminating token.')
        binding = self._llm
        grammar = self._raw_grammar_factory(prompt.raw_grammar)
        cancellation.raise_if_cancelled()
        seed = self._start_sampling()
        reply, separator, delegate = self._spoken_ids
        tokens = list(prompt.tokens)
        self._observe_native_input(cancellation, prompt, tokens, metrics, seed=seed, entrypoint='generate')
        exchange = bool(prompt.messages and prompt.messages[-1] == ChatMessage('routing', EXCHANGE_PREFILL))
        if not exchange or not self.supports_exchange or not prompt.text.endswith(EXCHANGE_PREFILL):
            raise ValueError('Unsupported native exchange boundary.')
        settings = {'temp': 0.0}
        with closing(binding.generate(tokens, **settings, grammar=grammar,
                                      stopping_criteria=self._stopping_criteria([stop_on_cancel]))) as output:
            choice = next(output, None)
            cancellation.raise_if_cancelled()
            if choice == delegate:
                stop = next(output, None)
                cancellation.raise_if_cancelled()
                if stop not in self._spoken_stops:
                    raise ValueError('Native delegation did not end after its private decision.')
                metrics.finish_reason = 'stop'
                yield DelegateDecision(None, ('u0',))
                return
            if choice != reply:
                raise ValueError('Native generation did not choose a valid decision.')
            line = next(output, None)
            cancellation.raise_if_cancelled()
            if line != separator or not self._release_spoken_constraint():
                raise ValueError('Native reply decision could not open the public stream.')

            # One generator, greedy grammar for routing. Speech owns all
            # RNG draws and its own repetition window from the first word.
            self._release_sampler()
            binding._sampler = binding._init_sampler(**_L1_SPOKEN_SAMPLING)
            if binding._sampler is None:
                raise ValueError('Could not start native speech sampling.')
            # Model speech alone may prime repetition penalties. Literal
            # tokenization prevents historical markup from becoming controls.
            previous = next((item.content for item in reversed(prompt.messages)
                             if item.role == 'assistant'), '')
            if previous:
                ids = binding.tokenize(previous.encode(), add_bos=False, special=False)
                for token in ids[:min(12, binding.last_n_tokens_size)]:
                    binding._sampler.accept(token)
            output = self._exchange_tokens(tokens, separator, cancellation, stop_on_cancel)
            # Both decision positions count against the spoken reserve.
            yield from self._public_tokens(output, metrics, cancellation, prompt.max_tokens - 2,
                                           self._spoken_stops, self._spoken_private_token, finding=False)

    def _exchange_tokens(self, tokens, separator, cancellation, stop_on_cancel):
        """Begin the public sampler at the template's original model newline."""
        binding = self._llm
        # generate() is suspended with R in KV and its separator sampled but
        # not yet evaluated. Remove just R and the temporary mapping. Reuse
        # the separator in place of the model newline for fresh logits.
        tail = binding.tokenize(EXCHANGE_PREFILL.encode(), add_bos=False, special=True)
        cut = len(tokens) - len(tail) - 1
        positions = self._prefix_positions
        if (cut <= 0 or tokens[cut:] != [separator, *tail] or not positions
                or binding._ctx is not self._prefix_context or binding.n_tokens != len(tokens) + 1
                or tuple(binding.input_ids[cut:binding.n_tokens]) != (*tokens[cut:], self._spoken_ids[0])
                or positions() != (0, binding.n_tokens - 1)
                or not binding._ctx.kv_cache_seq_rm(0, cut, -1)
                or positions() != (0, cut - 1)):
            raise ValueError('Could not verify the private decision boundary.')
        binding.n_tokens = cut
        token = separator
        opener = self._channel_opener
        while True:
            cancellation.raise_if_cancelled()
            binding.eval([token])
            cancellation.raise_if_cancelled()
            if opener is not None:
                # The routed reply starts at a fresh model newline. Exclude the
                # private channel before the first draw on this same logits row.
                binding._ctx.get_logits_ith(-1)[opener] = float('-inf')
                opener = None
            token = binding.sample()
            if stop_on_cancel(None, None):
                return
            yield token

    def _start_sampling(self):
        seed = self.seed if self.seed is not None else randbits(32)
        self._llm.set_seed(seed)
        return seed

    def _public_tokens(self, output, metrics, cancellation, limit, stops, private, *, finding):
        """Decode only public native IDs. Each protocol supplies its own verified stops."""
        decoder = getincrementaldecoder('utf-8')()
        for _ in range(limit):
            self._worker_checkpoint(cancellation)
            token = next(output, None)
            cancellation.raise_if_cancelled()
            if token in stops:
                decoder.decode(b'', final=True)
                metrics.finish_reason = 'stop'
                return
            if token is None or private(token):
                if finding:
                    raise ValueError('Qwen final finding did not finish with its verified end-of-turn token.')
                if token is None:
                    raise ValueError('Native speech ended without an end-of-turn token.')
                raise ValueError('Unexpected native control token in the public reply.')
            if finding:
                metrics.finding_tokens += 1
            text = decoder.decode(self._llm.detokenize([token]))
            if not finding and any((ord(char) < 32 and char not in '\t\n\r') or ord(char) == 127 for char in text):
                raise ValueError('Invalid control character in the public reply.')
            if text:
                if metrics.first_text_seconds is None and (finding or text.strip()):
                    metrics.first_text_seconds = perf_counter() - metrics.started_monotonic
                yield text
        metrics.finish_reason = 'length'

    def _release_spoken_constraint(self) -> bool:
        # At a yielded reply prefix the sampler is idle, and the stream holds
        # the model's slot. Release only the grammar's ownership. The same
        # chain, penalties, RNG, and logits continue sampling the spoken body.
        api = getattr(self, '_grammar_chain_api', None)
        sampler = getattr(self._llm, '_sampler', None)
        if api is None or sampler is None or sampler.custom_samplers or not sampler.sampler:
            return False
        chain = sampler.sampler
        for index in range(api.llama_sampler_chain_n(chain)):
            child = api.llama_sampler_chain_get(chain, index)
            if child and api.llama_sampler_name(child) == b'grammar':
                detached = api.llama_sampler_chain_remove(chain, index)
                if detached:
                    api.llama_sampler_free(detached)
                    return True
                break
        return False

    def _release_sampler(self) -> None:
        # llama-cpp-python leaves the sampler on Llama after iteration.
        # Its cleanup callback references the sampler itself, so dropping the
        # reference alone can defer freeing the chain (and its grammar) to GC.
        sampler = getattr(self._llm, '_sampler', None)
        if sampler is not None:
            sampler.close()
            self._llm._sampler = None

    def close(self) -> None:
        if not self._slot.acquire(blocking=False):
            raise RuntimeError("Stop generation before closing the model.")
        try:
            self._live_prompt_scope = self._prefix_positions = self._prefix_context = None
            self._release_sampler()
            with self._vocabulary:
                self._vocabulary_closed = True
                self._llm.close()
        finally:
            self._slot.release()
