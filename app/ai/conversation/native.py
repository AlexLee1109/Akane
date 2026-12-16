"""The local Metal adapter. Native dependencies are imported only on construction."""

from collections.abc import Callable, Generator
from codecs import getincrementaldecoder
from contextlib import closing
from dataclasses import asdict, dataclass
import ctypes
from functools import partial
import hashlib
from math import isfinite
from pathlib import Path
import platform
from secrets import randbits
from threading import Lock
from time import perf_counter

from ..prompt_diagnostics import (diagnostic_fingerprint, emit_prompt_diagnostic, get_prompt_capture,
                                  implementation_identity, preparing_prompt_capture, text_fingerprint)
from .cancellation import CancellationToken
from .decisions import (DelegateDecision, SPOKEN_DECISION_GRAMMAR, SPOKEN_DELEGATE,
                        SPOKEN_REPLY_SEPARATOR, SPOKEN_REPLY_TOKEN)
from .gemma import END_TURN, format_gemma, renderer_policy_sha256
from .model import ChatMessage, ContextBudgetExceeded, PreparedPrompt


_THINKING = False
_TEMPERATURE = 0.8
_SAMPLING = {'top_k': 40, 'top_p': 0.95, 'min_p': 0.05, 'repeat_penalty': 1.05}
_QWEN_THINKING_SAMPLING = {'temp': 1.0, 'top_k': 20, 'top_p': .95, 'min_p': 0.0,
                           'repeat_penalty': 1.0, 'presence_penalty': 1.5}
_QWEN_THINKING_PREFIX = '<|im_start|>assistant\n<think>\n'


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


def _load_with_checkpoints(llama, api, cancelled, **kwargs):
    """Install per-instance callbacks in the pinned llama-cpp-python constructor."""
    active_check = [cancelled]

    def stopping():
        check = active_check[0]
        return check is not None and check()

    progress = api.llama_progress_callback(lambda _progress, _data: not stopping())
    abort = api.ggml_abort_callback(lambda _data: stopping())

    class GuardedLlama(llama):
        def __setattr__(self, name, value):
            if name == 'model_params':
                value.progress_callback = progress
            elif name == 'context_params':
                value.abort_callback = abort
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

    @property
    def decode_tokens_per_second(self) -> float | None:
        if self.first_token_seconds is None or self.sampled_tokens < 2:
            return None
        elapsed = self.total_seconds - self.first_token_seconds
        return (self.sampled_tokens - 1) / elapsed if elapsed > 0 else None


class NativeModel:
    supports_decisions = True
    supports_independent_overlap = True
    requires_exclusive_local_memory = True

    def __init__(self, model_path: Path, *, context_size: int = 4096,
                 load_cancelled: Callable[[], bool] | None = None) -> None:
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
        self._stopping_criteria = StoppingCriteriaList
        self.seed: int | None = None
        self.last_metrics: GenerationMetrics | None = None
        started = perf_counter()
        load = Llama if load_cancelled is None else partial(_load_with_checkpoints, Llama, llama_cpp, load_cancelled)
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
            if family not in {"qwen35", "gemma4"}:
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
                            # Keep the previous wire on a backend without token rules.
                            pass
                        else:
                            self.spoken_token_grammar = grammar
                        self._spoken_stops = frozenset((*end_turn, self._llm.token_eos()))
                        reserved = llama_cpp.LLAMA_TOKEN_ATTR_CONTROL | llama_cpp.LLAMA_TOKEN_ATTR_USER_DEFINED
                        self._spoken_private_token = lambda token: bool(llama_cpp.llama_vocab_get_attr(vocab, token) & reserved)
            self._formatter = formatter
            self.architecture = family
            self.template = template
            self.template_sha256 = hashlib.sha256(template.encode()).hexdigest()
            self.context_size = self._llm.n_ctx()
            self._live_prompt_scope = None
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

    def _verify_reasoning_protocol(self):
        if getattr(self, '_qwen_reasoning', None) is not None:
            return
        error = 'This native model does not support the verified Qwen reasoning protocol.'
        if getattr(self, 'architecture', None) != 'qwen35':
            raise ValueError(error)
        from llama_cpp import llama_cpp

        binding = self._llm
        vocab = binding._model.vocab
        controls = ('<|im_start|>', '<think>', '</think>', '<|im_end|>')
        ids = [binding.tokenize(marker.encode(), add_bos=False, special=True) for marker in controls]
        if any(len(tokens) != 1 or binding.detokenize(tokens, special=True) != marker.encode()
               for tokens, marker in zip(ids, controls)):
            raise ValueError(error)
        _, _, boundary, end = (tokens[0] for tokens in ids)
        if (end != binding.token_eos() or not llama_cpp.llama_vocab_is_eog(vocab, end)
                or llama_cpp.llama_vocab_is_eog(vocab, boundary)):
            raise ValueError(error)
        reserved = llama_cpp.LLAMA_TOKEN_ATTR_CONTROL | llama_cpp.LLAMA_TOKEN_ATTR_USER_DEFINED
        self._qwen_reasoning = (boundary, end, lambda token: bool(llama_cpp.llama_vocab_get_attr(vocab, token) & reserved))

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
        if reasoning_tokens:
            self._verify_reasoning_protocol()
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
            if not rendered.prompt.endswith(_QWEN_THINKING_PREFIX) or tuple(rendered.stop or ()) != ('<|im_end|>',):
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
    def supports_spoken_decisions(self) -> bool:
        return self.architecture == 'gemma4' and getattr(self, '_grammar_chain_api', None) is not None

    @property
    def supports_static_prefill(self) -> bool:
        return getattr(self, '_prefix_positions', None) is not None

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
        # Changing format, including an isolated acknowledgment, gets fixed text.
        current = (prompt.reuse_scope, reservation)
        donor = current if prompt.retain_prefix else None
        if previous and previous[0] == current[0] and binding.n_tokens:
            continuation = dialogue and previous == current
            previous_reservation = previous[1]
            same_format = (dialogue and previous_reservation is not None
                           and previous_reservation[0] == prompt.raw_grammar)
            static = () if same_format else prompt.static_prefix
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
                if (prefix and binding._ctx.kv_cache_seq_rm(0, prefix, -1)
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

    def _stream(self, prompt, *, cancellation, exact_spoken):
        cancellation.raise_if_cancelled()
        if len(prompt.tokens) + prompt.reasoning_tokens + prompt.max_tokens > self.context_size:
            raise ContextBudgetExceeded("Prompt plus output reservation exceeds context size.")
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
            scope, metrics.reused_prompt_tokens = self._prepare_context(prompt)
            if exact_spoken:
                yield from self._sample_spoken(prompt, metrics, stop_on_cancel, cancellation)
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
            route_prefix = '' if prompt.raw_grammar == SPOKEN_DECISION_GRAMMAR else None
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
                for chunk in output:
                    cancellation.raise_if_cancelled()
                    choice = chunk["choices"][0]
                    if choice["finish_reason"] is not None:
                        metrics.finish_reason = choice["finish_reason"]
                    text = choice["text"]
                    if text:
                        if route_prefix is not None:
                            route_prefix = (route_prefix + text)[:3]
                            if route_prefix == 'R: ':
                                self._release_spoken_constraint()
                                route_prefix = None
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
        seed = self.seed if self.seed is not None else randbits(32)
        binding.set_seed(seed)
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
            binding.eval([token])
            metrics.reasoning_boundary = 'application_budget'
        if binding.n_tokens != len(prompt.tokens) + metrics.reasoning_tokens:
            raise ValueError('Native Qwen state does not match the reasoning boundary.')
        metrics.reasoning_closed = True
        self._release_sampler()
        cancellation.raise_if_cancelled()
        decoder = getincrementaldecoder('utf-8')()
        with closing(binding.generate([boundary], reset=False, **sampling, grammar=grammar,
                                      stopping_criteria=self._stopping_criteria([stop_on_cancel]))) as output:
            for _ in range(prompt.max_tokens):
                token = next(output, None)
                cancellation.raise_if_cancelled()
                if token == end:
                    decoder.decode(b'', final=True)
                    metrics.finish_reason = 'stop'
                    return
                if token is None or private(token):
                    raise ValueError('Qwen final finding did not finish with its verified end-of-turn token.')
                metrics.finding_tokens += 1
                text = decoder.decode(binding.detokenize([token]))
                if text:
                    if metrics.first_text_seconds is None:
                        metrics.first_text_seconds = perf_counter() - metrics.started_monotonic
                    yield text
        metrics.finish_reason = 'length'

    def _sample_spoken(self, prompt, metrics, stop_on_cancel, cancellation):
        """Read the private action as native IDs before opening the text decoder."""
        if prompt.max_tokens < 2:
            raise ValueError('Native decision requires room for a decision and a terminating token.')
        binding = self._llm
        grammar = self._raw_grammar_factory(prompt.raw_grammar)
        cancellation.raise_if_cancelled()
        seed = self.seed if self.seed is not None else randbits(32)
        binding.set_seed(seed)
        reply, separator, delegate = self._spoken_ids
        tokens = list(prompt.tokens)
        self._observe_native_input(cancellation, prompt, tokens, metrics, seed=seed, entrypoint='generate')
        with closing(binding.generate(tokens, temp=_TEMPERATURE, **_SAMPLING, grammar=grammar,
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

            decoder = getincrementaldecoder('utf-8')()
            # The two private positions count against the existing reserve.
            for _ in range(prompt.max_tokens - 2):
                token = next(output, None)
                cancellation.raise_if_cancelled()
                if token is None:
                    raise ValueError('Native speech ended without an end-of-turn token.')
                if token in self._spoken_stops:
                    decoder.decode(b'', final=True)
                    metrics.finish_reason = 'stop'
                    return
                if self._spoken_private_token(token):
                    raise ValueError('Unexpected native control token in the public reply.')
                text = decoder.decode(binding.detokenize([token]))
                if any((ord(char) < 32 and char not in '\t\n\r') or ord(char) == 127 for char in text):
                    raise ValueError('Invalid control character in the public reply.')
                if text:
                    if metrics.first_text_seconds is None and text.strip():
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
            self._llm.close()
        finally:
            self._slot.release()
