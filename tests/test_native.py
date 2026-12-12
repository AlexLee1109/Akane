from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from app.ai.conversation.cancellation import GenerationCancelled, TurnCancellationOwner
from app.ai.conversation.decisions import DelegateDecision, SPOKEN_DECISION_GRAMMAR
from app.ai.conversation.model import ChatMessage, ContextBudgetExceeded, PreparedPrompt
from app.ai.conversation.native import NativeModel
from uuid import uuid4


class FakeNativeBackend:
    def __init__(self) -> None:
        self.arguments = None
        self.token_arguments = None
        self.reset_called = False
        self.released = False

    def tokenize(self, text, **kwargs):
        self.token_arguments = (text, kwargs)
        return [10, 20, 30]

    def reset(self):
        self.reset_called = True

    def create_completion(self, **kwargs):
        self.arguments = kwargs
        try:
            if kwargs["stopping_criteria"][0](None, None):
                return
            yield {"choices": [{"text": "  raw 茜\n", "finish_reason": None}]}
            yield {"choices": [{"text": "", "finish_reason": "stop"}]}
        finally:
            self.released = True

    def close(self):
        pass


class LivePrefixBackend(FakeNativeBackend):
    def __init__(self):
        super().__init__()
        self._ctx = self
        self.n_tokens = 0
        self.input_ids = []
        self.first_position = 0
        self.last_position = -1
        self.prune_allowed = True
        self.pruned_at = []
        self.evaluation_starts = []

    def positions(self):
        return self.first_position, self.last_position

    def reset(self):
        super().reset()
        self.n_tokens = 0

    def kv_cache_seq_rm(self, seq_id, start, end):
        assert (seq_id, end) == (0, -1)
        self.pruned_at.append(start)
        if self.prune_allowed:
            self.last_position = start - 1
        return self.prune_allowed

    def create_completion(self, **kwargs):
        self.evaluation_starts.append(self.n_tokens)
        self.input_ids = kwargs['prompt'] + [80]
        self.n_tokens = len(self.input_ids)
        self.first_position, self.last_position = 0, self.n_tokens - 1
        yield from super().create_completion(**kwargs)


class ReasoningBackend(FakeNativeBackend):
    def __init__(self, phases):
        super().__init__()
        self.phases = iter(phases)
        self.calls = []
        self.n_tokens = 0
        self.hook = lambda token: None
        self.evaluated = []

    def reset(self):
        super().reset()
        self.n_tokens = 0

    def set_seed(self, seed):
        self.seed = seed

    def eval(self, tokens):
        self.evaluated.extend(tokens)
        self.n_tokens += len(tokens)

    def generate(self, tokens, **kwargs):
        self.calls.append((tuple(tokens), kwargs))
        self.n_tokens += len(tokens)
        try:
            for token in next(self.phases):
                self.hook(token)
                if kwargs['stopping_criteria'][0](range(self.n_tokens), None):
                    return
                yield token
                self.n_tokens += 1
        finally:
            self.released = True

    def detokenize(self, tokens):
        return {31: b'{"text":"complete"}', 32: b'{"text":"partial'}[tokens[0]]


class NativeAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.native = NativeModel.__new__(NativeModel)
        self.native._llm = FakeNativeBackend()
        self.native._slot = Lock()
        self.native._stopping_criteria = list
        self.native.context_size = 64
        self.native.seed = 1001
        self.messages = (ChatMessage("system", "Akane"), ChatMessage("user", "Hello"))
        self.prompt = PreparedPrompt(self.messages, "native template", (10, 20, 30), 16, ("<eos>",))
        self.owner = TurnCancellationOwner()
        self.token = self.owner.begin(uuid4())

    def test_template_gets_real_roles_and_non_thinking_and_exact_special_token_flags(self) -> None:
        seen = {}

        def formatter(**kwargs):
            seen.update(kwargs)
            from types import SimpleNamespace
            return SimpleNamespace(prompt="rendered 茜", added_special=True, stop=["<eos>"])

        self.native._formatter = formatter
        prompt = self.native.prepare(self.messages, max_tokens=16)
        self.assertEqual(seen, {"messages": [asdict(message) for message in self.messages], "enable_thinking": False})
        self.assertEqual(self.native._llm.token_arguments, ("rendered 茜".encode(), {"add_bos": False, "special": True}))
        self.assertEqual(prompt.tokens, (10, 20, 30))
        self.assertEqual(prompt.stops, ("<eos>",))

    def reasoning_prompt(self, phases):
        binding = ReasoningBackend(phases)
        self.native._llm = binding
        self.native._grammar_factory = lambda schema: schema
        self.native._qwen_reasoning = (248069, 248046, lambda token: token >= 248044)
        self.native._formatter = lambda **options: SimpleNamespace(
            prompt='<|im_start|>assistant\n<think>\n' if options['enable_thinking'] else 'normal',
            added_special=False, stop=['<|im_end|>'],
        )
        prompt = self.native.prepare(self.messages, max_tokens=57, reasoning_tokens=12, reasoning_seconds=4)
        self.assertEqual(prompt.reasoning_tokens, 4)
        return binding, replace(prompt, json_schema='schema')

    def test_reasoning_tokens_are_never_decoded_and_final_grammar_starts_at_sampled_boundary(self):
        binding, prompt = self.reasoning_prompt(((30, 30, 248069), (31, 248046)))
        self.assertEqual(list(self.native.stream(prompt, cancellation=self.token)), ['{"text":"complete"}'])
        self.assertNotIn('grammar', binding.calls[0][1])
        self.assertEqual(binding.calls[1][0], (248069,))
        self.assertFalse(binding.calls[1][1]['reset'])
        self.assertEqual(binding.calls[1][1]['grammar'], 'schema')
        metrics = self.native.last_metrics
        self.assertEqual((metrics.reasoning_tokens, metrics.finding_tokens, metrics.finish_reason), (2, 1, 'stop'))
        self.assertEqual(metrics.reasoning_boundary, 'sampled')
        self.assertTrue(binding.released)

    def test_qualified_reasoning_budget_can_end_private_work_and_continue_under_the_schema(self):
        binding, prompt = self.reasoning_prompt(((30, 30, 30, 30), (31, 248046)))
        prompt = replace(prompt, bounded_reasoning=True)

        self.assertEqual(list(self.native.stream(prompt, cancellation=self.token)), ['{"text":"complete"}'])
        self.assertEqual(binding.evaluated, [30])
        self.assertEqual(binding.calls[0][1]['presence_penalty'], 1.5)
        self.assertEqual(binding.calls[0][1]['temp'], 1.0)
        self.assertNotIn('grammar', binding.calls[0][1])
        self.assertEqual(binding.calls[1][0], (248069,))
        self.assertFalse(binding.calls[1][1]['reset'])
        self.assertEqual(binding.calls[1][1]['grammar'], 'schema')
        metrics = self.native.last_metrics
        self.assertEqual((metrics.reasoning_tokens, metrics.finding_tokens, metrics.finish_reason), (3, 1, 'stop'))
        self.assertEqual(metrics.reasoning_boundary, 'application_budget')
        self.assertTrue(binding.released)

    def test_private_deadline_uses_only_the_accepted_prefix_and_still_validates_final_output(self):
        binding, prompt = self.reasoning_prompt(((30, 32), (31, 248046)))
        prompt = replace(prompt, bounded_reasoning=True)
        now = [0.0]

        def reach_deadline(token):
            if token == 32:
                now[0] = prompt.reasoning_seconds

        binding.hook = reach_deadline
        with patch('app.ai.conversation.native.perf_counter', side_effect=lambda: now[0]):
            self.assertEqual(list(self.native.stream(prompt, cancellation=self.token)), ['{"text":"complete"}'])
        self.assertEqual(binding.evaluated, [])
        self.assertEqual(binding.calls[1][0], (248069,))
        metrics = self.native.last_metrics
        self.assertEqual((metrics.reasoning_tokens, metrics.finding_tokens, metrics.finish_reason), (1, 1, 'stop'))
        self.assertEqual(metrics.reasoning_boundary, 'application_deadline')

    def test_reasoning_budget_and_early_stop_never_create_a_finding_phase(self):
        for tokens, finish in (((30,)*5, 'reasoning_limit'), ((30, 248046), 'reasoning_incomplete')):
            with self.subTest(finish=finish):
                binding, prompt = self.reasoning_prompt((tokens,))
                self.assertEqual(list(self.native.stream(prompt, cancellation=self.token)), [])
                self.assertEqual(len(binding.calls), 1)
                self.assertEqual(self.native.last_metrics.finish_reason, finish)
                self.assertTrue(binding.released)

    def test_thinking_preparation_preserves_reserve_and_requires_qwen_protocol(self):
        self.reasoning_prompt(())
        with self.assertRaises(ContextBudgetExceeded):
            self.native.prepare(self.messages, max_tokens=61, reasoning_tokens=1, reasoning_seconds=4)
        self.native._qwen_reasoning = None
        with self.assertRaisesRegex(ValueError, 'verified Qwen reasoning'):
            self.native.prepare(self.messages, max_tokens=16, reasoning_tokens=4, reasoning_seconds=4)

    def test_cancellation_unwinds_reasoning_and_final_generation(self):
        for target in (30, 32):
            with self.subTest(token=target):
                owner = TurnCancellationOwner()
                token = owner.begin(uuid4())
                binding, prompt = self.reasoning_prompt(((30, 248069), (32, 248046)))
                binding.hook = lambda sampled: owner.cancel(token.turn_id) if sampled == target else None
                with self.assertRaises(GenerationCancelled):
                    list(self.native.stream(prompt, cancellation=token))
                self.assertTrue(binding.released)
                self.assertEqual(self.native.last_metrics.finish_reason, 'cancelled')

    def test_generation_uses_counted_ids_and_preserves_text_exactly(self) -> None:
        output = list(self.native.stream(self.prompt, cancellation=self.token))
        self.assertEqual(output, ["  raw 茜\n"])
        arguments = self.native._llm.arguments
        self.assertEqual(arguments["prompt"], list(self.prompt.tokens))
        self.assertEqual(arguments["max_tokens"], 16)
        self.assertEqual(arguments["stop"], ["<eos>"])
        self.assertTrue(self.native._llm.reset_called)
        self.assertTrue(self.native._llm.released)
        metrics = self.native.last_metrics
        self.assertEqual(metrics.prompt_tokens, 3)
        self.assertEqual(metrics.sampled_tokens, 1)
        self.assertIsNotNone(metrics.first_token_seconds)
        self.assertIsNotNone(metrics.first_text_seconds)
        self.assertEqual(metrics.finish_reason, "stop")

    def test_cancel_after_chunk_closes_backend_before_raising(self) -> None:
        stream = self.native.stream(self.prompt, cancellation=self.token)
        next(stream)
        self.owner.cancel(self.token.turn_id)
        with self.assertRaises(GenerationCancelled):
            next(stream)
        self.assertTrue(self.native._llm.released)
        self.assertEqual(self.native.last_metrics.finish_reason, "cancelled")
        self.assertFalse(self.native._slot.locked())

    def test_overflow_rejected_without_native_execution(self) -> None:
        prompt = PreparedPrompt(self.messages, "too large", tuple(range(64)), 16)
        with self.assertRaises(ContextBudgetExceeded):
            next(self.native.stream(prompt, cancellation=self.token))
        self.assertIsNone(self.native._llm.arguments)

    def test_closing_consumer_releases_backend_and_native_slot(self) -> None:
        stream = self.native.stream(self.prompt, cancellation=self.token)
        next(stream)
        stream.close()
        self.assertTrue(self.native._llm.released)
        self.assertFalse(self.native._slot.locked())

    def test_sampler_is_closed_after_the_binding_iterator_under_the_native_slot(self) -> None:
        backend = self.native._llm
        events = []
        slot = self.native._slot

        class Sampler:
            def close(self):
                assert slot.locked()
                events.append('sampler closed')

        for outcome in ('stop', 'cancel', 'disconnect', 'failure'):
            with self.subTest(outcome=outcome):
                events.clear()
                owner = TurnCancellationOwner()
                token = owner.begin(uuid4())

                def completion(**_kwargs):
                    backend._sampler = Sampler()
                    try:
                        yield {'choices': [{'text': 'first chunk', 'finish_reason': None}]}
                        if outcome == 'failure':
                            raise ValueError('Synthetic generation error')
                        yield {'choices': [{'text': '', 'finish_reason': 'stop'}]}
                    finally:
                        events.append('iterator closed')

                backend.create_completion = completion
                stream = self.native.stream(self.prompt, cancellation=token)
                self.assertEqual(next(stream), 'first chunk')
                self.assertEqual(events, [])
                if outcome == 'disconnect':
                    stream.close()
                elif outcome == 'cancel':
                    owner.cancel(token.turn_id)
                    with self.assertRaises(GenerationCancelled):
                        next(stream)
                elif outcome == 'failure':
                    with self.assertRaisesRegex(ValueError, 'Synthetic generation error'):
                        next(stream)
                else:
                    self.assertEqual(list(stream), [])
                self.assertEqual(events, ['iterator closed', 'sampler closed'])
                self.assertIsNone(backend._sampler)
                self.assertFalse(slot.locked())

    def test_binding_cleanup_callback_is_not_counted_as_a_decode_sample(self) -> None:
        def completion(**kwargs):
            callback = kwargs["stopping_criteria"][0]
            callback(list(self.prompt.tokens), None)
            callback(list(self.prompt.tokens), None)  # Real SDK's repeated current-input view.
            kwargs["stopping_criteria"][0](list(range(self.native.context_size)), None)
            yield {"choices": [{"text": "", "finish_reason": "stop"}]}
        self.native._llm.create_completion = completion
        list(self.native.stream(self.prompt, cancellation=self.token))
        self.assertEqual(self.native.last_metrics.sampled_tokens, 1)
        self.assertIsNotNone(self.native.last_metrics.last_checkpoint_monotonic)
        self.assertIsNotNone(self.native.last_metrics.generator_exit_monotonic)

    def test_failure_then_new_prompt_starts_with_a_fresh_reset(self) -> None:
        backend = self.native._llm
        completion = backend.create_completion
        calls = []

        def fail_once(**kwargs):
            self.assertTrue(backend.reset_called)
            backend.reset_called = False
            calls.append(kwargs["prompt"])
            if len(calls) == 1:
                raise RuntimeError("Synthetic native failure")
            return completion(**kwargs)

        backend.create_completion = fail_once
        with self.assertRaisesRegex(RuntimeError, "Synthetic native failure"):
            next(self.native.stream(self.prompt, cancellation=self.token))
        self.assertFalse(self.native._slot.locked())
        self.owner.finish(self.token.turn_id)
        token = self.owner.begin(uuid4())
        changed = PreparedPrompt(self.messages, "changed prompt", (10, 20, 99), 16)
        self.assertTrue(list(self.native.stream(changed, cancellation=token)))
        self.assertEqual(calls, [[10, 20, 30], [10, 20, 99]])
        self.assertEqual(self.native.last_metrics.finish_reason, "stop")

    def test_pre_cancelled_turn_leaves_the_native_context_untouched(self) -> None:
        self.owner.cancel(self.token.turn_id)
        with self.assertRaises(GenerationCancelled):
            next(self.native.stream(self.prompt, cancellation=self.token))
        self.assertFalse(self.native._llm.reset_called)
        self.assertIsNone(self.native._llm.arguments)
        self.assertFalse(self.native._slot.locked())

    def scoped_native(self):
        backend = self.native._llm = LivePrefixBackend()
        self.native._prefix_positions = backend.positions
        self.native._grammar_factory = lambda schema: schema
        scope = uuid4(), uuid4(), datetime.now(timezone.utc)
        return backend, replace(self.prompt, reuse_scope=scope)

    def complete(self, prompt):
        self.owner.finish(self.token.turn_id)
        self.token = self.owner.begin(uuid4())
        return list(self.native.stream(prompt, cancellation=self.token))

    def test_native_prefix_compares_actual_ids_and_replays_the_final_prompt_token(self):
        backend, prompt = self.scoped_native()
        expected = self.complete(prompt)
        self.assertEqual(self.complete(replace(prompt, text='Different render', tokens=(10, 20, 99, 100))), expected)
        self.assertEqual(self.native.last_metrics.reused_prompt_tokens, 2)
        self.assertEqual(self.complete(replace(prompt, tokens=(10, 20))), expected)
        self.assertEqual(backend.evaluation_starts, [0, 2, 1])
        self.assertEqual(backend.pruned_at, [2, 1])
        self.complete(replace(prompt, tokens=(9, 20, 99)))
        self.assertEqual(backend.evaluation_starts[-1], 0)

    def test_native_prefix_is_scoped_to_profile_session_incarnation_and_reserve(self):
        backend, prompt = self.scoped_native()
        profile, session, created = prompt.reuse_scope
        for variant in (replace(prompt, reuse_scope=(uuid4(), session, created)),
                        replace(prompt, reuse_scope=(profile, uuid4(), created)),
                        replace(prompt, reuse_scope=(profile, session, created.replace(year=created.year + 1))),
                        replace(prompt, max_tokens=prompt.max_tokens - 1),
                        replace(prompt, reuse_scope=None),
                        replace(prompt, json_schema='{}')):
            with self.subTest(variant=variant):
                self.complete(prompt)
                self.complete(variant)
                self.assertEqual(backend.evaluation_starts[-1], 0)

    def test_native_prefix_falls_back_after_eviction_or_refused_removal(self):
        backend, prompt = self.scoped_native()
        self.complete(prompt)
        backend.first_position = 1
        self.complete(prompt)
        self.assertEqual(backend.evaluation_starts[-1], 0)
        self.assertEqual(backend.pruned_at, [])
        backend.prune_allowed = False
        self.complete(prompt)
        self.assertEqual(backend.pruned_at, [2])
        self.assertEqual(backend.evaluation_starts[-1], 0)

    def test_cancelled_or_closed_generation_cannot_donate_a_prefix(self):
        backend, prompt = self.scoped_native()
        for cancel in (True, False):
            self.complete(prompt)
            self.owner.finish(self.token.turn_id)
            self.token = self.owner.begin(uuid4())
            stream = self.native.stream(prompt, cancellation=self.token)
            next(stream)
            if cancel:
                self.owner.cancel(self.token.turn_id)
                with self.assertRaises(GenerationCancelled):
                    next(stream)
            else:
                stream.close()
            self.complete(prompt)
            self.assertEqual(backend.evaluation_starts[-2:], [2, 0])
        self.native.close()
        self.assertIsNone(self.native._live_prompt_scope)
        self.assertIsNone(self.native._prefix_positions)

    def test_mode_transitions_are_bounded_by_fixed_tokens_and_a_finding_cannot_donate(self):
        backend, prompt = self.scoped_native()
        ordinary = replace(prompt, tokens=(10, 20, 30, 40, 50, 60), static_prefix=(10, 20, 99))
        decision = replace(ordinary, json_schema='{}', max_tokens=18)
        acknowledgment = replace(decision, max_tokens=10, tokens=(10, 20, 70, 80))
        finding = replace(ordinary, retain_prefix=False)
        for current in (ordinary, decision, acknowledgment, ordinary, finding, ordinary):
            self.complete(current)
        self.assertEqual(backend.evaluation_starts, [0, 2, 2, 2, 2, 0])
        self.assertEqual(backend.pruned_at, [2, 2, 2, 2])

    def test_static_prefix_cannot_cross_session_or_recreated_native_context(self):
        backend, prompt = self.scoped_native()
        self.native._prefix_context = backend._ctx
        decision = replace(prompt, json_schema='{}', static_prefix=(10, 20, 99))
        self.complete(prompt)
        profile, _, created = prompt.reuse_scope
        self.complete(replace(decision, reuse_scope=(profile, uuid4(), created)))
        self.assertEqual(self.native.last_metrics.reused_prompt_tokens, 0)
        self.complete(prompt)
        backend._ctx = LivePrefixBackend()
        self.complete(decision)
        self.assertEqual(self.native.last_metrics.reused_prompt_tokens, 0)
        self.assertEqual(backend.pruned_at, [])

    def test_spoken_stream_reuses_dynamic_tokens_only_with_matching_format_and_reserve(self):
        backend, prompt = self.scoped_native()
        self.native._raw_grammar_factory = lambda grammar: grammar
        spoken = replace(prompt, tokens=(10, 20, 30, 40, 50, 60),
                         static_prefix=(10, 20, 99), raw_grammar='root ::= "R: "')
        self.complete(spoken)
        self.complete(replace(spoken, tokens=(10, 20, 30, 40, 98)))
        self.complete(replace(spoken, max_tokens=spoken.max_tokens - 1))
        self.complete(replace(spoken, raw_grammar=None))
        self.assertEqual(backend.evaluation_starts, [0, 4, 0, 2])


    def test_release_only_the_reply_grammar_after_the_complete_private_prefix(self):
        backend, prompt = self.scoped_native()
        self.native._raw_grammar_factory = lambda rule: rule
        freed = []
        self.native._grammar_chain_api = SimpleNamespace(
            llama_sampler_chain_n=len,
            llama_sampler_chain_get=lambda chain, index: chain[index],
            llama_sampler_name=lambda sampler: sampler,
            llama_sampler_chain_remove=lambda chain, index: chain.pop(index),
            llama_sampler_free=freed.append,
        )
        for first, second, expected in [('R:', ' hello', [b'grammar']), ('D', '', [])]:
            with self.subTest(action=first):
                freed.clear()
                chain = [b'penalties', b'grammar', b'top-k', b'dist']

                def complete(**kwargs):
                    backend._sampler = SimpleNamespace(sampler=chain, custom_samplers=[], close=lambda: None)
                    assert kwargs['grammar'] == SPOKEN_DECISION_GRAMMAR
                    yield {'choices': [{'text': first, 'finish_reason': None}]}
                    assert not freed
                    yield {'choices': [{'text': second, 'finish_reason': None}]}
                    assert freed == expected
                    yield {'choices': [{'text': '', 'finish_reason': 'stop'}]}

                backend.create_completion = complete
                self.complete(replace(prompt, raw_grammar=SPOKEN_DECISION_GRAMMAR))
                self.assertEqual([name for name in chain if name != b'grammar'], [b'penalties', b'top-k', b'dist'])
                self.assertIsNone(backend._sampler)

    def token_route(self, samples):
        backend = self.native._llm
        self.native.spoken_token_grammar = 'root ::= <[80]> <[82]> | <[81]>'
        self.native._spoken_ids = (80, 82, 81)
        self.native._spoken_stops = {83}
        self.native._spoken_private_token = {84}.__contains__
        self.native._raw_grammar_factory = lambda grammar: grammar
        pieces = {85: b'D:', 86: bytes((32, 232)), 87: bytes((140, 156)), 88: b'\\tools'}
        backend.detokenize = lambda tokens: b''.join(pieces[token] for token in tokens)
        backend.set_seed = lambda seed: setattr(backend, 'seed', seed)
        backend.release_count = 0
        backend.injected = []
        backend.generated = []

        def generate(tokens, **options):
            self.assertEqual(tokens, list(self.prompt.tokens))
            self.assertEqual(options['grammar'], self.native.spoken_token_grammar)
            try:
                for token in samples:
                    self.assertFalse(options['stopping_criteria'][0](None, None))
                    backend.generated.append(token)
                    inserted = yield token
                    if inserted is not None:
                        backend.injected.append(inserted)
            finally:
                backend.released = True

        def detach():
            backend.release_count += 1
            return True

        backend.generate = generate
        self.native._release_spoken_constraint = detach
        return backend, replace(self.prompt, raw_grammar=self.native.spoken_token_grammar)

    def test_native_reply_excludes_transport_ids_and_keeps_literal_notation_and_unicode(self):
        backend, prompt = self.token_route([80, 82, 85, 86, 87, 88, 83])
        with self.assertRaisesRegex(ValueError, 'spoken stream'):
            list(self.native.stream(prompt, cancellation=self.token))
        output = list(self.native.stream_spoken(prompt, cancellation=self.token))
        self.assertEqual(output, ['D:', ' ', '茜', '\\tools'])
        self.assertEqual(backend.injected, [])
        self.assertEqual(backend.release_count, 1)
        self.assertTrue(backend.released)
        self.assertEqual(self.native.last_metrics.finish_reason, 'stop')

    def test_native_delegate_requires_exact_token_followed_by_native_stop(self):
        for samples in ([81, 83], [81, 85], [81], [83], [80, 85]):
            with self.subTest(samples=samples):
                backend, prompt = self.token_route(samples)
                output = self.native.stream_spoken(prompt, cancellation=self.token)
                if samples == [81, 83]:
                    self.assertEqual(list(output), [DelegateDecision(None, ('u0',))])
                    self.assertIsNone(self.native.last_metrics.first_text_seconds)
                else:
                    with self.assertRaises(ValueError):
                        next(output)
                self.assertEqual(backend.release_count, 0)
                self.assertEqual(backend.injected, [])
                self.assertTrue(backend.released)

    def test_native_reserved_token_after_public_text_is_a_failed_stream(self):
        backend, prompt = self.token_route([80, 82, 85, 84, 83])
        output = self.native.stream_spoken(prompt, cancellation=self.token)
        self.assertEqual(next(output), 'D:')
        with self.assertRaisesRegex(ValueError, 'native control token'):
            next(output)
        self.assertEqual(self.native.last_metrics.finish_reason, 'failed')
        self.assertTrue(backend.released)

    def test_native_reply_reserves_positions_for_the_private_prefix(self):
        backend, prompt = self.token_route([80, 82, 85, 88, 83])
        prompt = replace(prompt, max_tokens=3)
        self.assertEqual(list(self.native.stream_spoken(prompt, cancellation=self.token)), ['D:'])
        self.assertEqual(backend.generated, [80, 82, 85])
        self.assertEqual(self.native.last_metrics.finish_reason, 'length')

    def test_cancellation_between_private_samples_does_not_create_a_decision(self):
        backend, prompt = self.token_route([81, 83])
        generate = backend.generate

        def cancelling(*args, **kwargs):
            from contextlib import closing
            with closing(generate(*args, **kwargs)) as output:
                decision = next(output)
                self.owner.cancel(self.token.turn_id)
                yield decision

        backend.generate = cancelling
        with self.assertRaises(GenerationCancelled):
            next(self.native.stream_spoken(prompt, cancellation=self.token))
        self.assertEqual(backend.generated, [81])
        self.assertEqual(self.native.last_metrics.finish_reason, 'cancelled')
        self.assertTrue(backend.released)
