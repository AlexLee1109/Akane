"""7S8F production profile and activation contracts. No native model required."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event, get_ident
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app import config, session
from app.ai.inference import model
from app.ai.inference.cancellation import CancellationSignal, CancellationToken, GenerationCancelled
from app.ai.inference.resources import DeviceTurns, L2ResourceError


def test_embedding_precedence_and_validation(monkeypatch):
    monkeypatch.setenv("NEXT_L1_EMBEDDING", "on")
    monkeypatch.setenv("AKANE_NEXT_L1_EMBEDDING", "AUTO")
    assert config._raw("NEXT_L1_EMBEDDING").casefold() == "auto"
    with pytest.raises(ValueError, match="NEXT_L1_EMBEDDING"):
        replace(config.SETTINGS, next_l1_embedding="yes").validate()


def test_unknown_profile_retains_stock(tmp_path):
    path = tmp_path / "unknown.gguf"
    path.touch()
    assert model.native_profile("L1", path, 4096, "stock").embedding == "auto"
    assert model.native_profile("L2", path, 2048, "stock").outputs == "stock"
    with pytest.raises(ValueError, match="Invalid native"):
        model.native_profile("L2", path, 2048, "last", embedding="on")
    pytest.importorskip("llama_cpp")
    assert model.native_profile("L1", path, 4096, "last", embedding="on").embedding == "auto"
    assert model.native_profile("L2", path, 2048, "last").outputs == "stock"
    assert not model._supported_binding(SimpleNamespace(__version__="0.3.39"))
    assert not model.NativeModel.supports_independent_overlap


@pytest.mark.parametrize("mode, expected", [("auto", 1), ("on", 2)])
def test_named_lazy_field_before_load_preserves_callbacks(mode, expected):
    calls = []
    api = SimpleNamespace(LLAMA_LAZY_MODE_ON=2, llama_progress_callback=lambda fn: fn,
                          ggml_abort_callback=lambda fn=None: fn, llama_set_abort_callback=lambda *args: None)

    class Binding:
        def __init__(self):
            self.model_params = SimpleNamespace(lazy_mode=1)
            calls.append((self.model_params.lazy_mode, self.model_params.progress_callback(0, None)))
            self._model = object()
            self.context_params = SimpleNamespace()
            assert not self.context_params.abort_callback(None)
            self._ctx = SimpleNamespace(ctx=object())

    def cancelled():
        return False

    cancelled.checkpoint = calls.append
    model._load_with_checkpoints(Binding, api, cancelled, profile=model.NativeProfile(mode, mode))
    assert calls == ["model_params", (expected, True), "_model", "_ctx"]


@pytest.mark.parametrize("invalid", ["logits_all", "draft", "embeddings", "sequences", "outputs"])
def test_one_row_incompatible_shapes(invalid):
    ctx = SimpleNamespace(n_seq_max=1, n_outputs_max=1, embeddings=False)
    llm = SimpleNamespace(context_params=ctx, _logits_all=False, draft_model=None)
    model._require_text_batch(llm)
    if invalid == "logits_all":
        llm._logits_all = True
    elif invalid == "draft":
        llm.draft_model = object()
    elif invalid == "embeddings":
        ctx.embeddings = True
    elif invalid == "sequences":
        ctx.n_seq_max = 2
    else:
        ctx.n_outputs_max = 0
    with pytest.raises(ValueError, match="last-logits"):
        model._require_text_batch(llm)


@pytest.mark.parametrize("option", ["logits_all", "embedding", "draft_model"])
def test_one_row_rejects_before_native_dispatch(option):
    with pytest.raises(ValueError, match="Incompatible"):
        model._load_with_checkpoints(None, None, None,
                                     profile=model.NativeProfile("auto", outputs="last"), **{option: True})


def test_row_limit_is_independent(monkeypatch):
    with pytest.raises(ValueError, match="NEXT_L1_OUTPUTS"):
        replace(config.SETTINGS, next_l1_outputs="none").validate()
    assert not model._last_row_supported(SimpleNamespace())
    monkeypatch.setenv("AKANE_NEXT_L1_OUTPUTS", "stock")
    assert config._settings(*config.runtime_preference_view({}), {}).next_l1_outputs == "stock"
    with pytest.raises(ValueError, match="NEXT_L2_OUTPUTS"):
        replace(config.SETTINGS, next_l2_outputs="all").validate()


def test_installed_text_batch_contract_without_weights():
    """Both roles use Llama.eval. Exercise the native batch builder at a mocked decode boundary."""
    binding = pytest.importorskip("llama_cpp")
    from llama_cpp._internals import LlamaBatch

    if not model._last_row_supported(binding):
        pytest.skip("Unsupported binding stays on stock output limits")
    submitted = []

    def decode(batch):
        raw = batch.batch
        n = raw.n_tokens
        assert [i for i in range(n) if raw.logits[i]] == [n - 1]
        assert all(raw.n_seq_id[i] == 1 and raw.seq_id[i][0] == 0 for i in range(n))
        submitted.append(n)

    batch = LlamaBatch(n_tokens=512, embd=0, n_seq_max=1, verbose=False)
    try:
        owner = SimpleNamespace(_ctx=SimpleNamespace(kv_cache_seq_rm=lambda *args: None, decode=decode),
                                _batch=batch, n_tokens=0, n_batch=512, _logits_all=False, input_ids=[])
        # Full worker input, private/last pending/boundary/final calls, long maintenance prefill.
        for size in (272, 1, 1, 1, 1, 1099, 1):
            binding.Llama.eval(owner, list(range(size)))
        assert submitted == [272, 1, 1, 1, 1, 512, 512, 75, 1]
    finally:
        batch.close()


def test_resident_holder_rejects_ambiguous_absent_or_competing_process(monkeypatch, tmp_path):
    from app.ai.inference import resources

    only = str(resources.os.getpid()).encode()
    result = SimpleNamespace(stdout=only, stderr=b'', returncode=0)
    monkeypatch.setattr(resources.subprocess, 'run', lambda *args, **kwargs: result)
    resources.check_resident_holder(tmp_path)
    for result.stdout in (b'', b'0', only + b'\n23'):
        with pytest.raises(L2ResourceError):
            resources.check_resident_holder(tmp_path)


def test_cooperation_requires_supported_host_roles_and_permission(monkeypatch):
    config = SimpleNamespace(next_l2_concurrent=True, qualified_local_l2=True, deliberate_l2=True,
                             l2_execution_seconds=120)
    g = model.NativeProfile('on', 'on', 'qualified', (), 'last', 'last')
    q = model.NativeProfile('auto', 'auto', 'qualified', (), 'last', 'last')
    monkeypatch.setattr(session, '_QUALIFIED_PAIRS', {('on', 'last', 'auto', 'last')})
    monkeypatch.setattr(session.resources, 'calibrated_host', lambda: False)
    assert not session._cooperative_pair(config, g, q)
    monkeypatch.setattr(session.resources, 'calibrated_host', lambda: True)
    assert session._cooperative_pair(config, g, q)
    assert not session._cooperative_pair(config, replace(g, embedding='auto'), q)
    assert not session._cooperative_pair(config, g, replace(q, outputs='stock'))
    assert not session._cooperative_pair(config, g, replace(q, reason='unknown'))
    config.next_l2_concurrent = False
    assert not session._cooperative_pair(config, g, q)


def test_remote_worker_preserves_local_gemma_profile_and_guard(monkeypatch, tmp_path):
    from unittest.mock import Mock
    from scripts.gguf_fixture import metadata_only_gguf
    from test_independent_runtime import Model

    path = tmp_path / 'local.gguf'
    path.write_bytes(metadata_only_gguf('gemma4'))
    settings = replace(session.SETTINGS, next_runtime='independent', next_l1_model_path=path,
                       next_l2_model_path=None, next_l2_remote_url='https://fixture.invalid',
                       next_l2_remote_token='synthetic-remote-worker-token-for-tests',
                       next_async_delegation=True, next_auto_delegation=True, next_l2_lazy_load=False)
    monkeypatch.setattr(session, 'SETTINGS', settings)
    monkeypatch.setattr(session, 'RemoteL2', Mock(return_value=Mock(colocated=False, ready=True, timeout=3)))
    gemma = model.NativeProfile('on', 'on', 'qualified', (), 'last', 'last')
    factory = Mock(requires_exclusive_local_memory=True, return_value=Model(path, 4096, 'gemma4', []))
    factory.native_profile.return_value = gemma
    monkeypatch.setattr(session, 'NativeModel', factory)
    stop = Mock()

    def guard(construct, token, abort, **kwargs):
        assert kwargs['model_path'] == path and kwargs['name'] == 'Gemma L1'
        assert kwargs['allocation_bytes'] == 5632 * 2**20
        return construct(stop)

    monkeypatch.setattr(session, 'guarded_l2_load', guard)
    app = session.Application()
    app.root = tmp_path / 'synthetic'
    try:
        app.start()
        factory.native_profile.assert_called_once_with('L1', path, 4096, settings.next_l1_outputs,
                                                       embedding=settings.next_l1_embedding)
        factory.assert_called_once_with(path, context_size=4096, profile=gemma, load_cancelled=stop)
        status = app.runtime_status()
        assert status['l1']['embedding'] == 'on' and status['l1']['outputs'] == 'last'
        assert status['l2']['backend'] == 'remote' and 'outputs' not in status['l2']
        assert app._residency.turns is None and app._l2.scheduler.native_handoff is None
    finally:
        app.close()


@pytest.mark.parametrize('pause_at', [3, 5, 6, 7])
def test_private_pending_boundary_and_final_remain_on_worker(pause_at):
    from test_native import NativeAdapterTests

    fixture = NativeAdapterTests()
    fixture.setUp()
    binding, prompt = fixture.reasoning_prompt(((30, 30, 30, 30), (31, 248046)))
    native = fixture.native
    turns = native.turns = DeviceTurns()
    fenced = Event()
    calls = []
    original = turns.checkpoint

    def checkpoint(token, synchronize):
        calls.append(get_ident())
        if len(calls) == pause_at:
            turns.request(True)
        original(token, synchronize)

    turns.checkpoint = checkpoint
    native.synchronize = fenced.set

    def run():
        with turns.lease(fixture.token, native.synchronize):
            return list(native.stream(replace(prompt, bounded_reasoning=True), cancellation=fixture.token))

    with ThreadPoolExecutor(1) as pool:
        result = pool.submit(run)
        try:
            assert fenced.wait(2)
            with turns.lease(fixture.token, lambda: None, foreground=True):
                assert native._slot.locked() and len(calls) == pause_at and not result.done()
            assert not result.done()
        finally:
            turns.request(False)
        assert result.result(2) == ['{"text":"complete"}']
    assert len(calls) == 7 and len(set(calls)) == 1 and get_ident() not in calls
    assert binding.evaluated == [30] and [c[0] for c in binding.calls] == [prompt.tokens, (248069,)]
    assert native.last_metrics.reasoning_boundary == 'application_budget'
    assert binding.released and not native._slot.locked()


@pytest.mark.parametrize('origin', ['user_cancel', 'shutdown', 'native_resource_guard', 'deadline'])
def test_worker_wait_preserves_deadline_and_reacquires_before_drain(origin):
    turns = DeviceTurns()
    signal, fenced, drained = CancellationSignal(), Event(), Event()
    now = [0]
    token = CancellationToken(uuid4(), signal, _deadline=1, _clock=lambda: now[0])

    def run():
        with turns.lease(token, drained.set):
            turns.request(True)
            turns.checkpoint(token, fenced.set)

    with ThreadPoolExecutor(1) as pool:
        result = pool.submit(run)
        assert fenced.wait(2)
        with turns.lease(CancellationToken(uuid4(), Event()), lambda: None, foreground=True):
            if origin == 'deadline':
                now[0] = 1
            else:
                signal.set(origin)
            assert not drained.wait(.06)
        with pytest.raises(GenerationCancelled) as caught:
            result.result(2)
        assert caught.value.cause.origin == ('token_deadline' if origin == 'deadline' else origin)
        assert drained.is_set()


def test_faulted_fence_blocks_all_inference_but_allows_owner_cleanup():
    turns = DeviceTurns()
    token = CancellationToken(uuid4(), Event())

    def fail():
        raise RuntimeError('fence fault')

    with pytest.raises(RuntimeError, match='fence fault'), turns.lease(token, lambda: None):
        turns.request(True)
        turns.checkpoint(token, fail)
    for foreground in (True, False):
        with pytest.raises(L2ResourceError, match='synchronization'), turns.lease(token, fail, foreground=foreground):
            pytest.fail('Unsafe transfer')
    with turns.lease():
        assert turns._owner == get_ident()
