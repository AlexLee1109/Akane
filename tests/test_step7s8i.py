"""Session isolation, native build selection and admission probe contracts."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.ai.inference import model, resources


def session_switch():
    backend = SimpleNamespace(n_tokens=6, input_ids=[2, 10, 20, 30, 40, 50], reset=Mock())
    backend._ctx = SimpleNamespace(kv_cache_seq_rm=Mock(return_value=True))
    owner = model.NativeModel.__new__(model.NativeModel)
    owner._llm = backend
    owner._prefix_context = backend._ctx
    owner._prefix_positions = Mock(side_effect=[(0, 5), (0, 2)])
    owner._system_tokens = (2, 10, 20)
    profile, created = uuid4(), datetime.now(timezone.utc)
    owner._live_prompt_scope = ((profile, uuid4(), created), ('grammar', 256))
    prompt = model.PreparedPrompt((), '', tuple(backend.input_ids), 256, raw_grammar='grammar',
                                  static_prefix=owner._system_tokens, reuse_scope=(profile, uuid4(), created))
    return owner, backend, prompt


@pytest.mark.parametrize('retain', [True, False])
def test_switch_removes_even_identical_dialogue_and_never_donates_attachments(retain):
    owner, backend, prompt = session_switch()
    donor, reused = owner._prepare_context(replace(prompt, retain_prefix=retain))
    assert reused == backend.n_tokens == 3
    backend._ctx.kv_cache_seq_rm.assert_called_once_with(0, 3, -1)
    assert donor == ((prompt.reuse_scope, ('grammar', 256)) if retain else None)
    assert owner._live_prompt_scope is None


@pytest.mark.parametrize('case', ['profile', 'incarnation', 'caller', 'ids', 'truncated', 'prune',
                                  'positions', 'context', 'discard'])
def test_switch_requires_a_complete_live_verified_frame(case):
    owner, backend, prompt = session_switch()
    profile, session, created = owner._live_prompt_scope[0]
    if case == 'profile':
        prompt = replace(prompt, reuse_scope=(uuid4(), uuid4(), created))
    elif case == 'incarnation':
        prompt = replace(prompt, reuse_scope=(profile, session, created + timedelta(seconds=1)))
    elif case == 'caller':
        prompt = replace(prompt, static_prefix=prompt.tokens[:4])
    elif case == 'ids':
        backend.input_ids[2] = 99
    elif case == 'truncated':
        prompt = replace(prompt, tokens=prompt.static_prefix)
    elif case == 'prune':
        backend._ctx.kv_cache_seq_rm.return_value = False
    elif case == 'positions':
        owner._prefix_positions.side_effect = [(0, 5), (0, 3)]
    elif case == 'context':
        owner._prefix_context = object()
    else:
        owner.discard_prefix()
    assert owner._prepare_context(prompt)[1] == 0
    backend.reset.assert_called_once()
    if case not in ('positions', 'prune'):
        backend._ctx.kv_cache_seq_rm.assert_not_called()


def test_unknown_selected_library_is_not_qualified_by_the_package(tmp_path):
    lib = tmp_path/'libllama.dylib'
    lib.write_bytes(b'not the installed library')
    api = SimpleNamespace(_lib=SimpleNamespace(_name=str(lib)))
    assert not model._supported_binding(SimpleNamespace(__version__='0.3.38', llama_cpp=api))


@pytest.mark.parametrize('build, lazy', [(model._STOCK_LLAMA, False), (model._EFFICIENT_LLAMA, True)])
def test_only_verified_separate_input_can_use_new_loader(tmp_path, monkeypatch, build, lazy):
    pytest.importorskip('llama_cpp')
    import hashlib
    path = tmp_path/'model.gguf'
    path.write_bytes(b'known')
    monkeypatch.setitem(model._LAYOUTS, 'L2', (path.name, 2048, 5, 5, hashlib.sha256(b'known').hexdigest()))
    monkeypatch.setattr(model, '_supported_binding', lambda _: build)
    monkeypatch.setattr(model, '_last_row_supported', lambda _: True)
    profile = model.native_profile('L2', path, 2048, 'last')
    assert profile.lazy_input is lazy and profile.outputs == 'last'
    assert not model.native_profile('L2', path, 2048, 'stock').lazy_input
    path.write_bytes(b'other')
    assert not model.native_profile('L2', path, 2048, 'last').lazy_input


def test_probe_runs_fresh_bounded_commands_and_fails_closed(monkeypatch):
    query = Mock(side_effect=['System-wide memory free percentage: 52%', '1\nused = 3.00M', 'incomplete'])
    monkeypatch.setattr(resources.subprocess, 'check_output', query)
    with pytest.raises(resources.L2ResourceError):
        resources.mac_memory()
    assert [call.args[0][0] for call in query.call_args_list] == [
        '/usr/bin/memory_pressure', '/usr/sbin/sysctl', '/usr/bin/vm_stat']
    for call in query.call_args_list:
        assert call.kwargs['timeout'] == 2 and call.kwargs['close_fds'] is False
