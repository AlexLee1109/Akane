"""Akane Next over the real loopback transport and existing popup bridge."""

from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from hashlib import sha256
import json
import runpy
import shutil
import socket
import sys
from threading import Event, Lock, Thread
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen
from unittest.mock import patch
from uuid import uuid4

import pytest

from app.companion import next_adapter, server
from app.core import config
from app.ui import popup
from app.ai.automatic_contracts import AutomaticContextPolicy
from app.ai.background.l2_memory import MemoryReading
from app.ai.background.native import AUTOMATIC_FINDING_SCHEMA
from app.ai.continuity.json_store import JSONContinuityStore
from app.ai.continuity.memory import JSONMemoryStore
from app.ai.continuity.memory_contracts import MemoryApproval
from app.ai.contracts import HistoryEntry
from app.ai.conversation.character import load_l1_prompt
from app.ai.conversation.decisions import INTENT_ONLY_FINAL_SCHEMA, INTENT_ONLY_SCHEMA
from app.ai.conversation.model import PreparedPrompt
from scripts.gguf_fixture import metadata_only_gguf


class Model:
    context_size = 4096
    model_path = Path("fixture.gguf")

    def __init__(self):
        self.prompts = []
        self.closed = False
        self.stopped = Event()

    def prepare(self, messages, *, max_tokens):
        text = "\n".join(message.content for message in messages)
        return PreparedPrompt(messages, text, (1,) * (len(text.encode()) // 3), max_tokens)

    def stream(self, prompt, *, cancellation):
        self.prompts.append(prompt)
        if prompt.json_schema in (INTENT_ONLY_SCHEMA, INTENT_ONLY_FINAL_SCHEMA):
            yield '{"mode":"reply","text":"First second"}'
        elif prompt.json_schema:
            yield '{"text":"User gave the fictional label; the assistant acknowledged it."}'
        elif prompt.messages[0].content.startswith("You are an informational task worker."):
            yield "Fixture finding from the supplied note."
        else:
            try:
                yield "First "
                if prompt.messages[-1].content == "Cancel this fixture turn.":
                    assert cancellation._signal.wait(5)
                    cancellation.raise_if_cancelled()
                if prompt.messages[-1].content == "Fail this fixture turn.":
                    raise ValueError("Fixture generator failed.")
                yield "second"
            finally:
                self.stopped.set()

    def close(self):
        self.closed = True


def http(url, path, data=None, method=None):
    return urlopen(Request(url + path, data=None if data is None else json.dumps(data).encode(),
                           headers={"Content-Type": "application/json",
                                    "Authorization": "Bearer isolated-test-credential"}, method=method), timeout=10)


def read(url, path, data=None, method=None):
    with http(url, path, data, method) as response:
        return json.load(response)


@contextmanager
def listener(companion):
    backend = server.BackgroundServer("127.0.0.1", 0, server.create_app(companion))
    url = "http://127.0.0.1:" + str(backend._socket.getsockname()[1])
    errors = []

    def run():
        try:
            backend.run()
        except Exception as error:
            errors.append(error)

    thread = Thread(target=run)
    backend._thread = thread
    thread.start()
    try:
        deadline = monotonic() + 5
        while thread.is_alive() and not backend._server.started and monotonic() < deadline:
            sleep(.01)
        assert backend._server.started, errors
        yield url
    finally:
        backend.shutdown()
    assert not errors


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    path = tmp_path.resolve() / "next"
    shared = tmp_path / "shared.gguf"
    shared.write_bytes(metadata_only_gguf("qwen35"))
    monkeypatch.setenv("AKANE_NEXT_DATA_DIR", str(path))
    monkeypatch.setenv("AKANE_NEXT_RUNTIME", "shared")
    monkeypatch.setenv("AKANE_MODEL_PATH", str(shared))
    monkeypatch.delenv("NEXT_AUTO_DELEGATION", raising=False)
    monkeypatch.setattr(config, "_local_secrets", None)
    monkeypatch.setattr(next_adapter, "SETTINGS", replace(config.load_settings(), next_auto_delegation=False))
    for module in (server, popup):
        monkeypatch.setattr(module, "SETTINGS", replace(module.SETTINGS, server_api_token="isolated-test-credential"))
    models = []

    def create(path, *, context_size=4096):
        model = Model()
        model.model_path = path
        model.context_size = context_size
        model.architecture = "gemma4" if path.name == "gemma.gguf" else "qwen35"
        models.append(model)
        return model

    monkeypatch.setattr(next_adapter, "NativeModel", create)
    return path, models


def test_both_command_modes_load_the_current_application_entry_points(monkeypatch):
    calls = []
    monkeypatch.setattr(server, "serve", lambda **_: calls.append("server"))
    monkeypatch.setattr(popup, "launch_popup", lambda: calls.append("popup"))
    for mode in ("server", "popup"):
        monkeypatch.setattr(sys, "argv", ["app", mode])
        runpy.run_module("app", run_name="__main__", alter_sys=True)
    assert calls == ["server", "popup"]
    from app.server import APP
    assert APP.state.companion.runtime_name == "akane_next"
    assert not {"app.core.inference", "app.companion.model", "app.companion.conversation"} & sys.modules.keys()


def test_popup_bridge_streams_real_http_and_reuses_server(runtime, monkeypatch):
    _, models = runtime
    companion = next_adapter.NextCompanion()
    with listener(companion) as url:
        health = read(url, "/health")
        assert (health["status"], health["runtime"], health["model_loaded"], health["model_loading"]) == (
            "ok", "akane_next", True, False,
        )
        assert health["inference"]["l1"] == health["inference"]["l2"]
        assert health["inference"]["mode"] == "shared"
        monkeypatch.setattr(popup, "SETTINGS", replace(popup.SETTINGS, popup_backend_url=url))
        client = popup.PopupApp()
        assert client.server is None
        received = []
        monkeypatch.setattr(client, "_emit_stream_event", received.append)
        client._run_message_stream("Fixture note.", "popup-test", True)
        assert [event["type"] for event in received] == ["start", "delta", "delta", "flush", "done"]
        assert received[-1]["reply"] == "First second"
        assert received[-1]["inference"] == {"route": "direct", "l1_model": "shared.gguf"}
        assert received[-1]["messages"][-1]["inference"] == received[-1]["inference"]
        assert {event["request_id"] for event in received} == {"popup-test"}
        assert len({event["generation_id"] for event in received}) == 1
        assert "Fixture note." in models[0].prompts[0].text
        system = models[0].prompts[0].messages[0].content
        assert system.split("\n\nAttributed context data", 1)[0].rstrip() == load_l1_prompt().rstrip()
        state = client.api.chat_state("popup")
        assert state["messages"][-1]["inference"] == received[-1]["inference"]
        assert state["messages"][-1]["content"] == "First second"
        assert "messages" not in client.api.chat_state("popup", False)
        assert client.api.chat_state("other")["messages"] == []
        assert client.send_command("/reset_chat")["messages"] == []
    assert client.api.chat_state("popup").get("error")
    assert len(models) == 1 and models[0].closed


@pytest.mark.parametrize("override, expected_schema", [(None, INTENT_ONLY_SCHEMA), ("true", INTENT_ONLY_SCHEMA), ("false", None)])
def test_popup_alone_starts_and_drains_its_own_akane_next_server(runtime, monkeypatch, override, expected_schema, tmp_path):
    _, models = runtime
    monkeypatch.delenv("AKANE_NEXT_RUNTIME")
    for role, name in (("L1", "gemma.gguf"), ("L2", "qwen.gguf")):
        weights = tmp_path / name
        weights.write_bytes(metadata_only_gguf("gemma4" if role == "L1" else "qwen35"))
        monkeypatch.setenv(f"AKANE_NEXT_{role}_MODEL_PATH", str(weights))
    if override is None:
        monkeypatch.delenv("AKANE_NEXT_AUTO_DELEGATION", raising=False)
    else:
        monkeypatch.setenv("AKANE_NEXT_AUTO_DELEGATION", override)
    monkeypatch.setattr(next_adapter, "SETTINGS", config.load_settings())
    with socket.create_server(("127.0.0.1", 0)) as reserved:
        port = reserved.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    monkeypatch.setattr(popup, "SETTINGS", replace(popup.SETTINGS, popup_backend_url=url))
    monkeypatch.setattr(popup, "popup_backend_is_local", lambda: True)
    client = popup.PopupApp()
    try:
        assert client.server is not None
        health = read(url, "/health")
        assert health["runtime"] == "akane_next"
        assert health["configuration"] == {
            "mode": "independent", "automatic": override != "false", "asynchronous": override != "false",
            "lazy": True, "l1_thinking": False, "l2_thinking": False,
        }
        assert health["inference"]["l1"]["architecture"] == "gemma4"
        assert health["inference"]["l2"]["lifecycle_state"] == "unloaded"
        assert health["inference"]["background"] == "admission_required"
        message = ("Independent popup launch. Describe the fictional note I mentioned earlier, "
                   "remembering that I have yet to tell you its name or contents and only want to discuss it.")
        answer = read(url, "/api/chat", {"message": message, "inference": {"route": "delegated"}})
        assert answer["outcome"] == "completed"
        assert answer["inference"] == {
            "route": "structured_reply" if expected_schema is not None else "direct",
            "l1_model": "gemma.gguf",
        }
        assert answer["messages"][-1]["inference"] == answer["inference"]
        assert "inference" not in answer["messages"][-2]
        assert [prompt.json_schema for prompt in models[0].prompts] == [expected_schema]
        brief = read(url, "/api/chat", {"message": 'Say "delegated".'})
        assert brief["inference"] == {"route": "direct", "l1_model": "gemma.gguf"}
        assert len(models[0].prompts) == 2 and models[0].prompts[-1].json_schema is None
    finally:
        client._cleanup_background_resources()
    assert len(models) == 1 and models[0].closed


def test_popup_runtime_preferences_persist_and_only_take_effect_after_restart(runtime, monkeypatch, tmp_path):
    root, _ = runtime
    settings_file = root.with_name(root.name + '.settings') / 'runtime-settings.json'
    for name, architecture in (("gemma.gguf", "gemma4"), ("qwen.gguf", "qwen35")):
        (tmp_path / name).write_bytes(metadata_only_gguf(architecture))
    monkeypatch.delenv("AKANE_NEXT_RUNTIME")
    monkeypatch.setenv("AKANE_NEXT_L1_MODEL_PATH", str(tmp_path / "gemma.gguf"))
    monkeypatch.setenv("AKANE_NEXT_L2_MODEL_PATH", str(tmp_path / "qwen.gguf"))
    monkeypatch.setattr(next_adapter, "SETTINGS", config.load_settings())
    with listener(next_adapter.NextCompanion()) as url:
        monkeypatch.setattr(popup, "SETTINGS", replace(popup.SETTINGS, popup_backend_url=url))
        client = popup.PopupApp()
        initial = client.api.runtime_preferences()
        assert initial["configured"] == initial["effective"]
        assert initial["values"]["NEXT_L2_LAZY_LOAD"] is True
        assert initial["values"]["SHOW_INFERENCE_DETAILS"] is True
        identity = read(url, "/health")["inference"]
        revision = sha256(load_l1_prompt().encode()).hexdigest()
        assert initial["prompt"] == {"active": revision, "on_disk": revision}
        hidden = client.api.runtime_preferences({"changes": {"SHOW_INFERENCE_DETAILS": False}})
        assert not hidden["restart_required"] and hidden["values"]["SHOW_INFERENCE_DETAILS"] is False
        assert popup.PopupApp().api.runtime_preferences() == hidden
        assert read(url, "/health")["inference"]["instance_id"] == identity["instance_id"]
        assert "NEXT_L1_MODEL_PATH" in initial["overrides"]
        saved = client.api.runtime_preferences({"changes": {"NEXT_L1_CONTEXT_SIZE": 3072,
                                                           "NEXT_AUTO_DELEGATION": False}})
        assert saved["restart_required"] and saved["configured"]["l1_context_size"] == 3072
        assert saved["effective"]["l1_context_size"] == 4096
        assert read(url, "/health")["configuration"]["automatic"] is True
        assert popup.PopupApp().api.runtime_preferences() == saved
        before = settings_file.read_bytes()
        assert not (root / 'runtime-settings.json').exists()
        for invalid in ({"NEXT_L1_CONTEXT_SIZE": True}, {"NEXT_RUNTIME": "invalid"},
                        {"NEXT_L1_MODEL_PATH": "missing.gguf"}, {"NEXT_L2_REMOTE_TOKEN": "fixture"},
                        {"SHOW_INFERENCE_DETAILS": "false"}):
            assert "error" in client.api.runtime_preferences({"changes": invalid})
            assert settings_file.read_bytes() == before
        with monkeypatch.context() as editable:
            editable.delenv("AKANE_NEXT_L2_MODEL_PATH")
            wrong_role = tmp_path / "wrong-role.gguf"
            wrong_role.write_bytes(metadata_only_gguf("gemma4"))
            for path, reason in ((wrong_role, "wrong-role architecture 'gemma4'"),
                                 (tmp_path / "missing.gguf", "does not exist")):
                rejected = client.api.runtime_preferences({"changes": {"NEXT_L2_MODEL_PATH": str(path)}})
                message = rejected["error"]
                assert all(value in message for value in ("L2 model file", str(path), "expected qwen35", reason,
                                                          "AKANE_NEXT_L2_MODEL_PATH"))
                assert settings_file.read_bytes() == before
        for headers in ({}, {"X-Akane-Settings": "1", "Origin": "null"}):
            request = Request(url + "/api/runtime-settings",
                              headers={"Authorization": "Bearer isolated-test-credential", **headers})
            with pytest.raises(HTTPError) as forbidden:
                urlopen(request, timeout=3)
            assert forbidden.value.code == 403
            forbidden.value.close()
        edited = load_l1_prompt() + "\nFixture edit."
        monkeypatch.setattr(next_adapter, "load_l1_prompt", lambda: edited)
        pending = client.api.runtime_preferences()
        assert pending["prompt"] == {"active": revision, "on_disk": sha256(edited.encode()).hexdigest()}
        assert read(url, "/health")["inference"]["prompt_revision"] == revision
    monkeypatch.setattr(next_adapter, "SETTINGS", config.load_settings())
    monkeypatch.setattr("app.ai.conversation.interaction.load_l1_prompt", lambda: edited)
    with listener(next_adapter.NextCompanion()) as url:
        monkeypatch.setattr(popup, "SETTINGS", replace(popup.SETTINGS, popup_backend_url=url))
        client = popup.PopupApp()
        applied = client.api.runtime_preferences()
        assert not applied["restart_required"]
        assert applied["effective"]["l1_context_size"] == 3072 and not applied["effective"]["automatic"]
        assert applied["values"]["SHOW_INFERENCE_DETAILS"] is False
        assert applied["prompt"]["active"] == applied["prompt"]["on_disk"]
        assert applied["prompt"]["active"] != revision
        assert read(url, "/health")["inference"]["instance_id"] != identity["instance_id"]
        reset = client.api.runtime_preferences({"reset": True})
        assert reset["restart_required"] and reset["configured"]["automatic"]
        assert reset["values"]["SHOW_INFERENCE_DETAILS"] is True
        assert json.loads(settings_file.read_bytes()) == {}


def test_foreground_cancel_partial_failure_recovery_and_restart(runtime):
    _, models = runtime
    with listener(next_adapter.NextCompanion()) as url:
        with http(url, "/api/chat/stream", {"message": "Cancel this fixture turn.", "request_id": "a"}) as stream:
            start, first = (json.loads(stream.readline()) for _ in range(2))
            assert first["type"] == "delta"
            assert not read(url, "/api/chat/cancel", {"request_id": "stale"})["cancelled"]
            assert read(url, "/api/chat/cancel", {"generation_id": start["generation_id"]})["cancelled"]
            cancelled = json.loads(stream.readline())
            assert (cancelled["type"], cancelled["reply"]) == ("cancelled", "First ")
            assert cancelled["messages"][-1]["outcome"] == "cancelled"
            assert "inference" not in cancelled and "inference" not in cancelled["messages"][-1]
        with http(url, "/api/chat/stream", {"message": "Fail this fixture turn."}) as stream:
            events = list(map(json.loads, stream))
        assert [e["type"] for e in events] == ["start", "delta", "error"]
        assert events[-1]["messages"][-1]["outcome"] == "failed"
        assert "retry_commit" not in events[-1]
        assert "inference" not in events[-1]
        assert read(url, "/api/chat", {"message": "Recover."})["inference"]["route"] == "direct"
        assert read(url, "/api/state?session_id=other")["messages"] == []
        assert read(url, "/api/session", {"session_id": "other"})["revision"] == 0
        assert not read(url, "/api/context?session_id=popup")["active"]
        assert read(url, "/api/context?session_id=other")["active"]
    with listener(next_adapter.NextCompanion()) as url:
        previous = read(url, "/api/state")["messages"][1::2]
        assert [row["outcome"] for row in previous] == ["cancelled", "failed", "completed"]
        assert not any("inference" in row for row in previous)
    assert len(models) == 2 and all(model.closed for model in models)


@pytest.mark.parametrize('legacy', [False, True])
def test_foreground_cancel_can_target_the_reservation_before_text(runtime, monkeypatch, legacy):
    entered, release = Event(), Event()

    class HeldModel(Model):
        architecture = 'qwen35'

        def stream(self, prompt, *, cancellation):
            if prompt.messages[-1].content == 'Hold before text.':
                entered.set()
                assert release.wait(5)
                cancellation.raise_if_cancelled()
            yield from super().stream(prompt, cancellation=cancellation)

    monkeypatch.setattr(next_adapter, 'NativeModel', lambda _path: HeldModel())
    with listener(next_adapter.NextCompanion()) as url:
        with http(url, '/api/chat/stream', {'message': 'Previous turn.', 'request_id': 'a'}) as stream:
            prior = list(map(json.loads, stream))[-1]
        assert prior['type'] == 'done'
        cancel = '/api/chat/cancel'
        assert not read(url, cancel, {'generation_id': prior['generation_id']})['cancelled']
        with http(url, '/api/chat/stream', {'message': 'Hold before text.', 'request_id': 'b'}) as stream:
            start = json.loads(stream.readline())
            assert start['type'] == 'start' and start['generation_id'] != prior['generation_id']
            key = {'session_id': 'popup', 'request_id': 'b', 'generation_id': start['generation_id']}
            try:
                assert entered.wait(2)
                for wrong in ({**key, 'generation_id': prior['generation_id']}, {**key, 'generation_id': str(uuid4())},
                              {**key, 'session_id': 'other'}, {**key, 'request_id': 'a'}):
                    assert not read(url, cancel, wrong)['cancelled']
                with pytest.raises(HTTPError) as invalid:
                    read(url, cancel, {'generation_id': None})
                assert invalid.value.code == 400
                invalid.value.close()
                target = {'session_id': 'popup'} if legacy else key
                assert read(url, cancel, target)['cancelled']
                assert read(url, cancel, target)['cancelled']
            finally:
                release.set()
            terminal, = list(map(json.loads, stream))
            assert terminal['type'] == 'cancelled' and terminal['reply'] == ''
            assert terminal['generation_id'] == start['generation_id']
        assert not read(url, cancel, key)['cancelled']
        assert read(url, '/api/chat', {'message': 'Next turn.'})['reply'] == 'First second'


@pytest.mark.parametrize('broken', [False, True])
def test_popup_bridge_correlates_a_missing_stream_terminal(monkeypatch, broken):
    client = popup.PopupApp.__new__(popup.PopupApp)
    client._stream_lock = Lock()
    client._stream_thread = None
    emitted = []

    def lines(*_args):
        yield json.dumps({'type': 'start', 'request_id': 'fixture', 'generation_id': 'reserved'})
        if broken:
            raise OSError('Synthetic link loss.')

    monkeypatch.setattr(client, '_shutdown_started', lambda: False)
    monkeypatch.setattr(client, '_emit_stream_event', emitted.append)
    monkeypatch.setattr(client, '_remote_stream_lines', lines)
    client._run_message_stream('Fixture.', 'fixture')
    start, error = emitted
    assert (start['type'], error['type']) == ('start', 'error')
    assert error['request_id'] == 'fixture' and error['generation_id'] == 'reserved'


def test_empty_gemma_reply_fails_over_http_and_stays_failed_after_restart(runtime, monkeypatch):
    class EmptyFirstGemma(Model):
        architecture = 'gemma4'

        def stream(self, prompt, *, cancellation):
            if not self.prompts:
                self.prompts.append(prompt)
                return
            yield from super().stream(prompt, cancellation=cancellation)

    models = []

    def create(_path):
        model = EmptyFirstGemma()
        models.append(model)
        return model

    monkeypatch.setattr(next_adapter, 'NativeModel', create)
    with listener(next_adapter.NextCompanion()) as url:
        with http(url, '/api/chat/stream', {'message': 'Fair.'}) as stream:
            events = list(map(json.loads, stream))
        assert [event['type'] for event in events] == ['start', 'error']
        assert events[-1]['outcome'] == 'failed'
        assert events[-1]['reply'] == ''
        assert len(models[0].prompts) == 1
        assert read(url, '/api/chat', {'message': 'Continue.'})['reply'] == 'First second'

    with listener(next_adapter.NextCompanion()) as url:
        assert [row['outcome'] for row in read(url, '/api/state')['messages'][1::2]] == ['failed', 'completed']


def test_disconnected_stream_cancels_the_actual_turn(runtime):
    _, models = runtime
    companion = next_adapter.NextCompanion()
    with listener(companion) as url:
        with http(url, "/api/chat/stream", {"message": "Cancel this fixture turn."}) as stream:
            assert json.loads(stream.readline())["type"] == "start"
            assert json.loads(stream.readline())["type"] == "delta"
        assert models[0].stopped.wait(3)
        with companion._lock:
            assert companion._lock.wait_for(lambda: companion._active is None, 3)
        assert read(url, "/api/state")["messages"][-1]["outcome"] == "cancelled"


@pytest.mark.parametrize("automatic", [False, True])
def test_memory_approval_skip_and_manual_job_attachment(runtime, monkeypatch, automatic):
    _, models = runtime
    monkeypatch.setattr(next_adapter, "SETTINGS", replace(next_adapter.SETTINGS, next_auto_delegation=automatic))
    companion = next_adapter.NextCompanion()
    with listener(companion) as url:
        original = read(url, "/api/chat", {"message": "The fictional label is Birch."})["messages"][0]
        proposal = {"source_turn_id": original["id"], "text": original["content"]}
        with pytest.raises(HTTPError) as denied:
            read(url, "/api/memory", proposal)
        assert denied.value.code == 403
        denied.value.close()
        read(url, "/api/memory", {**proposal, "confirmed": True})
        read(url, "/api/chat", {"message": "What was the Birch label?"})
        assert "User-approved" in models[0].prompts[-1].text
        read(url, "/api/chat", {"message": "What was the Birch label?", "skip_memory": True})
        assert "User-approved" not in models[0].prompts[-1].text
        assert len(read(url, "/api/memory")["facts"]) == 1
        job = read(url, "/api/background", {"task": "Report the supplied label.", "source_turn_id": original["id"]})
        job_id = next_adapter.UUID(job["job_id"])
        companion._scheduler.wait_result(next_adapter._PROFILE_ID, job_id, timeout=5)
        route = "/api/background/" + str(job_id)
        completed = read(url, route)
        assert completed["status"] == "COMPLETED" and completed["findings"][0]["sources"][0]["owner"] == "l2"
        with pytest.raises(HTTPError) as other:
            read(url, route + "/attach", {"session_id": "other"})
        assert other.value.code == 404
        other.value.close()
        read(url, route + "/attach", {})
        final = read(url, "/api/chat", {"message": "Use the worker finding."})
        assert "Fixture finding" in models[0].prompts[-1].text
        assert models[0].prompts[-1].json_schema == (INTENT_ONLY_FINAL_SCHEMA if automatic else None)
        assert read(url, route)["delivered_turn_id"] == final["messages"][-1]["id"]
        read(url, "/api/chat", {"message": "Next turn."})
        assert "Fixture finding" not in models[0].prompts[-1].text


def test_typed_memory_review_and_relevant_recall_across_companion_restart(runtime, monkeypatch):
    _, models = runtime
    monkeypatch.setenv("AKANE_POPUP_SESSION_ID", "recall")
    quote = "I prefer turn-based role-playing games."
    episode = "We talked about a Minecraft mountain base with secret tunnels."
    with listener(next_adapter.NextCompanion()) as url:
        first = read(url, "/api/chat", {"session_id": "origin", "message": quote})["messages"][0]
        second = read(url, "/api/chat", {"session_id": "origin", "message": episode})["messages"][-2]
        params = {"session_id": "origin", "source_turn_id": first["id"], "text": quote,
                  "details": {"kind": "semantic", "topics": ["play games"]}}
        pending, = read(url, "/api/memory/proposals", params)["proposals"]
        assert read(url, "/api/memory/proposals") == {"pending": 1}
        read(url, "/api/memory", {**params, "source_turn_id": second["id"], "text": episode, "confirmed": True,
                                 "details": {"kind": "episode", "framing": "discussion"}})
        with pytest.raises(HTTPError) as denied:
            read(url, f"/api/memory/proposals/{pending['id']}/approve", {"confirmed": False})
        assert denied.value.code == 403
        denied.value.close()
        read(url, "/api/chat", {"session_id": "unapproved", "message": "I need something new to play."})
        assert quote not in models[-1].prompts[-1].text

    with listener(next_adapter.NextCompanion()) as url:
        popup_client = popup.PopupApp.__new__(popup.PopupApp)
        popup_client.backend_url = url
        popup_client.static_index = Path("/fixture/index.html")
        session_query = parse_qs(urlsplit(popup_client._build_start_url()).query)
        assert session_query["session_id"] == ["recall"]
        bridge = popup.WindowApi(popup_client)
        panel = bridge.memory_request("GET", "/api/memory?session_id=origin")
        assert bridge.memory_request("GET", "/api/state") == {"error": "Invalid memory request."}
        assert bridge.memory_request("GET", "/api/memory?profile_id=other") == {"error": "Invalid memory request."}
        assert panel["proposals"][0]["id"] == pending["id"]
        assert panel["proposals"][0]["source"]["turn_id"] == first["id"]
        assert panel["facts"][0]["details"]["framing"] == "discussion"
        path = f"/api/memory/proposals/{pending['id']}/approve"
        revised = {"kind": "semantic", "topics": ["play games", "game recommendations"]}
        invalid = bridge.memory_request("POST", path, {"confirmed": True,
            "details": {**revised, "topics": ["password=fixture-only-value"]}})
        assert invalid == {"error": "Memory evidence contains credentials."}
        assert bridge.memory_request("GET", "/api/memory/proposals") == {"pending": 1}
        assert bridge.memory_request("POST", path, {"confirmed": True, "details": revised}) == {"proposals": []}
        assert bridge.memory_request("GET", "/api/memory/proposals") == {"pending": 0}
        stored, = (row for row in bridge.memory_request("GET", "/api/memory")["facts"] if row["id"] == pending["id"])
        assert stored["details"]["topics"] == revised["topics"]
        assert stored["source"] == pending["source"] and stored["text"] == quote
        read(url, "/api/chat", {"session_id": "recall", "message": "I need something new to play."})
        assert quote in models[-1].prompts[-1].text and episode not in models[-1].prompts[-1].text
        assert read(url, "/api/context?session_id=recall")["context"]["selected_memory_ids"] == [pending["id"]]
        read(url, "/api/chat", {"session_id": "hello", "message": "Hey there!"})
        assert "User-approved" not in models[-1].prompts[-1].text
        read(url, "/api/chat", {"session_id": "minecraft", "message": "What about our Minecraft base?"})
        assert episode in models[-1].prompts[-1].text
        read(url, f"/api/memory/{pending['id']}", method="DELETE")
        read(url, "/api/chat", {"session_id": "removed", "message": "Anything new to play?"})
        assert quote not in models[-1].prompts[-1].text
        assert popup.WindowApi(popup_client).send_command("/reset_chat", "recall")["messages"] == []
        assert read(url, "/api/state?session_id=origin")["messages"][-2]["content"] == episode


def test_idle_recall_indexes_an_older_approved_record_before_any_chat(runtime, monkeypatch):
    root, models = runtime
    now = datetime.now(timezone.utc)
    profile = next_adapter._PROFILE_ID
    remembered = 'I avoid video games with strict countdown timers.'
    query = 'Can you suggest something cozy to play that won’t hurry me along?'
    with JSONContinuityStore(root, profile, clock=lambda: now) as store:
        source = store.create_session()
        memory = JSONMemoryStore(store)
        for index, quote in enumerate((remembered, *(f'My catalog lists coastal edition {n}.' for n in range(9)))):
            turn = uuid4()
            store.append_turn(source.conversation_id, HistoryEntry(turn, 'user', quote),
                              HistoryEntry(turn, 'assistant', 'Fixture.'))
            offer = memory.propose(source.conversation_id, turn, quote)
            approved_at = now + timedelta(microseconds=index)
            memory.approve(offer, approval=MemoryApproval(profile, offer.memory_id, 'admit', approved_at, True),
                           expected_revision=index)

    old_encoded = Event()
    encoded = []

    def encode(_, text):
        encoded.append(text)
        if text == remembered:
            old_encoded.set()
        return (1.0, 0.0) if text in (query, remembered) else (0.0, 1.0)

    monkeypatch.setattr('app.ai.continuity.semantic._encoder', lambda encoder=object(): encoder)
    monkeypatch.setattr('app.ai.continuity.semantic._encode', encode)
    monkeypatch.setattr(next_adapter, 'mac_memory', lambda: MemoryReading(80, 1, 0, 0, available_vm_bytes=16 * 2**30))
    companion = next_adapter.NextCompanion(policy=AutomaticContextPolicy(advanced_memory=True, periodic_interval_seconds=None))
    try:
        companion.start()
        assert old_encoded.wait(4)
        assert len(encoded) == len(set(encoded)) == 10
        assert not models[-1].prompts
        active = companion.reserve('fresh', 'idle-recall', include_messages=False, text=query)
        assert companion.run_turn(active, query, skip_memory=False, on_delta=lambda _: None)['outcome'] == 'completed'
        assert remembered in models[-1].prompts[-1].text
        assert encoded[-1] == query and len(encoded) == 11
    finally:
        companion.close()


def test_memory_followups_expire_and_revalidate_the_same_session(runtime, monkeypatch):
    _, models = runtime
    anchor = "I keep thinking about tunnelling again."
    quote = "We discussed lanterns for the tunnel into a Minecraft mountain base."
    update = "We discussed glass tiles for the tunnel."
    original = Model.stream

    def reply(self, prompt, *, cancellation):
        if prompt.messages[-1].content == anchor:
            self.prompts.append(prompt)
            yield "I'd put the entrance behind a waterfall."
        else:
            yield from original(self, prompt, cancellation=cancellation)

    monkeypatch.setattr(Model, "stream", reply)
    with listener(next_adapter.NextCompanion()) as url:
        def turn(text, expected=(), *, session="recall", skip=False):
            result = read(url, "/api/chat", {"session_id": session, "message": text, "skip_memory": skip})
            context = read(url, f"/api/context?session_id={session}")["context"]
            assert context["selected_memory_ids"] == list(expected)
            return result["messages"][-2]["id"]

        first = turn(quote, session="origin")
        second = turn(update, session="origin")
        details = {"kind": "episode", "framing": "discussion"}
        params = {"session_id": "origin", "source_turn_id": first, "text": quote,
                  "details": details, "confirmed": True}
        memory, = read(url, "/api/memory", params)["memories"]
        saved = (memory["id"],)
        turn(anchor, saved)
        turn("The entrance should be hidden, though.", saved)
        turn("Would that work?", saved)
        turn("Could we do that?")
        turn(anchor, saved)
        turn("Will it rain?")
        turn("Would that work?")
        turn(anchor, saved)
        turn("Would that work?", session="elsewhere")
        turn(anchor, saved)
        turn("Would that work?", skip=True)
        turn("Would that work?")
        turn(anchor, saved)
        corrected, = read(url, f"/api/memory/{memory['id']}",
                          {**params, "source_turn_id": second, "text": update,
                           "details": {**details, "relationship": "change"}}, method="PATCH")["memories"]
        turn("Would that work?")
        turn(anchor, (corrected["id"],))
        assert update in models[0].prompts[-1].text and quote not in models[0].prompts[-1].text
        read(url, f"/api/memory/{corrected['id']}", method="DELETE")
        turn("Would that work?")
        assert update not in models[0].prompts[-1].text


def test_default_delegation_streams_once_and_blocks_replayed_and_private_jobs(runtime, monkeypatch, capsys):
    _, models = runtime
    user_text = ('Compare synthetic crates with the private marker R17. We need capacity for four boxes '
                 'and enough clearance to fit through the doorway. Only the blue crate fits.')
    finding = 'The blue crate fits because it holds enough.'

    class IntentModel(Model):
        worker_output = json.dumps({'text': finding})

        def stream(self, prompt, *, cancellation):
            self.prompts.append(prompt)
            if prompt.json_schema == INTENT_ONLY_SCHEMA:
                if prompt.messages[-1].content == user_text:
                    yield '{"mode":"delegate","context_refs":["u0"]}'
                else:
                    yield '{"mode":"reply","text":"Direct reply."}'
            elif prompt.json_schema == AUTOMATIC_FINDING_SCHEMA:
                source = json.loads(prompt.messages[-1].content)
                assert source == {'task': user_text}
                yield self.worker_output
            elif prompt.json_schema is None:
                yield 'Direct reply.'
            else:
                assert prompt.json_schema == INTENT_ONLY_FINAL_SCHEMA and finding in prompt.text
                yield '{"mode":"reply","text":"Choose the blue crate.'
                yield '"}'

    model = IntentModel()
    models.append(model)
    monkeypatch.setattr(next_adapter, 'NativeModel', lambda _path: model)
    monkeypatch.delenv('AKANE_NEXT_AUTO_DELEGATION', raising=False)
    monkeypatch.setattr(next_adapter, 'SETTINGS', replace(config.load_settings(), timing_enabled=True))
    companion = next_adapter.NextCompanion()
    with listener(companion) as url:
        body = {'message': user_text, 'request_id': 'same-client-request'}
        with http(url, '/api/chat/stream', body) as response:
            events = [json.loads(row) for row in response]
        assert events[0]['type'] == 'start' and events[-1]['type'] == 'done'
        assert ''.join(row['content'] for row in events if row['type'] == 'delta') == 'Choose the blue crate.'
        assert [prompt.json_schema for prompt in model.prompts] == [INTENT_ONLY_SCHEMA, AUTOMATIC_FINDING_SCHEMA, INTENT_ONLY_FINAL_SCHEMA]
        with pytest.raises(HTTPError) as private:
            read(url, '/api/background/' + events[0]['generation_id'])
        assert private.value.code == 404
        private.value.close()
        with pytest.raises(HTTPError) as duplicate:
            read(url, '/api/chat', body)
        assert duplicate.value.code == 409
        duplicate.value.close()
        assert len(model.prompts) == 3
        assert [row['content'] for row in read(url, '/api/state')['messages']] == [user_text, 'Choose the blue crate.']
        assert read(url, '/api/chat', {'message': 'Thanks.', 'request_id': 'new-request'})['reply'] == 'Direct reply.'
        assert model.prompts[-1].json_schema is None
        assert finding not in model.prompts[-1].text
        assert read(url, '/api/chat', {**body, 'request_id': 'new-genuine-turn'})['revision'] == 3
        assert read(url, '/api/chat', {**body, 'session_id': 'other'})['revision'] == 1

        model.worker_output = '{"text":"unfinished'
        previous_calls = len(model.prompts)
        monkeypatch.setattr(popup, 'SETTINGS', replace(popup.SETTINGS, popup_backend_url=url))
        client = popup.PopupApp()
        assert client.server is None
        failed = []
        monkeypatch.setattr(client, '_emit_stream_event', failed.append)
        client._run_message_stream(user_text, 'failed-worker')
        assert [event['type'] for event in failed] == ['start', 'error']
        assert failed[-1]['generation_id'] == failed[0]['generation_id']
        assert 'analysis could not be completed' in failed[-1]['error']
        assert failed[-1]['outcome'] == 'failed' and failed[-1]['reply'] == ''
        assert [prompt.json_schema for prompt in model.prompts[previous_calls:]] == [
            INTENT_ONLY_SCHEMA, AUTOMATIC_FINDING_SCHEMA,
        ]
        saved = read(url, '/api/state')['messages'][-1]
        assert (saved['id'], saved['content'], saved['outcome']) == (failed[-1]['generation_id'], '', 'failed')
        assert read(url, '/api/chat', {'message': 'Recovered?', 'request_id': 'after-failure'})['reply'] == 'Direct reply.'
    logged = capsys.readouterr().out
    assert 'completed-findings' in logged
    assert 'R17' not in logged and finding not in logged and 'Choose the blue crate.' not in logged
    assert model.closed


def seed(companion):
    store = companion._ensure_store()
    session = companion._session("popup")
    for index in range(4):
        turn = uuid4()
        store.append_turn(session.conversation_id,
                          HistoryEntry(turn, "user", f"Original dialogue {index}. " + "old note " * 28),
                          HistoryEntry(turn, "assistant", "Tentative reply. " * 15))


@pytest.mark.parametrize("trigger", ["periodic", "pressure"])
def test_production_adopts_valid_segments_for_both_triggers(runtime, trigger):
    _, models = runtime
    interval = .03 if trigger == "periodic" else 300
    companion = next_adapter.NextCompanion(policy=AutomaticContextPolicy(
        segment_exchanges=4, periodic_interval_seconds=interval))
    seed(companion)
    with listener(companion) as url:
        if trigger == "pressure":
            turn = read(url, "/api/chat", {"message": "Long fixture " + "word " * 900})
            assert turn["outcome"] == "completed"
        manager = companion._host.automatic
        with manager._condition:
            assert manager._condition.wait_for(
                lambda: manager.status(companion._host.session.conversation_id).state == "completed", 5)
        status = read(url, "/api/context")["context"]
        assert status["maintenance"]["trigger"] == trigger
        assert status["periodic"]["interval_seconds"] == interval
        assert len([prompt for prompt in models[0].prompts if prompt.json_schema]) == 1
        read(url, "/api/chat", {"message": "Read the older fixture."})
        assert read(url, "/api/context")["context"]["included_segments"] == ["s1"]
        assert read(url, "/api/state")["messages"][0]["content"].startswith("Original dialogue 0.")


def test_model_and_data_failures_do_not_fall_back_or_leave_an_owner(runtime, monkeypatch, tmp_path):
    path, models = runtime
    factory = next_adapter.NativeModel
    for failure in (FileNotFoundError("Missing model"), ModuleNotFoundError("Missing native binding"),
                    RuntimeError("Native initialization failed")):
        def load(_path):
            raise failure
        monkeypatch.setattr(next_adapter, "NativeModel", load)
        companion = next_adapter.NextCompanion()
        try:
            with pytest.raises(type(failure), match=str(failure)):
                companion.start()
            assert not companion.ready
        finally:
            companion.close()
    monkeypatch.setattr(next_adapter, "NativeModel", factory)
    bad = tmp_path / "not-a-directory"
    bad.write_text("invalid state path")
    companion = next_adapter.NextCompanion()
    companion.root = bad
    with pytest.raises(OSError):
        companion.start()
    companion.close()
    state = next(path.glob("profiles/*/sessions/*.json"))
    state.write_text("{broken fixture}")
    companion = next_adapter.NextCompanion()
    try:
        with pytest.raises(ValueError):
            companion.start()
        assert not models
    finally:
        companion.close()


def test_second_listener_and_store_owner_cannot_load_duplicate_model(runtime):
    _, models = runtime
    with listener(next_adapter.NextCompanion()) as url:
        port = int(url.rsplit(":", 1)[1])
        with pytest.raises(OSError):
            server.BackgroundServer("127.0.0.1", port)
        duplicate = next_adapter.NextCompanion()
        try:
            with pytest.raises(RuntimeError, match="already owns"):
                duplicate.start()
        finally:
            duplicate.close()
        assert len(models) == 1


def test_existing_state_snapshot_reads_archive_once(runtime):
    companion = next_adapter.NextCompanion()
    try:
        seed(companion)
        store = companion._ensure_store()
        with patch.object(store, "_load", wraps=store._load) as loads:
            snapshot = companion.snapshot()
        assert snapshot["revision"] == 4 and len(snapshot["turns"]) == 8
        assert loads.call_count == 1
        with (patch.object(store, "_load", wraps=store._load) as loads,
              patch.object(companion, "_inference", wraps=companion._inference) as inference):
            version = companion.snapshot(include_messages=False)
        assert version == {"revision": 4, "version": 4, "session_id": snapshot["session_id"]}
        assert loads.call_count == 1
        inference.get.assert_not_called()
    finally:
        companion.close()


def test_reservation_captures_existing_session_and_history_in_one_read(runtime):
    companion = next_adapter.NextCompanion()
    try:
        companion.start()
        seed(companion)
        with patch.object(companion._store, "_load", wraps=companion._store._load) as loads:
            reserved = companion.reserve("popup", "", include_messages=True, text="A follow-up.")
        assert len(reserved.previous) == 8 and loads.call_count == 1
        received = []
        result = companion.run_turn(reserved, "A follow-up.", skip_memory=False, on_delta=received.append)
        assert result["outcome"] == "completed" and result["revision"] == 5
        assert "".join(received) == result["reply"] == "First second"
    finally:
        companion.close()


def test_relocation_reopens_phase6c_profile_without_changing_original_data(runtime):
    path, models = runtime
    source = Path(__file__).resolve().parents[2] / "docs/step6c-native/store"
    originals = {file.relative_to(source): file.read_bytes() for file in source.rglob("*.json")}
    shutil.copytree(source, path)
    assert next_adapter.NextCompanion().root == path
    with listener(next_adapter.NextCompanion()) as url:
        state = read(url, "/api/state")
        assert state["version"] == 11
        assert any(message["outcome"] == "cancelled" for message in state["messages"])
        memory, = read(url, "/api/memory")["facts"]
        assert memory["content"] == "The blue box label is Alder."
        assert read(url, "/api/context")["context"]["periodic"]["interval_seconds"] == 300
        assert {file.relative_to(path): file.read_bytes() for file in path.rglob("*.json")} == originals
        result = read(url, "/api/chat", {"message": "Review the blue box label and the fictional shelf location."})
        assert result["messages"][:-2] == state["messages"]
        context = read(url, "/api/context")["context"]
        assert context["included_segments"] == ["s1"]
        assert context["selected_memory_ids"] == [memory["id"]]
        assert models[0].prompts[-1].text.count("The blue box label is Alder.") == 1
    assert {file.relative_to(source): file.read_bytes() for file in source.rglob("*.json")} == originals


def test_shutdown_cancels_periodic_job_before_model_close(runtime, monkeypatch):
    _, models = runtime
    entered, release = Event(), Event()
    original = Model.stream

    def blocked(self, prompt, *, cancellation):
        if prompt.json_schema:
            entered.set()
            assert release.wait(5)
            cancellation.raise_if_cancelled()
        yield from original(self, prompt, cancellation=cancellation)

    monkeypatch.setattr(Model, "stream", blocked)
    companion = next_adapter.NextCompanion(policy=AutomaticContextPolicy(
        segment_exchanges=4, periodic_interval_seconds=.03))
    seed(companion)
    with listener(companion):
        manager = companion._host.automatic
        assert entered.wait(3)
        job = companion._scheduler.get_job(next_adapter._PROFILE_ID, manager.last_operation.job_id)
        thread = Thread(target=companion.close)
        thread.start()
        try:
            assert job.cancellation._signal.wait(3)
            assert not models[0].closed
        finally:
            release.set()
            thread.join(5)
        assert not thread.is_alive() and models[0].closed
        assert not manager._thread.is_alive()


def test_legacy_audit_preserves_records_and_never_approves_memories(tmp_path):
    audit_file = Path(__file__).resolve().parents[2] / "scripts/audit_v2_history.py"
    audit = runpy.run_path(str(audit_file))["audit"]
    state = {"schema_version": 20, "profiles": {"old": {"conversations": {
        "good": {"turns": [
            {"id": "user", "role": "user", "content": "Real fixture statement.", "created_at": 1},
            {"id": "assistant", "role": "assistant", "content": "Fixture reply.", "created_at": 2},
        ]}, "incomplete": {"turns": [{"role": "user", "content": "Keep me."}]},
    }, "memories": [{"title": "unsupported draft"}, {"confirmed": True}]}}}
    path = tmp_path / "v2.json"
    raw = json.dumps(state, indent=3).encode()
    path.write_bytes(raw)
    result = audit(path)
    assert result["pairs_without_outcome"] == 1
    assert result["incompatible_sessions"] == 1 and result["memories_withheld"] == 2
    assert path.read_bytes() == raw and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("outcome", ["ready", "cancelled", "failed", "timeout", "preempt-stream", "preempt-json"])
def test_short_contextual_task_uses_one_local_native_slot(runtime, monkeypatch, tmp_path, outcome):
    from contextlib import nullcontext
    from uuid import UUID

    from app.ai.background.l2_memory import UNIFIED_NATIVE_MEMORY, L2ResourceError, MemoryReading

    gemma, qwen = (tmp_path / name for name in ("gemma.gguf", "qwen.gguf"))
    gemma.write_bytes(metadata_only_gguf("gemma4"))
    qwen.write_bytes(metadata_only_gguf("qwen35"))
    settings = replace(config.load_settings(), next_runtime="independent", next_l1_model_path=gemma,
                       next_l2_model_path=qwen, next_l2_lazy_load=True, next_l1_context_size=4096,
                       next_l2_context_size=2048, next_async_delegation=True, next_auto_delegation=True,
                       next_l2_execution_seconds=60.0, next_l2_concurrent=False)
    monkeypatch.setattr(next_adapter, "SETTINGS", settings)
    live, lifecycle, prompt_views = [], [], []
    entered, release = Event(), Event()
    elapsed = 0.0
    earlier = "The trail crosses a bog. We have twelve planks and can put stepping stones along the ridge."
    followup = "Work out the safest route."
    finding = "Use the ridge with stepping stones and reserve the twelve planks for stable ground."

    class ExclusiveModel(Model):
        def close(self):
            assert live == [self.model_path.name]
            live.pop()
            lifecycle.append(("close", self.model_path.name))
            super().close()

        def stream(self, prompt, *, cancellation):
            nonlocal elapsed
            if self.architecture == "qwen35":
                data = json.loads(prompt.messages[-1].content)
                assert data == {"task": followup, "earlier_context": earlier}
                prompt_views.append(data)
                entered.set()
                while not release.wait(0.01):
                    cancellation.raise_if_cancelled()
                if outcome == "ready":
                    elapsed += 31.0
                elif outcome == "timeout":
                    elapsed += 61.0
                cancellation.raise_if_cancelled()
                yield json.dumps({"text": finding})
                return
            if prompt.raw_grammar:
                user_text = next(message.content for message in reversed(prompt.messages) if message.role == "user")
                if user_text == followup:
                    assert any("attached_task_quote" in item.content and earlier in item.content
                               for item in prompt.messages if item.role in ("reference", "tool"))
                    yield "D"
                else:
                    yield "R"
                    yield ": "
                    yield "Keeping the ridge in mind."
                return
            if prompt.json_schema == INTENT_ONLY_FINAL_SCHEMA:
                assert followup in prompt.text and earlier not in prompt.text
                yield '{"mode":"reply","text":"I’ll work out the route."}'
                return
            assert finding in prompt.text
            yield "Take the ridge with stepping stones. Save all twelve planks for firm ground."

    def factory(path, *, context_size, load_cancelled):
        assert not live and not load_cancelled()
        live.append(path.name)
        lifecycle.append(("open", path.name))
        model = ExclusiveModel()
        model.model_path, model.context_size = path, context_size
        model.architecture = "gemma4" if path == gemma else "qwen35"
        model.supports_spoken_decisions = path == gemma
        return model

    def guard(factory, cancellation, on_abort, *, model_path, allocation_bytes, memory_policy, **kwargs):
        nonlocal elapsed
        demand = (UNIFIED_NATIVE_MEMORY.gemma_allocation_bytes if model_path == gemma
                  else UNIFIED_NATIVE_MEMORY.qwen_allocation_bytes)
        assert memory_policy is UNIFIED_NATIVE_MEMORY and allocation_bytes == demand and not live
        if outcome == "failed" and model_path == qwen:
            raise L2ResourceError("Controlled admission denial.")
        if outcome in ("ready", "timeout") and model_path == qwen:
            elapsed += 35.0
        return factory(lambda: cancellation.cancelled)

    def check_holders(path, **kwargs):
        assert path.name not in live

    factory.requires_exclusive_local_memory = True
    monkeypatch.setattr(next_adapter, "NativeModel", factory)
    monkeypatch.setattr(next_adapter, "guarded_l2_load", guard)
    monkeypatch.setattr(next_adapter, "check_model_holders", check_holders)
    monkeypatch.setattr(next_adapter, "guard_sequential_work", lambda _token, **_: nullcontext())
    monkeypatch.setattr(next_adapter, "mac_memory", lambda: MemoryReading(60, 1, 0, 0, available_vm_bytes=12 * 2**30))
    policy = AutomaticContextPolicy(periodic_interval_seconds=None)
    companion = next_adapter.NextCompanion(policy=policy)

    def stream(url, data):
        with http(url, "/api/chat/stream", data) as response:
            return [json.loads(row) for row in response]

    with listener(companion) as url:
        def clock():
            return monotonic() + elapsed

        companion._scheduler._clock = companion._host.executor._clock = clock
        other = stream(url, {"message": "Another session's note.", "request_id": "private", "session_id": "other"})[-1]
        prior = stream(url, {"message": earlier, "request_id": "earlier"})[-1]
        assert prior["reply"] == "Keeping the ridge in mind."
        assert read(url, "/api/state")["background_tasks"]["local_task_context"] is True
        payload = {"message": followup, "request_id": "work", "context_turn_id": prior["generation_id"]}
        wrong = stream(url, {**payload, "context_turn_id": other["generation_id"]})
        assert [event["type"] for event in wrong] == ["error"]
        accepted = stream(url, payload)[-1]
        assert accepted.get("reply") == "I’ll work out the route.", (accepted, companion._host._delegation_audit.get("error"))
        task = accepted["task"]
        route = f'/api/tasks/{task["task_id"]}'
        try:
            if outcome != "failed":
                assert entered.wait(3)
                assert live == [qwen.name]
                with pytest.raises(HTTPError) as unavailable:
                    read(url, "/health")
                with unavailable.value as response:
                    assert response.code == 503
                    assert json.load(response)["inference"]["l1"]["lifecycle_state"] == "background"
                draft = {"message": "An unsent draft.", "request_id": "draft"}
                if outcome == "preempt-stream":
                    deferred = stream(url, draft)
                    assert [event["type"] for event in deferred] == ["error"] and deferred[-1]["retry_input"]
                elif outcome == "preempt-json":
                    with pytest.raises(HTTPError) as deferred_http:
                        read(url, "/api/chat", draft)
                    with deferred_http.value as response:
                        assert response.code == 409
                        assert json.load(response)["retry_input"] is True
                if outcome == "cancelled":
                    read(url, route + "/cancel", {})
        finally:
            release.set()
        result = companion._scheduler.wait_result(next_adapter._PROFILE_ID, UUID(task["task_id"]), timeout=5)
        status = read(url, route)
        assert live == [gemma.name]
        assert "An unsent draft." not in [row["content"] for row in read(url, "/api/state")["messages"]]
        if outcome == "ready":
            assert len(result.payload.findings[0].sources) == 3
            assert len(prompt_views) == 1
            deadline = monotonic() + 3
            while status["status"] == "ready" and monotonic() < deadline:
                sleep(.01)
                status = read(url, route)
            assert status["status"] == "consumed", status
            snapshot = read(url, "/api/state")
            messages = snapshot["messages"]
            assert snapshot["version"] == 3
            assert companion.snapshot(include_messages=False)["revision"] == 2
            assert [row["content"] for row in messages if row["role"] == "user"] == [earlier, followup]
            assert messages[-1]["role"] == "assistant" and "twelve planks" in messages[-1]["content"]
            assert lifecycle[-3:] == [("open", qwen.name), ("close", qwen.name), ("open", gemma.name)]
            replay = stream(url, payload)[-1]
            assert replay["generation_id"] == accepted["generation_id"]
            assert stream(url, {key: value for key, value in payload.items() if key != "context_turn_id"})[-1]["type"] == "error"
        else:
            expected = "failed" if outcome in ("failed", "timeout") else "cancelled"
            assert status["status"] == expected
            assert result.payload is None
            assert not list((companion.root / "profiles").rglob("findings/*.json"))
            if outcome == "failed":
                assert not entered.is_set() and status["failure"] == "l2_load"
            elif outcome == "timeout":
                assert result.execution_timed_out and status["failure"] == "execution_timeout"
                assert result.cancellation_cause.origin == "background_lease"
            elif outcome == "cancelled":
                assert not result.execution_timed_out and result.cancellation_cause.origin == "background_cancel"
            else:
                assert not result.execution_timed_out and result.cancellation_cause.origin == "foreground_preemption"
                assert stream(url, draft)[-1]["reply"] == "Keeping the ridge in mind."
        assert read(url, "/health")["model_loaded"] is True
    assert not live

    if outcome == "ready":
        reopened = next_adapter.NextCompanion(policy=policy)
        with listener(reopened) as url:
            state = read(url, "/api/state")
            assert state["version"] == 3
            assert reopened.snapshot(include_messages=False)["revision"] == 2
            committed = [{key: value for key, value in row.items() if key != "inference"} for row in messages]
            assert state["messages"] == committed
            tasks = read(url, "/api/tasks")
            assert tasks["runtime_epoch"] != task["runtime_epoch"]
            assert all(row["task_id"] != task["task_id"] for row in tasks["tasks"])
        assert not live
