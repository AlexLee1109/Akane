"""Native task transport must remain authenticated and session scoped."""
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4
import json

from app.ui import popup


def test_task_bridge_routes_and_validation(monkeypatch):
    api = popup.WindowApi(SimpleNamespace(backend_url="http://127.0.0.1:8000"))
    opener = Mock()
    monkeypatch.setattr(popup, "_LOOPBACK_OPENER", opener)
    monkeypatch.setattr(api, "request_headers", lambda: {"Authorization": "Bearer fixture"})
    opener.open.return_value = BytesIO(b'{"tasks": [], "runtime_epoch": "fixture"}')
    session = "popup & other=1"
    assert api.list_background_tasks(session)["tasks"] == []
    request = opener.open.call_args.args[0]
    assert request.get_method() == "GET"
    assert urlsplit(request.full_url).path == "/api/tasks"
    assert parse_qs(urlsplit(request.full_url).query) == {"session_id": [session]}
    assert request.get_header("Authorization") == "Bearer fixture"
    assert opener.open.call_args.kwargs["timeout"] == 5
    task_id = str(uuid4())
    opener.open.return_value = BytesIO(b'{"status": "cancelled"}')
    assert api.cancel_background_task(session, task_id)["status"] == "cancelled"
    request = opener.open.call_args.args[0]
    assert request.get_method() == "POST"
    assert urlsplit(request.full_url).path == f"/api/tasks/{task_id}/cancel"
    assert json.loads(request.data) == {"session_id": session}
    assert request.get_header("Authorization") == "Bearer fixture"
    opener.reset_mock()
    assert "error" in api.cancel_background_task(session, "../../health")
    assert "error" in api.list_background_tasks("x" * 201)
    assert "error" in api.list_background_tasks(None)
    api.app.backend_url = "http://example.com"
    assert "error" in api.list_background_tasks(session)
    opener.open.assert_not_called()


def test_task_bridge_reports_http_failure(monkeypatch):
    api = popup.WindowApi(SimpleNamespace(backend_url="http://127.0.0.1:8000"))
    opener = Mock()
    monkeypatch.setattr(popup, "_LOOPBACK_OPENER", opener)
    monkeypatch.setattr(api, "request_headers", lambda: {"Authorization": "Bearer fixture"})
    opener.open.side_effect = HTTPError("http://127.0.0.1:8000/api/tasks", 409, "Conflict", {},
                                       BytesIO(b'{"error": "Archive conflict"}'))
    assert api.list_background_tasks("popup") == {"error": "Archive conflict", "http_status": 409}
