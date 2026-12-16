import json
import math
import os
import re
import socket
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, quote, urlencode, urljoin, urlsplit
from urllib.error import HTTPError, URLError
import urllib.request
import threading
import time

import webview

from app.core.config import SETTINGS, popup_backend_is_local

try:
    import AppKit
    from PyObjCTools import AppHelper
except ImportError:  # pragma: no cover - macOS-only popup behavior
    AppKit = None
    AppHelper = None

AVATAR_RIGHT_MARGIN = -145
AVATAR_BOTTOM_MARGIN = -50
DEFAULT_SESSION_ID = "popup"
COMPANION_WIDTH = 460
COMPANION_HEIGHT = 560
COMPANION_CANVAS_WIDTH = 860
WINDOW_TITLE = "Akane"
MOUSE_UPDATE_INTERVAL = 1 / 60
# Let pywebview resolve the JS bridge call before destroying its WKWebView.
CUSTOM_CLOSE_DELAY = 0.05
_TIMING_ENABLED = SETTINGS.timing_enabled
SHUTDOWN_RUNNING = "running"
SHUTDOWN_CLOSING = "closing"
SHUTDOWN_CLOSED = "closed"
_MEMORY_ROUTE = re.compile(r'/api/memory(?:/(?:[a-f0-9-]{36}|proposals(?:/[a-f0-9-]{36}(?:/approve)?)?))?')


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def _log_popup_timing(**values: float | int) -> None:
    if not _TIMING_ENABLED:
        return
    parts = []
    for key, value in values.items():
        if isinstance(value, float):
            parts.append(f"{key}={value:.3f}s")
        else:
            parts.append(f"{key}={value}")
    print(f"[Akane:popup:timing] {' '.join(parts)}", flush=True)


@dataclass(frozen=True)
class Frame:
    x: int
    y: int
    width: int
    height: int


class PopupLayout:
    """Single companion window anchored to the bottom-right corner."""

    def __init__(self, screen):
        if screen is None:
            self.screen_x = 0
            self.screen_y = 0
            self.screen_width = COMPANION_WIDTH
            self.screen_height = COMPANION_HEIGHT
            self.frames = {
                "companion": Frame(0, 0, COMPANION_CANVAS_WIDTH, COMPANION_HEIGHT),
            }
            return
        f = screen.frame()

        self.screen_x = int(f.origin.x)
        self.screen_y = int(f.origin.y)
        self.screen_width = int(f.size.width)
        self.screen_height = int(f.size.height)

        # Preserve the original 460px companion region at EXACTLY the same
        # screen position.  Only transparent canvas is added to its left.
        original_x = (
            self.screen_x + self.screen_width - COMPANION_WIDTH - AVATAR_RIGHT_MARGIN
        )
        left_extension = COMPANION_CANVAS_WIDTH - COMPANION_WIDTH
        window_x = original_x - left_extension
        window_y = self.screen_y + self.screen_height - COMPANION_HEIGHT - AVATAR_BOTTOM_MARGIN

        self.frames = {
            "companion": Frame(window_x, window_y, COMPANION_CANVAS_WIDTH, COMPANION_HEIGHT),
        }


class WindowApi:
    def __init__(self, app) -> None:
        self.app = app

    def close_window(self) -> None:
        self.app.close_all_windows()

    def minimize_window(self) -> None:
        self.app.minimize_all_windows()

    def send_message_stream(self, message: str, request_id: str = "", trace_ttft: bool = False,
                            use_task: dict | None = None, session_id: str = DEFAULT_SESSION_ID,
                            context_turn_id: str | None = None) -> None:
        options = {'context_turn_id': context_turn_id} if context_turn_id is not None else {}
        self.app.send_message_stream(message, request_id, trace_ttft, use_task, session_id, **options)

    def send_command(self, message: str, session_id: str = DEFAULT_SESSION_ID) -> dict:
        return self.app.send_command(message, session_id)

    def request_headers(self) -> dict[str, str]:
        return (
            {"Authorization": f"Bearer {SETTINGS.server_api_token}"}
            if SETTINGS.server_api_token
            else {}
        )

    def runtime_preferences(self, data: dict | None = None) -> dict:
        if not popup_backend_is_local() or urlsplit(self.app.backend_url).scheme != 'http':
            return {'error': 'Runtime preferences are available on the local companion.'}
        headers = {**self.request_headers(), 'X-Akane-Settings': '1'}
        if data is not None:
            headers['Content-Type'] = 'application/json'
        request = urllib.request.Request(
            urljoin(f'{self.app.backend_url}/', 'api/runtime-settings'),
            headers=headers, data=json.dumps(data).encode() if data is not None else None,
        )
        resetting = isinstance(data, dict) and data.get('forget_all') is True
        try:
            with urllib.request.urlopen(request, timeout=180 if resetting else 5) as response:
                return json.load(response)
        except HTTPError as error:
            with error:
                return json.load(error)
        except (OSError, URLError):
            if resetting:
                return {'error': 'Reset result unknown. Do not retry automatically.'}
            return {'error': 'Could not reach the local companion.'}

    def memory_request(self, method: str, target: str, data: dict | None = None) -> dict:
        endpoint = urlsplit(target)
        if (method not in ('GET', 'POST', 'PATCH', 'DELETE') or endpoint.scheme or endpoint.netloc
                or endpoint.fragment or not _MEMORY_ROUTE.fullmatch(endpoint.path)
                or (endpoint.query and (method != 'GET' or endpoint.path != '/api/memory'
                    or set(parse_qs(endpoint.query, keep_blank_values=True)) != {'session_id'}))
                or (data is not None and (not isinstance(data, dict) or method not in ('POST', 'PATCH')))):
            return {'error': 'Invalid memory request.'}
        return self._loopback_json(method, endpoint.geturl(), data=data)

    def chat_state(self, session_id: str, include_messages: bool = True) -> dict:
        if not isinstance(session_id, str) or len(session_id) > 200 or type(include_messages) is not bool:
            return {'error': 'Invalid chat state request.'}
        query = urlencode({'session_id': session_id, 'include_messages': int(include_messages)})
        return self._loopback_json('GET', f'/api/state?{query}')

    def list_background_tasks(self, session_id: str) -> dict:
        if not isinstance(session_id, str) or not session_id or len(session_id) > 200:
            return {'error': 'Invalid task session.'}
        query = urlencode({'session_id': session_id})
        return self._loopback_json('GET', f'/api/tasks?{query}', include_http_status=True)

    def cancel_background_task(self, session_id: str, task_id: str) -> dict:
        if (not isinstance(session_id, str) or not session_id or len(session_id) > 200
                or not isinstance(task_id, str)
                or not re.fullmatch(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', task_id)):
            return {'error': 'Invalid task cancellation request.'}
        return self._loopback_json('POST', f'/api/tasks/{task_id}/cancel',
                                   data={'session_id': session_id}, include_http_status=True)

    def _loopback_json(self, method: str, target: str, *, data: dict | None = None,
                       include_http_status: bool = False) -> dict:
        # Only fixed or validated editor, history and task routes can call this.
        backend = urlsplit(self.app.backend_url)
        if (backend.scheme != 'http' or backend.hostname not in ('127.0.0.1', 'localhost', '::1')
                or backend.username is not None or backend.password is not None):
            return {'error': 'This request is available on the local companion.'}
        url = f'{backend.scheme}://{backend.netloc}{target}'
        headers = self.request_headers()
        if data is not None:
            headers['Content-Type'] = 'application/json'
        request = urllib.request.Request(url, data=json.dumps(data).encode() if data is not None else None,
                                         headers=headers, method=method)
        try:
            with _LOOPBACK_OPENER.open(request, timeout=5) as response:
                return json.load(response)
        except HTTPError as error:
            with error:
                try:
                    detail = json.load(error)
                except (OSError, ValueError):
                    detail = None
                message = detail.get('error') if isinstance(detail, dict) else None
                result = {'error': message or 'The local companion could not complete that request.'}
                if include_http_status:
                    result['http_status'] = error.code
                return result
        except (OSError, ValueError):
            return {'error': 'Could not reach the local companion.'}

    def toggle_composer(self) -> None:
        self.app.toggle_composer()

    def viewport_bounds(self) -> dict[str, float] | None:
        return self.app.viewport_bounds()

    def update_interactive_regions(
        self,
        regions: list[dict],
        passthrough_regions: list[dict],
    ) -> None:
        self.app.update_interactive_regions(regions, passthrough_regions)


class PopupApp:
    def __init__(self):
        self.server = None
        self.api = WindowApi(self)
        self.backend_url = SETTINGS.popup_backend_url.rstrip("/")
        self.static_index = Path(__file__).parent / "static" / "index.html"
        self.windows: dict[str, object] = {}
        self._shutdown_lock = threading.Lock()
        self._shutdown_state = SHUTDOWN_RUNNING
        self._native_close_requested = False
        self._cleanup_started = False
        self._composer_visible = True
        self._stream_lock = threading.Lock()
        self._stream_thread: threading.Thread | None = None
        self._stream_response = None
        self._stream_cancelled = threading.Event()
        self._region_lock = threading.Lock()
        self._interactive_regions: tuple[Frame, ...] = ()
        self._passthrough_regions: tuple[Frame, ...] = ()
        self._local_mouse_monitor = None
        self._global_mouse_monitor = None
        self._mouse_update_pending = False
        self._last_mouse_update_at = 0.0
        self._mouse_capture = False
        self._ensure_server()

    def _shutdown_started(self) -> bool:
        return getattr(self, "_shutdown_state", SHUTDOWN_RUNNING) != SHUTDOWN_RUNNING

    def _emit_stream_event(self, payload: dict) -> None:
        if self._shutdown_started():
            return
        window = self.windows.get("companion")
        if window is None or self._shutdown_started():
            return
        try:
            event = json.dumps(payload)
            window.evaluate_js(
                "window.__akaneStreamEvent && "
                f"window.__akaneStreamEvent({event});"
            )
        except Exception:
            return

    def _run_message_stream(self, message: str, request_id: str = "",
                            trace_ttft: bool = False, started_at: float = 0.0,
                            use_task: dict | None = None, session_id: str = DEFAULT_SESSION_ID,
                            context_turn_id: str | None = None) -> None:
        started_at = started_at or time.perf_counter()
        first_line_at = None
        first_delta_at = None
        trace_metrics = {} if trace_ttft else None
        line_count = 0
        generation_id = ''
        terminal = False
        message = str(message or "").strip()
        if self._shutdown_started():
            return
        if not message:
            self._emit_stream_event({"type": "error", "error": "Message is empty.", "request_id": request_id})
            return
        try:
            selection = {'use_task': use_task} if use_task is not None else {}
            if context_turn_id is not None:
                selection['context_turn_id'] = context_turn_id
            for line in self._remote_stream_lines(message, session_id, request_id, trace_ttft, **selection):
                if self._shutdown_started():
                    break
                line_count += 1
                line_at = time.perf_counter()
                if first_line_at is None:
                    first_line_at = line_at
                event = self._emit_stream_line(line, trace_metrics, started_at, line_at)
                if event and event.get('type') == 'start':
                    generation_id = event.get('generation_id', '')
                if event and event.get('type') in ('done', 'error', 'cancelled'):
                    terminal = True
                if (first_delta_at is None and event and event.get("type") == "delta"
                        and str(event.get("content", "")).strip()):
                    first_delta_at = line_at
            done_at = time.perf_counter()
            _log_popup_timing(
                first_line=(first_line_at or done_at) - started_at,
                first_delta=(first_delta_at or done_at) - started_at,
                total=done_at - started_at,
                lines=line_count,
            )
            if not terminal and not self._shutdown_started():
                self._emit_stream_event({"type": "error", "error": "The reply connection closed before completion.",
                                         "request_id": request_id, "generation_id": generation_id})
        except Exception as exc:
            done_at = time.perf_counter()
            _log_popup_timing(
                first_line=(first_line_at or done_at) - started_at,
                first_delta=(first_delta_at or done_at) - started_at,
                total=done_at - started_at,
                lines=line_count,
            )
            if not terminal and not self._shutdown_started():
                self._emit_stream_event({"type": "error", "error": str(exc), "request_id": request_id,
                                         "generation_id": generation_id})
        finally:
            with self._stream_lock:
                if self._stream_thread is threading.current_thread():
                    self._stream_thread = None

    def _emit_stream_line(self, line: str | bytes, trace_metrics: dict | None = None,
                          started_at: float = 0.0, line_at: float = 0.0) -> dict | None:
        if isinstance(line, bytes):
            line = line.decode("utf-8", errors="replace")
        line = str(line or "").strip()
        if not line:
            return None
        event = json.loads(line)
        first_visible = (
            trace_metrics is not None and "popup_first_readline_ms" not in trace_metrics
            and event.get("type") == "delta" and str(event.get("content", "")).strip()
        )
        if first_visible:
            trace_metrics["popup_first_readline_ms"] = (line_at - started_at) * 1000
        if trace_metrics is not None and event.get("type") == "done":
            event["popup_ttft"] = dict(trace_metrics)
        bridge_started_at = time.perf_counter() if first_visible else 0.0
        self._emit_stream_event(event)
        if first_visible:
            trace_metrics["popup_first_evaluate_js_ms"] = (
                time.perf_counter() - bridge_started_at
            ) * 1000
        return event

    def _remote_stream_lines(self, message: str, session_id: str,
                             request_id: str = "", trace_ttft: bool = False, *, use_task: dict | None = None,
                             context_turn_id: str | None = None):
        stream_cancelled = getattr(self, "_stream_cancelled", threading.Event())
        stream_lock = getattr(self, "_stream_lock", threading.Lock())
        payload = json.dumps(
            {
                "message": message,
                "session_id": session_id,
                "source": "popup",
                "skip_memory": False,
                "request_id": request_id,
                "trace_ttft": trace_ttft,
                **({'use_task': use_task} if use_task is not None else {}),
                **({'context_turn_id': context_turn_id} if context_turn_id is not None else {}),
            },
            ensure_ascii=False,
        ).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/x-ndjson",
        }
        if SETTINGS.server_api_token:
            headers["Authorization"] = f"Bearer {SETTINGS.server_api_token}"
        request = urllib.request.Request(
            urljoin(f"{self.backend_url}/", "api/chat/stream"),
            data=payload,
            headers=headers,
            method="POST",
        )
        response = None
        try:
            if stream_cancelled.is_set():
                return
            response = urllib.request.urlopen(request, timeout=600)
            with stream_lock:
                if stream_cancelled.is_set():
                    response.close()
                    return
                self._stream_response = response
            with response:
                while True:
                    if stream_cancelled.is_set():
                        break
                    line = response.readline()
                    if not line:
                        break
                    yield line
        except HTTPError as exc:
            detail = exc.reason
            try:
                body = exc.read().decode("utf-8", errors="replace")
                payload = json.loads(body)
                detail = payload.get("error") or payload.get("detail") or body
            except Exception:
                pass
            if exc.code == 401:
                raise RuntimeError(
                    "The backend rejected the popup credentials (HTTP 401). Set "
                    "AKANE_SERVER_API_TOKEN to match the server."
                ) from exc
            raise RuntimeError(f"Remote backend returned HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"Could not reach remote backend at {self.backend_url}: {exc.reason}") from exc
        finally:
            with stream_lock:
                if getattr(self, "_stream_response", None) is response:
                    self._stream_response = None

    def send_message_stream(self, message: str, request_id: str = "", trace_ttft: bool = False,
                            use_task: dict | None = None, session_id: str = DEFAULT_SESSION_ID,
                            context_turn_id: str | None = None) -> None:
        started_at = time.perf_counter()
        with self._shutdown_lock:
            if self._shutdown_state != SHUTDOWN_RUNNING:
                return
            with self._stream_lock:
                if self._stream_thread is not None and self._stream_thread.is_alive():
                    raise RuntimeError("A reply is already in progress.")
                thread = threading.Thread(
                    target=self._run_message_stream,
                    args=(message, request_id, trace_ttft, started_at, use_task, session_id),
                    kwargs={'context_turn_id': context_turn_id} if context_turn_id is not None else {},
                    daemon=True,
                    name="AkanePopupStream",
                )
                self._stream_thread = thread
                thread.start()

    def send_command(self, message: str, session_id: str = DEFAULT_SESSION_ID) -> dict:
        payload = json.dumps({
            "message": str(message or "").strip(),
            "session_id": session_id,
            "source": "popup",
        }, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if SETTINGS.server_api_token:
            headers["Authorization"] = f"Bearer {SETTINGS.server_api_token}"
        request = urllib.request.Request(
            urljoin(f"{self.backend_url}/", "api/chat"),
            data=payload,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.reason
            try:
                body = json.loads(exc.read().decode("utf-8", errors="replace"))
                detail = body.get("error") or body.get("detail") or detail
            except (AttributeError, json.JSONDecodeError):
                pass
            if exc.code == 401:
                raise RuntimeError(
                    "The backend rejected the popup credentials (HTTP 401). Set "
                    "AKANE_SERVER_API_TOKEN to match the server."
                ) from exc
            raise RuntimeError(f"Remote backend returned HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"Could not reach remote backend at {self.backend_url}: {exc.reason}") from exc
        if not isinstance(result, dict):
            raise RuntimeError("Remote backend returned an invalid command response.")
        return result

    def viewport_bounds(self) -> dict[str, float] | None:
        """Visible display intersection in WKWebView's logical CSS coordinates."""
        if self._shutdown_started():
            return None
        if AppHelper is not None and threading.current_thread() is not threading.main_thread():
            result = []
            ready = threading.Event()

            def read_bounds():
                result.append(self._viewport_bounds_on_main())
                ready.set()

            AppHelper.callAfter(read_bounds)
            return result[0] if ready.wait(1) else None
        return self._viewport_bounds_on_main()

    def _viewport_bounds_on_main(self) -> dict[str, float] | None:
        if self._shutdown_started():
            return None
        window = self.windows.get("companion")
        native = getattr(window, "native", None)
        if native is None:
            return None
        try:
            content = native.contentRectForFrameRect_(native.frame())
            screen = native.screen().frame()
            left = max(0.0, float(screen.origin.x - content.origin.x))
            top = max(0.0, float(
                content.origin.y + content.size.height - screen.origin.y - screen.size.height
            ))
            right = min(float(content.size.width), float(
                screen.origin.x + screen.size.width - content.origin.x
            ))
            bottom = min(float(content.size.height), float(
                content.origin.y + content.size.height - screen.origin.y
            ))
            return {"left": left, "top": top, "right": max(left, right), "bottom": max(top, bottom)}
        except Exception:
            return None

    @staticmethod
    def _parse_regions(regions: list[dict]) -> tuple[Frame, ...]:
        parsed = []
        for region in regions or ():
            try:
                values = tuple(
                    float(region[key]) for key in ("x", "y", "width", "height")
                )
            except (KeyError, TypeError, ValueError):
                continue
            if not all(math.isfinite(value) for value in values):
                continue
            x, y, width, height = values
            if width > 0 and height > 0:
                parsed.append(Frame(x, y, width, height))
        return tuple(parsed)

    def update_interactive_regions(
        self,
        regions: list[dict],
        passthrough_regions: list[dict],
    ) -> None:
        if self._shutdown_started():
            return
        with self._region_lock:
            self._interactive_regions = self._parse_regions(regions)
            self._passthrough_regions = self._parse_regions(passthrough_regions)
        self._schedule_mouse_passthrough_update()

    def _schedule_mouse_passthrough_update(self, _event=None, *, allow_capture=False) -> None:
        if AppHelper is None or self._shutdown_started():
            return
        if _event is not None:
            # Cocoa monitor callbacks are on the main thread. Refresh before
            # dispatching this event so a quick move/click cannot use old state.
            self._run_scheduled_mouse_update(allow_capture=allow_capture)
            return
        with self._region_lock:
            if self._shutdown_started() or self._mouse_update_pending:
                return
            self._mouse_update_pending = True
            delay = max(
                0.0,
                MOUSE_UPDATE_INTERVAL
                - (time.monotonic() - self._last_mouse_update_at),
            )
        if delay:
            AppHelper.callLater(delay, self._run_scheduled_mouse_update)
        else:
            AppHelper.callAfter(self._run_scheduled_mouse_update)

    def _run_scheduled_mouse_update(self, *, allow_capture=False) -> None:
        with self._region_lock:
            self._mouse_update_pending = False
            if self._shutdown_started():
                return
            self._last_mouse_update_at = time.monotonic()
        self._update_mouse_passthrough(allow_capture=allow_capture)

    def _handle_local_mouse_event(self, event):
        self._schedule_mouse_passthrough_update(event, allow_capture=True)
        return event

    def _update_mouse_passthrough(self, *, allow_capture=True) -> None:
        if AppKit is None or self._shutdown_started():
            return
        window = self.windows.get("companion")
        native = getattr(window, "native", None)
        if native is None:
            return
        try:
            point = AppKit.NSEvent.mouseLocation()
            # AppKit screen coordinates and WKWebView CSS pixels are logical
            # points, including on Retina displays. Do not apply backing scale.
            frame = native.contentRectForFrameRect_(native.frame())
            dom_x = float(point.x - frame.origin.x)
            dom_y = float(frame.origin.y + frame.size.height - point.y)
            with self._region_lock:
                passthrough = any(
                    region.x <= dom_x <= region.x + region.width
                    and region.y <= dom_y <= region.y + region.height
                    for region in self._passthrough_regions
                )
                interactive = not passthrough and any(
                    region.x <= dom_x <= region.x + region.width
                    and region.y <= dom_y <= region.y + region.height
                    for region in self._interactive_regions
                )
            pressed = bool(AppKit.NSEvent.pressedMouseButtons())
            if pressed and self._mouse_capture:
                interactive = True
            elif pressed and interactive and allow_capture and not native.ignoresMouseEvents():
                self._mouse_capture = True
            elif not pressed:
                self._mouse_capture = False
            ignores_mouse = not interactive
            if bool(native.ignoresMouseEvents()) != ignores_mouse:
                native.setIgnoresMouseEvents_(ignores_mouse)
        except Exception:
            return

    def _configure_mouse_passthrough(self) -> None:
        if AppHelper is None or self._shutdown_started():
            return
        AppHelper.callAfter(self._configure_mouse_passthrough_on_main)

    def _configure_mouse_passthrough_on_main(self) -> None:
        if (
            AppKit is None
            or self._shutdown_started()
            or self._local_mouse_monitor is not None
        ):
            return
        window = self.windows.get("companion")
        native = getattr(window, "native", None)
        if native is None:
            return
        native.setIgnoresMouseEvents_(True)
        event_mask = (
            AppKit.NSEventMaskMouseMoved
            | AppKit.NSEventMaskLeftMouseDragged
            | AppKit.NSEventMaskRightMouseDragged
            | AppKit.NSEventMaskOtherMouseDragged
            | AppKit.NSEventMaskLeftMouseDown
            | AppKit.NSEventMaskRightMouseDown
            | AppKit.NSEventMaskOtherMouseDown
            | AppKit.NSEventMaskLeftMouseUp
            | AppKit.NSEventMaskRightMouseUp
            | AppKit.NSEventMaskOtherMouseUp
        )
        self._local_mouse_monitor = (
            AppKit.NSEvent.addLocalMonitorForEventsMatchingMask_handler_(
                event_mask,
                self._handle_local_mouse_event,
            )
        )
        self._global_mouse_monitor = (
            AppKit.NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(
                event_mask,
                self._schedule_mouse_passthrough_update,
            )
        )
        self._update_mouse_passthrough()

    def _remove_mouse_monitors_on_main(self) -> None:
        if AppKit is None:
            return
        for attribute in ("_local_mouse_monitor", "_global_mouse_monitor"):
            monitor = getattr(self, attribute, None)
            if monitor is not None:
                setattr(self, attribute, None)
                AppKit.NSEvent.removeMonitor_(monitor)

    @staticmethod
    def _window_call(window, method: str, *args) -> None:
        try:
            getattr(window, method)(*args)
        except Exception:
            pass

    def _ensure_server(self):
        headers = {}
        if SETTINGS.server_api_token:
            headers["Authorization"] = f"Bearer {SETTINGS.server_api_token}"
        for delay in (0.0, 0.2, 0.4):
            if delay:
                time.sleep(delay)
            request = urllib.request.Request(
                urljoin(f"{self.backend_url}/", "health"),
                headers=headers,
            )
            try:
                with urllib.request.urlopen(request, timeout=1) as response:
                    health = json.loads(response.read())
                if health.get("runtime") != "akane_next":
                    raise RuntimeError(
                        "The configured backend is not running Akane Next. "
                        "Stop it, then start the popup again."
                    )
                if health.get("status") in ("ok", "degraded") and health.get("model_loaded") is True:
                    return
            except HTTPError as error:
                raise RuntimeError(
                    f"The configured local backend returned HTTP {error.code}; "
                    "the Akane Next popup cannot use it."
                ) from error
            except (OSError, URLError):
                continue
        backend = urlsplit(self.backend_url)
        if not popup_backend_is_local() or backend.scheme != "http":
            raise RuntimeError("Could not reach a ready Akane Next backend at the configured URL.")
        from app.companion.server import serve_in_thread

        host = backend.hostname or "127.0.0.1"
        port = backend.port or 80
        self.server, _ = serve_in_thread(host=host, port=port)

    def _build_start_url(self) -> str:
        # Load companion UI from this checkout even if the backend was started
        # before a new UI asset was added to its in-memory route manifest.
        params = {"api_base": self.backend_url, "popup_role": "companion"}
        session = os.environ.get("AKANE_POPUP_SESSION_ID", "").strip()
        if session:
            if len(session) > 200:
                raise ValueError("AKANE_POPUP_SESSION_ID must be at most 200 characters.")
            params["session_id"] = session
        query = urlencode(params, quote_via=quote, safe=":/")
        return f"file://{self.static_index}?{query}"

    _layout_cache = None

    def _layout(self):
        # Return cached layout if available and AppKit is available
        if self._layout_cache is not None and AppKit is not None:
            return self._layout_cache

        if AppKit is None:
            layout = PopupLayout(None)
            self._layout_cache = layout
            return layout

        screens = AppKit.NSScreen.screens()

        try:
            mouse = AppKit.NSEvent.mouseLocation()
            for s in screens:
                if AppKit.NSPointInRect(mouse, s.frame()):
                    layout = PopupLayout(s)
                    self._layout_cache = layout
                    return layout
        except Exception:
            pass

        layout = PopupLayout(AppKit.NSScreen.mainScreen())
        self._layout_cache = layout
        return layout

    def _create_window(self, *, width: int, height: int):
        window = webview.create_window(
            WINDOW_TITLE,
            self._build_start_url(),
            js_api=self.api,
            width=width,
            height=height,
            min_size=(width, height),
            frameless=True,
            easy_drag=False,
            shadow=False,
            background_color="#000000",
            transparent=True,
            on_top=True,
        )
        window.events.closing += self._on_window_closing
        window.events.moved += self._notify_viewport_changed
        window.events.resized += self._notify_viewport_changed
        self.windows["companion"] = window
        return window

    def _notify_viewport_changed(self, *_args) -> None:
        if self._shutdown_started():
            return
        window = self.windows.get("companion")
        if window is not None:
            self._window_call(
                window, "evaluate_js",
                "window.__akaneViewportChanged && window.__akaneViewportChanged();",
            )

    def _position_windows(self) -> None:
        layout = self._layout()
        sx = layout.screen_x
        sy = layout.screen_y

        window = self.windows.get("companion")
        if window is None:
            return

        frame = layout.frames["companion"]
        if AppHelper is not None and getattr(window, "native", None) is not None:
            AppHelper.callAfter(self._position_native_window, window.native, layout, frame)
            return
        # Convert global screen coords → local (relative to the screen origin).
        x = frame.x - sx
        y = frame.y - sy
        self._window_call(window, "resize", frame.width, frame.height)
        self._window_call(window, "move", x, y)

    @staticmethod
    def _position_native_window(native, layout: PopupLayout, frame: Frame) -> None:
        # pywebview.move() is relative to its original screen. Use global Cocoa
        # coordinates so a companion opened on another display stays there.
        bottom = (
            layout.screen_y + layout.screen_height
            - (frame.y - layout.screen_y) - frame.height
        )
        native.setFrame_display_(
            AppKit.NSMakeRect(frame.x, bottom, frame.width, frame.height), True,
        )

    # ── Composer visibility ───────────────────────────────────────────────

    def _set_composer_visible(self, visible: bool) -> None:
        if self._shutdown_started():
            return
        self._composer_visible = bool(visible)
        window = self.windows.get("companion")
        if window is None:
            return
        attr_value = "true" if self._composer_visible else "false"
        try:
            window.evaluate_js(
                f"document.body.setAttribute('data-composer-open', '{attr_value}');"
            )
            hook = "__akaneComposerShown" if self._composer_visible else "__akaneComposerHidden"
            window.evaluate_js(f"window.{hook} && window.{hook}();")
        except Exception:
            pass

    # ── Event handlers ────────────────────────────────────────────────────

    def _on_start(self) -> None:
        if self._shutdown_started():
            return
        self._position_windows()
        self._configure_mouse_passthrough()

    def _on_window_closing(self) -> None:
        self._begin_shutdown()
        self._remove_mouse_monitors_on_main()

    def _finalize_window_closed(self) -> None:
        with self._shutdown_lock:
            if self._shutdown_state == SHUTDOWN_CLOSED:
                return
            self._shutdown_state = SHUTDOWN_CLOSED
            self._stream_cancelled.set()
            self.windows.clear()
        self._start_cleanup_worker()

    # ── Public API ────────────────────────────────────────────────────────

    def minimize_all_windows(self) -> None:
        if self._shutdown_started():
            return
        for window in self.windows.values():
            try:
                window.minimize()
            except Exception:
                pass

    def toggle_composer(self) -> None:
        if self._shutdown_started():
            return
        self._set_composer_visible(not self._composer_visible)

    def close_all_windows(self) -> None:
        if not self._begin_shutdown():
            return
        with self._shutdown_lock:
            self._native_close_requested = True
        if AppHelper is not None:
            AppHelper.callLater(
                CUSTOM_CLOSE_DELAY,
                self._request_native_window_close,
            )
        else:
            self._request_native_window_close()

    def _begin_shutdown(self) -> bool:
        with self._shutdown_lock:
            if self._shutdown_state != SHUTDOWN_RUNNING:
                return False
            self._shutdown_state = SHUTDOWN_CLOSING
            self._stream_cancelled.set()
        self._start_cleanup_worker()
        return True

    def _start_cleanup_worker(self) -> None:
        with self._shutdown_lock:
            if self._cleanup_started:
                return
            self._cleanup_started = True
            self._cleanup_thread = threading.Thread(
                target=self._cleanup_background_resources, name="AkanePopupCleanup",
            )
            self._cleanup_thread.start()

    def _cleanup_background_resources(self) -> None:
        with self._stream_lock:
            response = self._stream_response

        if response is not None:
            raw_socket = getattr(
                getattr(getattr(response, "fp", None), "raw", None),
                "_sock",
                None,
            )
            if isinstance(raw_socket, socket.socket):
                try:
                    raw_socket.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            try:
                response.close()
            except (OSError, ValueError):
                pass

        server = self.server
        self.server = None
        if server is not None:
            server.shutdown()

    def _request_native_window_close(self) -> None:
        with self._shutdown_lock:
            if (
                self._shutdown_state != SHUTDOWN_CLOSING
                or not self._native_close_requested
            ):
                return
            self._native_close_requested = False

        windows = list(self.windows.values())
        for window in windows:
            try:
                window.destroy()
            except Exception:
                pass

    def run(self):
        try:
            layout = self._layout()
            frame = layout.frames["companion"]
            self._create_window(width=frame.width, height=frame.height)
            icon_path = Path(__file__).parent / "static" / "akane.icns"
            webview.start(self._on_start, icon=str(icon_path) if icon_path.is_file() else None)
        finally:
            self._finalize_window_closed()
            self._cleanup_thread.join()



def launch_popup():
    PopupApp().run()
