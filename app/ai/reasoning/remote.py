"""Bounded inference transport. The local scheduler owns all task state."""

import asyncio
from collections import OrderedDict
from contextlib import closing
from hashlib import sha256
from hmac import compare_digest
from http.client import HTTPConnection, HTTPSConnection, HTTPException
from ipaddress import ip_address
import json
from math import isfinite
from socket import SHUT_RDWR, gethostname
from threading import Event, Lock, Thread
from time import monotonic
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from ..contracts import ContextRecord, DelegationResult, SourceAttribution
from ..inference.cancellation import CancellationSignal, CancellationToken, GenerationCancelled
from .findings import _finding_text, prepare_automatic_finding, validate_finding_text
from .tasks import PRODUCTION_AUTODELEGATION_LIMITS as LIMITS


MAX_WIRE_BYTES = 32 * 1024
HEALTH = {'protocol': 1, 'architecture': 'qwen35', 'thinking': False, 'ready': True}
RESOURCE_HOST = sha256(gethostname().casefold().encode()).hexdigest()


def loopback_host(host):
    if host == 'localhost':
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def remote_worker_url(value):
    try:
        url = urlsplit(value)
        if (url.scheme not in ('http', 'https') or not url.hostname or url.username is not None or url.password is not None
                or url.path not in ('', '/') or url.query or url.fragment
                or url.port == 0 or any(ord(char) <= 32 or ord(char) >= 127 for char in value)
                or (url.scheme == 'http' and not loopback_host(url.hostname))):
            raise ValueError
        return url
    except ValueError:
        raise ValueError('Remote L2 requires a credential-free HTTPS origin or a loopback HTTP origin.') from None


def validate_worker_token(token):
    if not isinstance(token, str) or not 32 <= len(token) <= 256 or any(not 33 <= ord(char) <= 126 for char in token):
        raise ValueError('Remote L2 requires a bearer token of 32 to 256 printable ASCII characters.')


def wire_json(data):
    encoded = json.dumps(data, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    if len(encoded) > MAX_WIRE_BYTES:
        raise ValueError('Remote L2 message exceeds its byte limit.')
    return encoded


def read_object(data, fields):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError('Remote L2 message contains duplicate fields.')
        return result

    if len(data) > MAX_WIRE_BYTES:
        raise ValueError('Remote L2 message exceeds its byte limit.')
    obj = json.loads(data.decode('utf-8'), object_pairs_hook=unique)
    if not isinstance(obj, dict) or set(obj) != fields:
        raise ValueError('Remote L2 message has unexpected fields.')
    return obj


def task_message(task_id, text, source_sha256):
    return {'task_id': str(task_id), 'source_sha256': source_sha256, 'text': text}


def read_task(data):
    message = read_object(data, {'task_id', 'source_sha256', 'text'})
    value, digest, text = message['task_id'], message['source_sha256'], message['text']
    if not isinstance(value, str) or not isinstance(text, str) or not text.strip() or len(text) > LIMITS.source_characters:
        raise ValueError('Remote L2 task has invalid identity or source text.')
    task_id = UUID(value)
    if str(task_id) != value or sha256(text.encode()).hexdigest() != digest:
        raise ValueError('Remote L2 task ID or exact source digest does not match.')
    return task_id, text, digest


def read_finding(data, task_id, digest):
    message = read_object(data, {'task_id', 'source_sha256', 'text'})
    if message['task_id'] != str(task_id) or message['source_sha256'] != digest:
        raise ValueError('Remote L2 returned a different task or source.')
    return validate_finding_text(message['text'], LIMITS.result_characters)


class RemoteL2:
    """An authenticated origin with no filesystem or transcript access."""

    independent_resources = True

    def __init__(self, endpoint, token, *, timeout):
        self._origin = remote_worker_url(endpoint)
        validate_worker_token(token)
        self._token = token
        self.timeout = timeout
        self.ready = False
        self.colocated = False
        self.last_transport = None

    def check_ready(self):
        try:
            value = read_object(self._exchange('GET', '/v1/health', None, min(2.0, self.timeout)),
                                set(HEALTH) | {'resource_host'})
            owner = value.pop('resource_host')
            self.colocated = owner == RESOURCE_HOST
            independent = (loopback_host(self._origin.hostname) if owner is None else
                           isinstance(owner, str) and len(owner) == 64
                           and all(char in '0123456789abcdef' for char in owner) and not self.colocated)
            self.ready = (independent and value == HEALTH and type(value['protocol']) is int
                          and value['thinking'] is False and value['ready'] is True)
        except (RuntimeError, ValueError):
            self.ready = False
        return self.ready

    def execute(self, request, *, cancellation):
        if request.detached is None or not request.automatic:
            raise ValueError('Remote L2 accepts only an authorized detached task.')
        if len(request.source_context) != 1 or request.detached.context_sources:
            raise ValueError('Remote L2 does not receive earlier-message context.')
        source, = request.source_context
        if (source.text != request.task or len(source.sources) != 1 or source.sources[0].owner != 'user'
                or sha256(request.task.encode()).hexdigest() != request.detached.source_sha256):
            raise ValueError('Remote L2 requires the exact current user source.')
        if not self.ready and not self.check_ready():
            raise RuntimeError('Remote L2 is unavailable or does not own independent resources.')
        digest = request.detached.source_sha256
        body = wire_json(task_message(request.request_id, request.task, digest))
        try:
            raw = self._exchange('POST', '/v1/finding', body, self.timeout, cancellation)
            text = read_finding(raw, request.request_id, digest)
        except (RuntimeError, ValueError):
            self.ready = False
            raise
        cancellation.raise_if_cancelled()
        finding = ContextRecord(text, (SourceAttribution('l2', f'model-generated:{request.request_id}'),
                                       *source.sources))
        return DelegationResult(request.request_id, request.conversation_id, request.turn_id, 'completed', (finding,))

    def _exchange(self, method, path, body, timeout, cancellation=None):
        if cancellation is not None:
            cancellation.raise_if_cancelled()
        origin = self._origin
        host = '127.0.0.1' if origin.hostname == 'localhost' and origin.scheme == 'http' else origin.hostname
        connection_type = HTTPSConnection if origin.scheme == 'https' else HTTPConnection
        connection = connection_type(host, origin.port, timeout=min(timeout, 2.0))
        done = Event()
        started = monotonic()
        size = 0
        interrupted = Event()

        def interrupt(sock):
            while not done.wait(0.02):
                if monotonic() - started >= timeout or (cancellation is not None and cancellation.cancelled):
                    interrupted.set()
                    try:
                        sock.shutdown(SHUT_RDWR)
                    except OSError:
                        pass
                    return

        monitor = None
        try:
            connection.connect()
            sock = connection.sock
            sock.settimeout(max(0.001, timeout - (monotonic() - started)))
            monitor = Thread(target=interrupt, args=(sock,), name='akane-remote-l2-cancel', daemon=True)
            monitor.start()
            if cancellation is not None:
                cancellation.raise_if_cancelled()
            connection.request(method, path, body=body, headers={
                'Authorization': f'Bearer {self._token}', 'Content-Type': 'application/json',
                'Accept': 'application/json', 'Connection': 'close',
                'X-Akane-Resource-Host': RESOURCE_HOST,
            })
            with connection.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(f'Remote L2 returned HTTP {response.status}.')
                if response.getheader('Content-Type', '').split(';')[0].strip().lower() != 'application/json':
                    raise ValueError('Remote L2 responded with an unexpected content type.')
                if response.getheader('Content-Encoding', 'identity').lower() != 'identity':
                    raise ValueError('Remote L2 returned unsupported content encoding.')
                expected = response.length
                if expected is not None and expected > MAX_WIRE_BYTES:
                    raise ValueError('Remote L2 response exceeds its byte limit.')
                data = response.read(MAX_WIRE_BYTES + 1)
                size = len(data)
                if size > MAX_WIRE_BYTES:
                    raise ValueError('Remote L2 response exceeds its byte limit.')
                if expected is not None and size != expected:
                    raise HTTPException('Incomplete worker response.')
            if cancellation is not None:
                cancellation.raise_if_cancelled()
            if interrupted.is_set() or monotonic() - started >= timeout:
                raise RuntimeError('Remote L2 transport timed out.')
            return data
        except (OSError, HTTPException) as error:
            if cancellation is not None:
                cancellation.raise_if_cancelled()
            if isinstance(error, TimeoutError) or interrupted.is_set() or monotonic() - started >= timeout:
                raise RuntimeError('Remote L2 transport timed out.') from None
            raise RuntimeError('Remote L2 connection failed.') from None
        finally:
            done.set()
            connection.close()
            if monitor is not None:
                monitor.join()
            if method == 'POST':
                self.last_transport = {'seconds': monotonic() - started, 'request_bytes': len(body), 'response_bytes': size}


class _InferenceWorker:
    def __init__(self, model, timeout):
        if model.architecture != 'qwen35' or model.context_size < 2048:
            raise ValueError('The remote worker requires a Qwen3.5 context of at least 2048 tokens.')
        if not isfinite(timeout) or not 0 < timeout <= 120:
            raise ValueError('Inference timeout must be positive and at most 120 seconds.')
        self.model = model
        self.limits = LIMITS.worker_limits(timeout)
        self._lock = Lock()
        self._results = OrderedDict()

    def finding(self, task_id, text, digest, signal):
        from fastapi import HTTPException

        if not self._lock.acquire(blocking=False):
            raise HTTPException(429, 'Worker is occupied.')
        try:
            token = CancellationToken(task_id, signal, _deadline=monotonic() + self.limits.max_seconds,
                                      _deadline_origin='remote_worker')
            token.raise_if_cancelled()
            saved = self._results.get(task_id)
            if saved is not None:
                if not compare_digest(saved[0], digest):
                    raise HTTPException(409, 'Task ID already has a different source.')
                return saved[1]
            source = ContextRecord(text, (SourceAttribution('user', f'{task_id}:user'),))
            prompt = prepare_automatic_finding(self.model, text, (source,), self.limits)
            if len(prompt.tokens) > min(self.limits.max_prompt_tokens, self.model.context_size - prompt.max_tokens):
                raise HTTPException(422, 'Task exceeds the native prompt limit.')
            wire = ''
            with closing(self.model.stream(prompt, cancellation=token)) as output:
                for piece in output:
                    token.raise_if_cancelled()
                    wire += piece
                    if len(wire.encode('utf-8')) > MAX_WIRE_BYTES:
                        raise ValueError('Native finding exceeded the output bound.')
            token.raise_if_cancelled()
            if self.model.last_metrics is None or self.model.last_metrics.finish_reason != 'stop':
                raise ValueError('Native finding did not finish normally.')
            result = wire_json(task_message(task_id, _finding_text(wire, self.limits.max_result_chars), digest))
            self._results[task_id] = (digest, result)
            if len(self._results) > 64:
                self._results.popitem(last=False)
            return result
        finally:
            self._lock.release()


def create_worker_app(model, token, *, timeout=20.0):
    from fastapi import FastAPI, HTTPException, Request, Response
    from starlette.requests import ClientDisconnect
    from ..inference.model import NativeModel

    validate_worker_token(token)
    worker = _InferenceWorker(model, timeout)
    probe = 'Verify the inference service by returning the sum of two notebooks and one notebook.'
    worker.finding(uuid4(), probe, sha256(probe.encode()).hexdigest(), CancellationSignal())
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    capabilities = {**HEALTH, 'resource_host': RESOURCE_HOST if isinstance(model, NativeModel) else None}

    def authorize(request):
        supplied = request.headers.get('authorization', '').encode('utf-8')
        expected = f'Bearer {token}'.encode('ascii')
        if not compare_digest(supplied, expected):
            raise HTTPException(401, 'Worker authentication required.')

    @app.get('/v1/health')
    async def health(request: Request):
        authorize(request)
        return capabilities

    @app.post('/v1/finding')
    async def finding(request: Request):
        authorize(request)
        if capabilities['resource_host'] and request.headers.get('x-akane-resource-host') == RESOURCE_HOST:
            raise HTTPException(409, 'Native worker and foreground share a resource host.')
        if (request.headers.get('content-type', '').split(';')[0].strip().lower() != 'application/json'
                or request.headers.get('content-encoding', 'identity').lower() != 'identity'):
            raise HTTPException(415, 'Use uncompressed JSON.')
        data = bytearray()
        try:
            async with asyncio.timeout(timeout):
                async for chunk in request.stream():
                    if len(data) + len(chunk) > MAX_WIRE_BYTES:
                        raise HTTPException(413, 'Task exceeds the transport byte limit.')
                    data.extend(chunk)
        except TimeoutError:
            raise HTTPException(408, 'Task upload timed out.') from None
        except ClientDisconnect:
            return Response(status_code=499)
        try:
            task = read_task(data)
        except (ValueError, RecursionError):
            raise HTTPException(422, 'Invalid task ID, source or message.') from None
        signal = CancellationSignal('remote_disconnect')
        result = asyncio.create_task(asyncio.to_thread(worker.finding, *task, signal))
        disconnect = asyncio.create_task(request.receive())
        try:
            done, _ = await asyncio.wait((result, disconnect), return_when=asyncio.FIRST_COMPLETED)
            if disconnect in done:
                signal.set()
                return Response(status_code=499)
            return Response(result.result(), media_type='application/json')
        except GenerationCancelled:
            raise HTTPException(504, 'Worker inference deadline expired.') from None
        except (ValueError, RuntimeError):
            raise HTTPException(502, 'Worker could not produce a valid finding.') from None
        finally:
            signal.set()
            disconnect.cancel()
            await asyncio.gather(disconnect, result, return_exceptions=True)

    return app


def main():
    import argparse
    import os
    from pathlib import Path
    from ..inference.model import NativeModel
    from ..inference.resources import guarded_l2_load, load_model

    parser = argparse.ArgumentParser(description="Run a single authenticated Qwen inference service with no Akane state.")
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--context-size', type=int, default=2048)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8099)
    parser.add_argument('--timeout', type=float, default=20.0)
    parser.add_argument('--tls-cert')
    parser.add_argument('--tls-key')
    args = parser.parse_args()
    token = os.environ.get('AKANE_L2_WORKER_TOKEN', '')
    validate_worker_token(token)
    tls = bool(args.tls_cert and args.tls_key)
    if bool(args.tls_cert) != bool(args.tls_key) or not (tls or loopback_host(args.host)):
        parser.error('A non-loopback worker requires both TLS certificate and key.')
    if args.context_size < 2048 or not 1 <= args.port <= 65535 or not 0 < args.timeout <= 120:
        parser.error('Invalid context size, port or timeout.')
    import uvicorn

    signal = CancellationSignal()
    cancellation = CancellationToken(uuid4(), signal)
    with closing(load_model(
        NativeModel, args.model, args.context_size, 'L2', guard=guarded_l2_load,
        cancellation=cancellation, on_abort=signal.set,
    )) as model:
        app = create_worker_app(model, token, timeout=args.timeout)
        uvicorn.run(app, host=args.host, port=args.port, ssl_certfile=args.tls_cert, ssl_keyfile=args.tls_key,
                    access_log=False, limit_concurrency=16)


if __name__ == '__main__':
    main()
