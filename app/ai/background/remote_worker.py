"""Run a single authenticated Qwen inference service with no Akane state."""

import argparse
from contextlib import closing
import os
from pathlib import Path
from uuid import uuid4

from ..conversation.cancellation import CancellationSignal, CancellationToken
from ..conversation.native import NativeModel
from ..reasoning.remote import create_worker_app, loopback_host, validate_worker_token
from .l2_memory import guarded_l2_load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
    with closing(guarded_l2_load(
        lambda cancelled: NativeModel(args.model, context_size=args.context_size, load_cancelled=cancelled),
        cancellation, signal.set, model_path=args.model,
    )) as model:
        app = create_worker_app(model, token, timeout=args.timeout)
        uvicorn.run(app, host=args.host, port=args.port, ssl_certfile=args.tls_cert, ssl_keyfile=args.tls_key,
                    access_log=False, limit_concurrency=16)


if __name__ == '__main__':
    main()
