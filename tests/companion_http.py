"""Loopback fixtures shared by the companion transport tests."""
from contextlib import contextmanager
import json
from threading import Thread
from time import monotonic, sleep
from urllib.request import Request, urlopen

from app.companion import server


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
