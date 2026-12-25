"""Loopback fixtures shared by the companion transport tests."""
from contextlib import contextmanager
import json
from threading import Thread
from time import monotonic, sleep
from urllib.request import Request, urlopen

from app import server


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


@contextmanager
def voiced_transport():
    """Keep the real voice queue and word presenter. Supply deterministic CPU samples."""
    from unittest.mock import patch
    import numpy as np
    with patch.object(server.tts, 'enabled', return_value=True), patch.object(
        server.tts, 'synthesize', return_value=(np.ones(240), 24000)
    ):
        yield


def assert_voiced_reply(events, reply):
    """One sentence, one PCM packet, then exact paced words before the receipt."""
    import re
    words = re.findall(r'\s*\S+|\s+$', reply)
    assert [event['type'] for event in events] == [
        'start', 'audio', *['delta'] * len(words), 'flush', 'done']
    assert [event['content'] for event in events[2:-2]] == words
    assert ''.join(words) == events[-1]['reply'] == reply
    assert events[1]['pcm'] and events[1]['rate'] == 24000
    assert len({(event['generation_id'], event['request_id']) for event in events}) == 1
