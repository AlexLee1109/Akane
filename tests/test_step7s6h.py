"""Exercise the shipped worker command and authenticated transport without weights."""

from hashlib import sha256
import json
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

import pytest

from app.ai.inference import resources
from app.ai.reasoning import remote
from scripts.worker_fixture import worker_listener


@pytest.mark.parametrize('args', [
    ['--host', '0.0.0.0'], ['--tls-key', 'alone'], ['--port', '65536'],
    ['--timeout', 'nan'], ['--context-size', '2047'],
])
def test_worker_refuses_before_load(monkeypatch, args):
    monkeypatch.setenv('AKANE_L2_WORKER_TOKEN', 'x' * 32)
    monkeypatch.setattr('sys.argv', ['remote', '--model', 'unused', *args])
    monkeypatch.setattr(resources, 'load_model', Mock(side_effect=AssertionError))
    with pytest.raises(SystemExit) as error:
        remote.main()
    assert error.value.code == 2


def test_worker_launch_probe_retry_and_release(monkeypatch):
    token = 'x' * 32
    monkeypatch.setenv('AKANE_L2_WORKER_TOKEN', token)
    monkeypatch.setattr('sys.argv', ['remote', '--model', 'unused'])
    model = SimpleNamespace(architecture='qwen35', context_size=2048, close=Mock(),
                            last_metrics=SimpleNamespace(finish_reason='stop'))
    model.stream = Mock(side_effect=lambda *a, **kw: (part for part in ['{"text":"Three."}']))
    load = Mock(return_value=model)
    monkeypatch.setattr(resources, 'load_model', load)
    monkeypatch.setattr(remote, 'prepare_automatic_finding',
                        lambda *args: SimpleNamespace(tokens=(1,), max_tokens=16))

    def run(app, **options):
        assert options['host'] == '127.0.0.1' and options['port'] == 8099
        assert load.call_args.kwargs['guard'] is resources.guarded_l2_load
        assert model.stream.call_count == 1
        with worker_listener(app) as url:
            headers = {'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'}
            with pytest.raises(HTTPError) as error:
                urlopen(url + '/v1/health', timeout=5)
            assert error.value.code == 401
            with urlopen(Request(url + '/v1/health', headers=headers), timeout=5) as response:
                assert json.load(response)['ready'] is True
            task = uuid4()
            digest = sha256(b'synthetic').hexdigest()
            body = remote.wire_json(remote.task_message(task, 'synthetic', digest))
            with pytest.raises(HTTPError) as error:
                urlopen(Request(url + '/v1/finding', body.replace(b'synthetic', b'wrong'), headers), timeout=5)
            assert error.value.code == 422
            for _ in range(2):
                with urlopen(Request(url + '/v1/finding', body, headers), timeout=5) as response:
                    assert remote.read_finding(response.read(), task, digest) == 'Three.'
            assert model.stream.call_count == 2
            model.close.assert_not_called()

    monkeypatch.setattr('uvicorn.run', run)
    remote.main()
    model.close.assert_called_once_with()
