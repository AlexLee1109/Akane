"""Run on stdin in isolated exports, without actual preferences or credentials."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if Path('app/config.py').is_file():
    from app import config
else:
    from app.core import config

root = str(config.SETTINGS.project_root)
auto = 'NEXT_AUTO_DELEGATION'
think = 'NEXT_L2_THINKING'
cases = [
    ('default', {}, {}, {}),
    ('preference', {}, {}, {auto: False}),
    ('local', {}, {auto: True}, {auto: False}),
    ('bare', {auto: 'false'}, {auto: True}, {auto: True}),
    ('prefix', {'AKANE_'+auto:'on', auto:'off'}, {auto: False}, {auto: False}),
    ('empty', {'AKANE_'+auto:'', auto:'on'}, {}, {}),
    ('null local', {}, {auto: None}, {auto: False}),
    ('invalid bool', {auto:'invalid'}, {}, {}),
    ('invalid type', {}, {}, {auto: 0}),
    ('shared', {'NEXT_RUNTIME':'shared'}, {}, {}),
    ('invalid mode', {'NEXT_RUNTIME':'bad'}, {}, {}),
    ('sequential', {'NEXT_L2_CONCURRENT':'no'}, {}, {}),
    ('eager', {'NEXT_L2_LAZY_LOAD':'off'}, {}, {}),
    ('sync', {'NEXT_ASYNC_DELEGATION':'off'}, {}, {}),
    ('implicit', {}, {}, {think: False}),
    ('forced', {think:'true'}, {}, {think:False}),
    ('deadline', {'NEXT_L2_EXECUTION_SECONDS':'121'}, {}, {}),
    ('port', {'SERVER_PORT':'bad'}, {}, {}),
    ('empty model', {'NEXT_L1_MODEL_PATH':''}, {}, {}),
    ('bad context', {'NEXT_L2_CONTEXT_SIZE':'foo'}, {}, {}),
    ('small context', {}, {}, {'NEXT_L1_CONTEXT_SIZE':2047}),
    ('remote', {'NEXT_L2_REMOTE_TOKEN':'x'*48}, {}, {'NEXT_L2_REMOTE_URL':'http://127.0.0.1:8099'}),
]
for label, env, local, preferences in cases:
    with patch.dict(os.environ, env, clear=True), patch.object(config, '_local_secrets', SimpleNamespace(**local)):
        try:
            s = config.load_settings(preferences)
            settings, overrides = config.runtime_preference_view(preferences)
            row = [label, s.runtime_configuration(), s.server_port, s.l2_execution_seconds, settings, overrides]
        except ValueError as exc:
            row = [label, str(exc)]
        print(json.dumps(row,sort_keys=True).replace(root,'<root>'))
