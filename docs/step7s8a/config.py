"""Report only allowlisted performance options through the application's settings loader."""
import os
import json
from app import config as c

prefs = c.read_runtime_preferences(c.next_preferences_directory(c.PROJECT_ROOT))
s = c.SETTINGS
sources = {}
for key in (*c._RUNTIME_DEFAULTS, 'NEXT_L2_IDLE_UNLOAD_SECONDS', 'NEXT_L2_EXECUTION_SECONDS'):
    if key.startswith('NEXT_'):
        sources[key] = next((label for label, present in (
            ('prefixed env', 'AKANE_'+key in os.environ), ('env', key in os.environ),
            ('local override', c._override(key) is not None), ('preference', key in prefs))
            if present), 'default/derived')
print(json.dumps(dict(sources=sources, runtime=s.next_runtime, qualified=s.qualified_local_l2,
    contexts=[s.next_l1_context_size,s.next_l2_context_size], automatic=s.next_auto_delegation,
    asynchronous=s.next_async_delegation, lazy=s.next_l2_lazy_load, concurrent=s.next_l2_concurrent,
    remote=bool(s.next_l2_remote_url), thinking=s.deliberate_l2, execution_seconds=s.l2_execution_seconds,
    idle=s.next_l2_idle_unload_seconds), indent=2))
