"""Run once from an isolated linked D source archive. No admission or model overrides."""
import os
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from unittest.mock import patch
from scripts.native_step7s5g6 import qualify

root = Path('../weighted').resolve()
assert not root.exists()
os.environ.update(AKANE_NEXT_DATA_DIR=str(root/'memory'), AKANE_DATA_DIR=str(root/'legacy'),
                  AKANE_NEXT_L2_CONCURRENT='false', AKANE_TIMING='false')
from app.ai.reasoning import reasoning
from app.ai.reasoning.scheduler import InferenceScheduler
from app.ai.host import ConversationHost

events = []
def observe(owner, name):
    fn = getattr(owner, name)
    @wraps(fn)
    def traced(*args, **kwargs):
        events.append(('enter', name))
        value = fn(*args, **kwargs)
        state = args[1].job.public_status if name == '_finish' else getattr(value, 'status', None)
        events.append(('return', name, str(state)))
        return value
    return patch.object(owner, name, traced)

try:
    with ExitStack() as stack:
        for owner, name in [(ConversationHost, '_publish_admission'), (reasoning.DetachedExecutor, 'execute'),
                            (reasoning, 'archive_finding'), (InferenceScheduler, '_finish'),
                            (InferenceScheduler, 'consume_result'), (ConversationHost, '_commit_delivery')]:
            stack.enter_context(observe(owner, name))
        qualify(root, 'B', False)
finally:
    print(events)
