"""Run with python - < docs/step7s6e/crash.py from the isolated export."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid5

from app.ai.memory.files import LOCAL_PROFILE_ID as owner, _journal
from app.ai.memory.storage import JSONContinuityStore
from app.companion.relocate import _inventory, relocate
from app.core.config import next_data_directory

child = """
import os, sys
from pathlib import Path
from app.companion import relocate as r
root, reverse, stop = sys.argv[1:]
counter = 0

def interrupt(function):
    def operation(*args, **kwargs):
        global counter
        result = function(*args, **kwargs)
        counter += 1
        if counter == int(stop):
            os._exit(77)
        return result
    return operation

r._rename = interrupt(r._rename)
os.fsync = interrupt(os.fsync)
os.replace = interrupt(os.replace)
r.relocate(Path(root), rollback=reverse == 'True', check_idle=lambda p: None)
"""

for reverse in [False, True]:
    for stop in range(1, 100):
        with TemporaryDirectory() as tmp:
            project = Path(tmp).resolve()
            old = project / 'app/memory'
            with JSONContinuityStore(old, owner, single_profile=True) as store:
                popup = store.create_session(uuid5(owner, 'session:popup'))
            if reverse:
                relocate(project, check_idle=lambda p: None)
            original = _inventory(next_data_directory(project))
            args = [sys.executable, '-c', child, str(project), str(reverse), str(stop)]
            result = subprocess.run(args, timeout=15)
            if result.returncode == 0:
                print('rollback' if reverse else 'migrate', stop - 1, 'hard exits recovered')
                break
            assert result.returncode == 77, (reverse, stop)
            state = _journal(project)
            if state and state['phase'] != 'committed':
                try:
                    next_data_directory(project)
                except ValueError:
                    pass
                else:
                    raise AssertionError('Startup was allowed during interrupted activation.')
            relocate(project, rollback=reverse, check_idle=lambda p: None)
            path = next_data_directory(project)
            assert path == (old if reverse else project / 'data') and _inventory(path) == original
            with JSONContinuityStore(path, owner, project=project) as store:
                assert store.get_session(popup.conversation_id) == popup
    else:
        raise AssertionError('Incomplete crash sweep.')
