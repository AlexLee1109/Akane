"""Record a single no-weight comparison check before the requalification decision."""
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import sys

from app import session
from app.ai.inference import resources

here = Path(__file__).parent
matrix = json.loads((here/'experiment-matrix.json').read_text())
paths = dict(session.SETTINGS.model_files())
policy = resources.local_native_memory(*paths.values(),4096,2048)
assert asdict(policy) == json.loads((here/matrix['policy']).read_text())
name = {(): 'preflight.json', ('--user-recheck',): 'recheck.json'}[tuple(sys.argv[1:])]
with (here/name).open('x') as log:
    record = dict(utc=datetime.now(timezone.utc).isoformat(),cleared=[],samples=[],
                  screen_mib=matrix['start_screen_MiB'],eligible=False,constructed=False)
    try:
        for name,path in paths.items():
            resources.check_model_holders(path,name=name)
            record['cleared'].append(name)
        for tick in range(2):
            if tick:
                time.sleep(2)
            reading=resources.mac_memory()
            record['samples'].append(asdict(reading))
            if not tick:
                first=reading
            policy.check(reading,first,entry=True,allocation_bytes=policy.qwen_allocation_bytes)
        record['eligible']=all(s['available_vm_bytes']>=record['screen_mib']*2**20 for s in record['samples'])
    except resources.L2ResourceError as exc:
        record['error']=str(exc)
    finally:
        print(json.dumps(record,indent=2),file=log)
