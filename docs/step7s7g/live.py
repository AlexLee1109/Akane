"""One live trajectory. Reuses F's pause, seed, persistence and pending checks."""
import sys
from pathlib import Path
d=Path(__file__).resolve().parent
arm,batch=sys.argv[1].split('-')
if arm in ("X","Y"):
    import json
    arm=json.loads((d/"order.json").read_text())[batch][arm]
if arm!='F':
    import trial
    trial.install(arm)
source=(d.parent/'step7s7f/interactive.py').read_text()
assert batch in ('play1','play2')
seed=14479 if batch=='play1' else 16249
source=source.replace('(9079,9377,9719)',f'({seed},)')
exec(compile(source,'interactive.py','exec'))
