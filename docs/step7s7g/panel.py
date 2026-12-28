"""F observer, same synthetic-only ownership checks and counters."""
import sys
from pathlib import Path
d=Path(__file__).resolve().parent
arm,batch=sys.argv[1].split('-')
if arm!='F':
    import trial
    trial.install(arm)
source=(d.parent/'step7s7f/compare_panel.py').read_text()
source=source.replace("assert arm in (","assert arm in ('F','cue','source','echo',")
exec(compile(source,'compare_panel.py','exec'))
