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
if arm=='cue':
    # Reproduction withholds failed public bodies before writing any event.
    insertion="""src=src.replace("    emit_event(event, **row)", """ + repr("""    if event=='turn' and row.get('outcome')=='failed':
        row['withheld_length']=len(row['answer'])
        row['answer']='[failed output withheld]'
    emit_event(event, **row)""") + ")"
    source=source.replace("exec(compile(src,",insertion+"\nexec(compile(src,")
exec(compile(source,'compare_panel.py','exec'))
