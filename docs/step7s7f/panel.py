"""Reuse E's guarded driver from an immutable application export."""
from pathlib import Path
import sys
f=Path(__file__).resolve().parent
e=f.parent/'step7s7e'
sys.path.insert(0,str(e))
import workers
workers.tasks['ferry']=('For 23 people, compare individual ferry tickets at $8 each with a charter for $141 plus $1 per person and one $12 port fee. Which fits a $180 budget and how much does it save?', '184 vs 176, charter saves 8')
batch,log=sys.argv[1:]
sys.argv=[str(e/'native.py'),'production',batch,log]
src=(e/'native.py').read_text().replace("case_file = D/","case_file = f/")
exec(compile(src,str(e/'native.py'),'exec'),dict(__file__=str(e/'native.py'),f=f))
