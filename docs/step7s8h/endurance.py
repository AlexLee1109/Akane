"""Produce the E1 observer from the fixed S1/C1 measurement protocol. No execution."""
from pathlib import Path

def source():
    s = Path(__file__).with_name('native.py').read_text()
    s = s.replace("case in ('S1','C1','E1')","case == 'E1'").replace('cfg.l2_execution_seconds == 120','cfg.l2_execution_seconds == 144')
    a,b=s.index("factory = ("),s.index("warehouse = (")
    s=s[:a]+"""factory = ('Please work this out in the background. A theater needs 160 printed programs. '
           'Shop A sells packs of 25 at $18 with a $6 one-time delivery fee. '
           'Shop B sells packs of 40 at $31 with delivery included. '
           'Shop C sells packs of 50 at $35 plus $20 one-time delivery. Use only one shop. '
           'Give the cheapest choice, packs required, spare programs and totals for each option '
           'and the difference between the two cheapest totals in a compact answer.')
""" + s[b:]
    s=s.replace("if case=='C1':","if case=='E1':")
    s=s.replace("'job_1'","'job_theater'").replace("'job_2'","'job_vans'").replace("'job_3'","'job_cancel'")
    s=s.replace('Describe a quiet snowy street in three sentences.', 'Describe a cozy autumn trail in two sentences.')
    s=s.replace('Tell me two things that make a library welcoming.', 'What makes a garden feel peaceful?')
    s=s.replace('What does a rainbow look like? Answer in two sentences.', 'Describe the sound of a cello in two sentences.')
    s=s.replace('fresh coffee','warm cinnamon bread')
    a,b=s.index("    if case=='E1':\n        run_task('job_e'"),s.index("    emit('history'")
    return s[:a]+s[b:]


if __name__=='__main__':
    print(source(),end='')
