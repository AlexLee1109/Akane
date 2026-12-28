from audit import load
from statistics import median
import sys
for name in sys.argv[1:]:
    rows=load(name,False)
    print(name)
    vm=[r.get('vm',r.get('memory')) for r in rows if 'vm' in r or 'memory' in r]
    print('VM GiB start/min/end',*[round(v/2**30,3) for v in (vm[0]['available_vm_bytes'],min(r['available_vm_bytes'] for r in vm),vm[-1]['available_vm_bytes'])])
    for key in ('pressure','swap_mib','pageout_mib'):
        print(key,'start/peak/end',*[round(v,3) for v in (vm[0][key],max(r[key] for r in vm),vm[-1][key])])
    print('RSS and footprint peak GiB',*[round(max(r.get(k,0) for r in rows)/2**30,3) for k in ('rss','physical')])
    print('entry thresholds GiB',sorted({r['policy']/2**30 for r in rows if r['event']=='guard'}))
    print('tasks',[(r['key'],r['terminal']['lease'],r['status']) for r in rows if r['event']=='result'])
    for i,r in enumerate(rows):
        if r['event']=='delivery':
            terminal=next(m for m in reversed(rows[:i]) if m['event']=='result')
            print('delivery',r['key'],r['status'],round(r['t']-terminal['t'],3))
        if r['event']=='speech':
            print('speech',r['word_events'],r['voice'],r['speed'],'audio/word/total',*[round(x,3) for x in (r['audio'][0][0],r['first_word'],r['seconds'])])
        if r['event']=='duration':print('duration',r['elapsed'])
