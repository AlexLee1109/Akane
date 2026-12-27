"""Aggregate scored panels. No classification of response text."""
import json,sys
from pathlib import Path
from audit import check, score
from review import D, read, stats
arm=sys.argv[1]
for panel in (('shorts','longer') if arm=='production' else ('singles','repeats','sessions','returns')):
    if not (D/f'{panel}.marks').exists(): continue
    ratings=score(arm,panel)
    print(panel)
    for name,row in ratings.items():
        data=check(name,panel)
        print(name,row['mean'],row['dimensions'],data['completed'],data['mismatches'])
        print(data['timing']['all'])
    def means(name):
        return {k:sum(v.values())/len(v) for k,v in ratings[name]['ratings'].items()}
    a,b=means('base'),means(arm)
    print('wins, ties, losses',sum(b[k]>v for k,v in a.items()),sum(b[k]==v for k,v in a.items()),sum(b[k]<v for k,v in a.items()))
if arm!='production' and all((D/f'{panel}.marks').exists() for panel in ('singles','sessions','repeats','returns')):
    for name in ('base',arm):
        panels=('singles','sessions','repeats','returns')
        sets=[sum(read(name,p).values(),[]) for p in panels]
        groups={'first_after_load':[s[0] for s in sets],
                'warm_singles':[r for s in sets[::2] for r in s[1:]],
                'warm_openings':[r for s in sets[1::2] for r in s[1:] if not r['index']],
                'followups':[r for s in sets[1::2] for r in s if r['index']]}
        for k,v in groups.items():
            print(name,k,stats(v))
        print(name,'memory',[(p,check(name,p)['available_bytes_min'],check(name,p)['pageout_delta_mib'],check(name,p)['swap_delta_mib']) for p in panels])
