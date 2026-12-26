"""Score additional arms against frozen baseline marks. Never overwrite baseline."""
from review import *
arm=sys.argv[1]
baseline=json.loads((D/'base-scores.json').read_text())
pairs={key for key,_,_ in panel(arm)}
assert set(pairs)==set(baseline)
marks={}
for batch in ('fresh','again','pair'):
    for x,y in zip(read('base',batch),read(arm,batch),strict=True):
        key=x['key']
        assert key==y['key'] and x['outcome']==y['outcome']=='completed'
        if arm=='cue': assert x['frames'][0]['sha']==y['frames'][0]['sha']
        if x['answer']==y['answer']:
            marks[key]=baseline[key]
        else:
            print(key,y['answer'].replace('\n',' '))
if (D/f'{arm}-marks.txt').exists():
    for line in (D/f'{arm}-marks.txt').read_text().splitlines():
        key,rating=line.split()
        assert key not in marks and len(rating)==len(baseline[key])
        marks[key]=rating
    assert set(marks)==set(baseline)
    (D/f'{arm}-scores.json').write_text(json.dumps(marks,indent=1)+'\n')
    for split,values in scores(marks).items(): print(split,values)
