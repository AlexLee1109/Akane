from audit import audit
from read import D,events
for file in sorted(D.glob('*-q*_*.jsonl'),key=lambda x:x.name.split('-')[1]):
    rows=events(file.stem)
    if rows[-1]['event']!='complete':
        print(file.stem,'pending')
        continue
    r=audit(file.stem)
    print(file.stem,r.get('status'),r.get('budget'))
    for key in ['finding','delivery','followup']:
        if key in r: print(key,r[key])
