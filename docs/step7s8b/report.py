"""Evaluate B once the observer exits. Print derived data without regenerating any load."""
import json
from replay import M, here, reading, replay

path = here/'measurements.jsonl'
rows = list(map(json.loads,path.read_text().splitlines()))
data = replay(path,['B1','B2','B3'])
print(json.dumps(data['intervals'],indent=1))
for label in ('idle_pre','idle_post'):
    points = [r for r in rows if r['event']==label]
    if points:
        pools = [reading(r).available_vm_bytes/M for r in points]
        print(label, 'pool range',min(pools),max(pools),max(pools)-min(pools),
              'seconds',round(points[-1]['t']-points[0]['t'],4))
for i,row in enumerate(rows):
    event = row['event']
    m = reading(row)
    if m and (event!='guard' or row.get('phase') in ('check_quiet','_model','_ctx')):
        print(row['t'],row.get('phase',event),m.available_vm_bytes/M, m.available, m.pressure,
              m.swap_mib,m.pageout_mib,row['p'][:2],
              (round(row['t']-row['origin'],4),row['live'],row['loading']) if 'origin' in row else '')
    if event=='construct':
        segment = rows[i:]
        end = next((j for j,r in enumerate(segment) if r['event']=='release'),len(segment))
        values = [r[k] for r in segment[:end] for k in ('p','peak') if r.get(k)]
        print('process maxima',list(map(max,zip(*values)))[:2])
    if event in ('released','construction_end','restore','stop','delivery','drained','reopened','interrupted'):
        print(row['t'],event, {k:v for k,v in row.items() if k in
            ('seconds','ms','finish_reason','sampled_tokens','state','active','owners','equal','messages','reason')})
