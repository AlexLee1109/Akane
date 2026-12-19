"""Summarize complete or interrupted ledgers. No app imports, no inference."""
from pathlib import Path
import json
import re
from statistics import median
import sys

root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
for name in ('idle','worker','application','remaining','receipt'):
    records = [json.loads(line) for line in (root/(name+'.jsonl')).read_text().splitlines()]
    print(name)
    for event in sorted({r['event'] for r in records if 'ms' in r}):
        rows = [r for r in records if r['event']==event]
        ms = [r['ms'] for r in rows]
        cpu = [r['cpu'] for r in rows if 'cpu' in r]
        print(event,len(rows),'ms min/median/max',*(round(v,4) for v in (min(ms),median(ms),max(ms))),
              'thread cpu median',round(median(cpu),4) if cpu else '-')
    for i,row in enumerate(records):
        event = row['event']
        if event=='construction_end':
            for place in ('CPU','MTL0'):
                spans = [float(re.search(r'=\s+([.0-9]+) MiB',a)[1]) for a in row['allocations']
                         if place+'_Mapped model buffer size' in a]
                print(place,len(spans),'reported mapped spans MiB',round(sum(spans),2))
        if event=='construct':
            segment = records[i-1:]
            end = next((j for j,r in enumerate(segment) if r['event']=='release'),len(segment))
            segment = segment[:end]
            samples = [r['m'] for r in segment if 'm' in r]
            if not samples:
                continue
            pool = [r[4]/2**20 for r in samples]
            process = [r[k] for r in segment for k in ('p','peak') if r.get(k)]
            print(row['file'],'guards',len(samples),'pool MiB entry/min/drop',pool[0],min(pool),pool[0]-min(pool),
                  'min %',min(r[0] for r in samples),'max pressure',max(r[1] for r in samples),
                  'swap/pageout delta MiB',*[max(r[k] for r in samples)-samples[0][k] for k in (2,3)],
                  'process peaks',list(map(max,zip(*process))))
        if event=='stop':
            p = row.get('backend_delta')
            duration = row['total_seconds']
            print('generation',row['prompt_tokens'],row.get('evaluated'),row['reused_prompt_tokens'],
                  'sampled',row['sampled_tokens'],row['finish_reason'],'prefill tok/s',
                  round(1000*p[0]/p[1],2) if p and p[1] else 'n/a',
                  'first/total/tok_s',row['first_token_seconds'],duration,row['decode'])
