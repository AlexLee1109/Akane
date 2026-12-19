"""Offline comparisons. No model calls. Run from project root with PYTHONPATH=."""
import json
from dataclasses import asdict
from pathlib import Path

from app.ai.inference.resources import L2ResourceError, MemoryReading, UNIFIED_NATIVE_MEMORY as policy

here = Path(__file__).resolve().parent
docs = here.parent
M = 2**20
G, Q, reserve = (policy.gemma_entry_bytes, policy.qwen_entry_bytes, policy.running_reserve_bytes)


def check(now, base, **options):
    try:
        policy.check(now, base, **options)
    except L2ResourceError as error:
        return type(error).__name__
    return 'pass'


def fresh(now, allocation):
    return check(now, now, allocation_bytes=allocation, entry=True)


def reading(row):
    if 'm' in row:
        *counts, pool = row['m']
        return MemoryReading(*counts, available_vm_bytes=pool)
    if 'memory' in row and row['memory']:
        return MemoryReading(**row['memory'])


def replay(path, names):
    rows = list(map(json.loads, path.read_text().splitlines()))
    intervals = {}
    for i, row in enumerate(rows):
        if row['event'] != 'construct':
            continue
        begin = max(j for j in range(i) if rows[j].get('phase') == 'check_quiet')
        end = next((j for j in range(i, len(rows)) if rows[j]['event']=='release'), len(rows))
        final = max(j for j in range(i, end) if rows[j].get('phase') in
                    ('check_quiet','_model','_ctx','check_loading') or rows[j]['event']=='construction_end')
        key = names[len(intervals)]
        intervals[key] = (begin, final, end, 'G' if 'gemma' in row['file'] else 'Q')
    samples = []
    first = next(i for i,r in enumerate(rows) if reading(r))
    for i, row in enumerate(rows):
        now = reading(row)
        if not now:
            continue
        event = row['event']
        guard = event in ('guard','denied')
        key = next((k for k,(a,_,b,_) in intervals.items() if a<=i<b), None)
        start, cold_end, _, role = intervals.get(key, (first, -1, None, None))
        stage = ('cold' if i<=cold_end else 'resident') if key else 'outside'
        if event=='result':  # W records task snapshots at shutdown
            key, stage, role = 'W','delayed','Q'
            start = intervals[key][0]
        ref = reading(rows[start])
        base = MemoryReading(**row['baseline']) if row.get('baseline') else ref
        opt = row.get('options', {})
        pool = now.available_vm_bytes
        applicable = max(opt.get('minimum_vm_bytes') or 0,policy.required_bytes(opt.get('allocation_bytes',0)))
        floor = policy.entry_available_percent if opt.get('entry') else policy.running_available_percent
        incremental = role=='G' and stage=='resident'
        samples.append(dict(line=i+1,t=row['t'] if stage!='delayed' else None, interval=key,
            stage=stage, source=row.get('phase',event), guard=guard,
            reference='exact' if row.get('baseline') else start+1,
            pool=pool/M, G=(pool-G)/M, Q=(pool-Q)/M, reserve=(pool-reserve)/M,
            available=now.available-floor, pressure=now.pressure, swap=now.swap_mib-base.swap_mib,
            pages=now.pageout_mib-base.pageout_mib, applied=(pool-applicable)/M if guard else None,
            replay=check(now,base,**opt) if guard else None,
            addQ=fresh(now,policy.qwen_allocation_bytes) if incremental else None,
            holders='clear' if event=='no_holders' else 'preflight clear' if row.get('phase')=='preflight' else None))
    summary = {}
    for key,(a,_,end,role) in intervals.items():
        guards = [r for r in samples if r['guard'] and r['interval']==key]
        entry = guards[0]['pool']
        stats = {}
        for phase in ('cold','resident'):
            group = [r for r in guards if r['stage']==phase]
            if not group:
                continue
            stats[phase] = dict(n=len(group),drop=entry-min(r['pool'] for r in group),
                minima={k:min(r[k] for r in group) for k in ('G','Q','reserve','available','applied')},
                below={k:sum(r[k]<0 for r in group) for k in ('G','Q','reserve','available','applied')},
                spans_s={k:round(sum(y['t']-x['t'] for x,y in zip(group,group[1:])
                             if x[k]<0 and y[k]<0),6) for k in ('G','Q')},
                peak={k:max(r[k] for r in group) for k in ('pressure','swap','pages')},
                rejected=sum(r['replay']!='pass' for r in group))
        close = next((r['t'] for r in rows[end:] if r['event']=='released'), None)
        after = next(([round(r['t']-close,6),r['pool'],r['line']] for r in samples
                      if close and r['t'] and r['t']>close), None)
        summary[key] = dict(entry=entry, margin=guards[0][role], phases=stats,
            gap_s=round(max((y['t']-x['t'] for x,y in zip(guards,guards[1:])), default=0),6),
            recovery=after)
    return dict(file=path.name, intervals=summary, columns=list(samples[0]),
                samples=[list(r.values()) for r in samples])


def save(path, records):
    path.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in records))


def historical():
    for name, keys in [('idle',[]), ('application',['A1','A2','A3']), ('worker',['W']),
                       ('remaining',['L']), ('receipt',['P'])]:
        yield replay(docs/'step7s8a'/(name+'.jsonl'),keys)


if __name__ == '__main__':
    (here/'policy-before.json').write_text(json.dumps(asdict(policy),indent=2)+'\n')
    save(here/'replay.jsonl',historical())
