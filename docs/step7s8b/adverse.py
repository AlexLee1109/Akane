"""Compare adverse evidence without inventing counters or historical guard baselines."""
import json
from replay import G, Q, M, reserve, MemoryReading, policy, fresh, check, docs, here, save


def margins(pool):
    return dict(pool=pool/M, G=(pool-G)/M, Q=(pool-Q)/M, reserve=(pool-reserve)/M)


def legacy():
    # Verified excerpts. The two local handoffs are outside git.
    for model, decline, estimate in [('G',5507481600,policy.gemma_allocation_bytes),
                                     ('Q',8084094976,policy.qwen_allocation_bytes)]:
        yield dict(source='7S3C lines 9-12, Gemma also 7S4 line 14', model=model,
                   historical_decline_bytes=decline, allowance_less_decline=(estimate-decline)/M,
                   interrupted=model=='Q')
    for point,pool in [('idle Gemma',8670445568),('Q refused',8760295424),
                       ('sequential Q entry',13815480320),('Q constructor end',7747125248),
                       ('Q generation minimum',7459258368),('G restore entry',14021836800)]:
        yield dict(source='469b478d:docs/STEP7S4CD_HANDOFF.md', point=point, **margins(pool))

    yield dict(source='7S4 foreground responsiveness line 31', point='Q refused',
               historical_floor=8589934592/M, historical_margin=(8358592512-8589934592)/M,
               **margins(8358592512))


def cases():
    yield from legacy()
    for folder,names in [('step7s5g6',['B','C','cancel','supplement-C']), ('step7s6h',['journey','retry'])]:
        for name in names:
            path = docs/folder/(name+'.jsonl')
            rows = list(map(json.loads,path.read_text().splitlines()))
            events = {r.get('event'):r for r in rows}
            cleanup = events['cleanup']
            reopened = events['reopened']
            samples = []
            models = {(r['event'],r['t']):r['model'] for r in rows if 'model' in r and 't' in r}
            for r in next((r['samples'] for r in rows if 'samples' in r), rows):
                for k in ('first','last','memory','reading'):
                    if not isinstance(r.get(k),dict) or 'available_vm_bytes' not in r[k]:
                        continue
                    m = MemoryReading(**r[k])
                    samples.append(dict(event=r['event'],field=k,t=r.get('t') if k not in ('first','last') else None,
                        model=models.get((r['event'],r.get('t'))),**margins(m.available_vm_bytes),
                        available=m.available-policy.entry_available_percent,pressure=m.pressure,
                        freshG=fresh(m,policy.gemma_allocation_bytes),freshQ=fresh(m,policy.qwen_allocation_bytes),
                        same_worker=check(m,m),same_foreground=check(m,m,foreground=True)))
            peak = cleanup['peak']
            yield dict(source=str(path.relative_to(docs)), result=events['result']['state'],
                cause=events['result'].get('cause'), restored=events['restored']['ready'],
                pending=reopened['pending'],peak_pressure=peak,worker_pressure_allowed=(peak==1),
                totals={k:cleanup[k] for k in ('minimum_pool','swap_delta','pageout_delta','holders','leases')},
                samples=samples)


if __name__=='__main__':
    save(here/'adverse-replay.jsonl',cases())
