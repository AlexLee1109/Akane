"""Offline replay of synthetic 7S8I evidence. No model imports."""
import json
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
logs = {path.stem:list(map(json.loads,path.read_text().splitlines())) for path in here.glob('*.jsonl')}
mib = 2**20


def rows(case, name):
    return [row for row in logs[case] if row['event']==name]


def med(values):
    return round(median(values), 3)


def summary(case):
    data = logs[case]
    assert data[-1]['event']=='end' and len(rows(case,'clear'))==2
    readings = [r['reading'] for r in data if 'reading' in r]
    assert all(x['metrics']['finish_reason']=='stop' for x in rows(case,'exit'))
    return dict(library=data[0]['library'], seconds=data[-1]['t'],
                peak_rss_mib=round(max(r['rss'] for r in data)/mib,2),
                peak_footprint_mib=round(max(r['physical'] for r in data)/mib,2),
                pressure=max(r['pressure'] for r in readings),
                swap_growth_mib=round(max(r['swap_mib'] for r in readings)-readings[0]['swap_mib'],2),
                pageout_growth_mib=round(readings[-1]['pageout_mib']-readings[0]['pageout_mib'],3),
                load_s={r['role']:round(r['seconds'],3) for r in rows(case,'open')},
                close_s={r['role']:round(r['seconds'],3) for r in rows(case,'close')})


def turns(case):
    return [(x['prompt'],y['reply']) for x,y in zip(rows(case,'generation'), rows(case,'reply'),strict=True)]


def matched(case, indices):
    def get(event):
        return [rows(case,event)[i] for i in indices]
    replies = get('reply')
    exits = get('exit')
    draws = [x['draws'] for x in exits]
    counters = [sum(r['ms'] for r in rows(case,'counter') if a['t']<r['t']<b['t'])
                for a,b in zip(get('send'),get('assembly'))]
    return dict(n=len(indices), ttft_ms=med(1000*r['first'] for r in replies),
                ttft_range_ms=[round(f(1000*r['first'] for r in replies),2) for f in (min,max)],
                total_ms=med(1000*r['total'] for r in replies), counter_ms=med(counters),
                assembly_ms=med(r['ms'] for r in get('assembly')),
                tokenize_ms=med(r['token_ms'] for r in get('generation')),
                kv_check_ms=med(r['ms'] for r in get('prune')),
                kv_reuse=med(r['reused'] for r in get('prune')),
                prefill_tokens=med(d[0][0] for d in draws),
                prefill_eval_ms=med(d[0][1] for d in draws),
                prefill_sync_ms=med(d[0][2] for d in draws),
                routing_sample_ms=med(d[0][3]+d[1][3] for d in draws),
                single_eval_ms=med(x[1] for d in draws for x in d[2:]),
                single_sync_ms=med(x[2] for d in draws for x in d[2:]),
                public_sample_ms=med(x[3] for d in draws for x in d[2:]),
                decode_tps=med(r['tps'] for r in exits),
                post_first_eval_sync_sample_tps=med((len(d)-3)*1000/sum(sum(x[1:]) for x in d[3:]) for d in draws))


def worker(case):
    samples = rows(case,'exit')
    return dict(n=len(samples), input_pages=[x['counts'][-1] for x in rows(case,'pages')],
                full_file_pages=[x['counts'][2] for x in rows(case,'pages')],
                rss_mib=med(x['rss']/mib for x in samples),
                footprint_mib=med(x['physical']/mib for x in samples),
                first_draw_ms=med(x['metrics']['first_token_seconds']*1000 for x in samples),
                elapsed_s=med(x['metrics']['total_seconds'] for x in samples),
                tps=med(x['tps'] for x in samples), graph_hits=[x['reused_graphs'] for x in samples])


assert turns('Before') == turns('Default') == turns('After')
assert len(set(turns('Graph')[2:]))==1
assert (here/'masks-stock.json').read_bytes()==(here/'masks-efficient.json').read_bytes()
workers = ['Qstock','Qlazy','WorkerStock','WorkerFast']
assert len({str(r['text']) for c in workers for r in rows(c,'output')})==1
digests = [r['sample_digest'] for c in workers[2:] for r in rows(c,'exit')]
assert len(digests)==4 and len(set(digests))==1
initial, follow = rows('Recall','generation')
assert [initial['prompt'],follow['prompt']] == [x['prompt'] for x in rows('Mixed','generation')[-3::2]]
assert rows('Recall','reply')[0]['reply']==rows('Mixed','reply')[-1]['reply']
active = [r for r in rows('Mixed','reply') if r['key'].startswith('active')]
assert len(active)==4 and len({r['reply'] for r in active})==1
assert [r['reused'] for r in rows('Mixed','prune') if r['role']=='L1'][5:9]==[0,753,753,0]
assert all(r['after']>r['before'] for r in rows('Mixed','overlap'))
l2 = [r for r in rows('Mixed','exit') if r['role']=='L2']
assert len(rows('Mixed','delivery'))==1 and rows('Mixed','summary')[0]['frontier']==4
assert rows('Mixed','speech')[0]['chunks']>0
trace = [list(map(int,line.split()[1:])) for line in (here/'graph.log').read_text().splitlines()
         if line.startswith('I_GRAPH ')]
graph = {}
for flag in (False, True):
    indices = [i for i,r in enumerate(rows('Graph','send')) if i>=2 and r['single']==flag]
    samples = [rows('Graph','exit')[i] for i in indices]
    graph[str(flag)] = dict(n=len(indices), nodes=sorted({x[5] for x in trace if x[0]==1 and (x[5]==2259)==flag}),
                            median_single_ms=med(median(sum(x[1:]) for x in r['draws'][3:]) for r in samples),
                            tps=med(r['tps'] for r in samples), reused=[r['reused_graphs'] for r in samples])
graph['single_build_us']=med(t[1] for t in trace if t[0]==1 and t[1] and t[5]==2282)
graph['single_alloc_us']=med(t[2] for t in trace if t[0]==1 and t[1] and t[5]==2282)
graph['warm_prefill_53_us']=next(t[1:] for t in trace if t[0]==53)
graph['single_reused_inputs_us']=med(t[3] for t in trace if t[0]==1 and t[1]==0 and t[5]==2282)
assert '810 passed, 181 subtests passed' in (here/'pytest.log').read_text()
assert '# pass 21' in (here/'node.log').read_text()
results=dict(seed=42, phase="7S8I", default_library="installed", optional_library="native/7s8i/lib",
             adopted=['system frame reuse within profile', 'spawn memory probes',
                      'optional native token grammar filter', 'optional lazy untied Qwen input'],
             rejected=['single-token shared-row pruning bypass'], sustained_qualified=False,
             regression=dict(pytest=810, subtests=181, node=21, focused=80, focused_subtests=29),
              runs={c:summary(c) for c in sorted(logs)}, graph=graph,
             foreground={c:dict(cold=matched(c,[0]),warm=matched(c,range(1,10,2)),
                                switch=matched(c,range(2,10,2))) for c in ['Before','Default','After']},
             identical_prompt_reply_pairs=10, worker={c:worker(c) for c in workers}, worker_sample_digest=digests[0],
             integrated=dict(ttft_ms=[[r['key'],round(r['first']*1000,2)] for r in rows('Mixed','reply')],
                             active_reset_ms=med(1000*active[i]['first'] for i in (0,3)),
                             active_reuse_ms=med(1000*active[i]['first'] for i in (1,2)),
                             qwen_seconds=[x['metrics']['total_seconds'] for x in l2],
                             qwen_tps=[x['tps'] for x in l2], summary_frontier=4,
                             compass_recall='miss on both builds', speech_chunks=rows('Mixed','speech')[0]['chunks'],
                             sustained=False))
(here/'results.json').write_text(json.dumps(results, indent=2)+'\n')
