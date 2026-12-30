"""Offline measurements. Missing evidence stays null. All times in seconds unless labelled."""
from pathlib import Path
import json
import sys
from statistics import median

here = Path(__file__).parent
MiB = 2**20


def med(seq):
    nums = [x for x in seq if x is not None]
    return round(median(nums), 4) if nums else None


def sizes(row):
    return {k:round(row[k]/MiB, 2) for k in (
        'rss','footprint','compressed','available_vm_bytes','free_file_bytes') if k in row}


def analyze(label):
    rows = list(map(json.loads, (here/f'{label}.jsonl').read_text().splitlines()))
    if label == 'Endurance':
        rows = rows[:next(i for i,r in enumerate(rows) if i and r['event']=='config')]

    def find(name):
        return [r for r in rows if r['event']==name]

    def one(name):
        return next(iter(find(name)), {})

    turns, jobs, audio = [], [], []
    last = active = None
    for r in rows:
        e = r['event']
        t = r['t']
        if e=='open' and r['arch']=='gemma4':
            last = None
        elif e=='send':
            key = r['key']
            kind = 'cold' if last is None else 'warm' if last==key else 'switch'
            start = t
            active = dict(t=t, key=key, kind=kind, l1_calls=0, pcm=0)
        elif e=='generate' and r['arch']=='gemma4':
            if active:
                active['l1_calls'] += 1
            else:
                last = 'delivery'
        elif e=='exit' and r['arch']=='gemma4' and active:
            m = r['metrics']
            active.setdefault('native',m['first_token_seconds'])
            active.setdefault('reuse',m['reused_prompt_tokens'])
            active.setdefault('tps',r['tps'])
        elif e=='exit' and r['arch']=='qwen35':
            m = r['metrics']
            jobs.append(dict(exit=t, duration=m['total_seconds'], reasoning=m['reasoning_tokens'],
                             finding=m['finding_tokens'], tps=r['tps'], finish=m['finish_reason']))
        elif e=='cancel':
            cancel = t
        elif e=='terminal' and jobs:
            jobs[-1].update(key=r['key'], status=r['status'], terminal=t,
                            load=r['owner']['last_load_seconds'], detail=r['detail'].get('terminal'))
            if r['status']=='CANCELLED' and 'cancel' in locals():
                jobs[-1]['cancel_to_terminal'] = t-cancel
        elif e=='published' and jobs:
            jobs[-1].update(exit_to_publication=t-jobs[-1]['exit'], published=t)
        elif e=='synth':
            audio.append(r)
        elif e=='error':
            active = None
        elif active:
            if e in ('public','reply','segment','visible','pcm'):
                if e=='pcm':
                    active['pcm'] += 1
                active.setdefault('first_pcm' if e=='pcm' else e,round(t-start,5))
            elif e=='done':
                active.update(task=r['task'], done=t-start)
                if active.get('first_pcm') is not None:
                    assert active['visible'] >= active['first_pcm'] and active['pcm']==r['chunks']
                turns.append(active)
                last = active['key']
                active = None

    def stats(group):
        return dict(n=len(group), **{field:med(x.get(field) for x in group) for field in
            ('native','public','reply','segment','first_pcm','visible','done','reuse','tps')})

    host = [r for r in rows if 'pressure' in r]
    end = one('finish')
    main = [x for x in turns if x['t'] < end.get('t',float('inf'))]
    normal = [x for x in main if not x['task']]
    prefixes = {r['prefix'] for r in find('generate') if r['prefix']}
    return dict(config=one('config'), runtime=one('startup').get('runtime'), duration=end.get('elapsed'),
        last_t=rows[-1]['t'], foreground=dict(
            requests=len(main), ordinary=len(normal), acknowledgments=len(main)-len(normal),
            single=sum(x['l1_calls']==1 for x in normal), prefixes=sorted(prefixes),
            prefix_checks=sum(bool(r['prefix']) for r in find('generate')),
            groups={k:stats([x for x in normal if x['kind']==k]) for k in ('cold','warm','switch')},
            all_spoken=stats(main), first=main[:1], tasks=stats([x for x in main if x['task']])),
        jobs=jobs, errors=[r for r in rows if r['event'] in
                           ('error','guard','insufficient','missing_delegation','incomplete_task')],
        speech=dict(chunks=len(audio), audio_s=sum(x['audio'] for x in audio),
            rtf=sum(x['wall'] for x in audio)/sum(x['audio'] for x in audio) if audio else None,
            queue_peak=max((x['depth'] for x in find('segment')), default=None)),
        host=dict(pressure=sorted({x['pressure'] for x in host}), available_min=min(x['available'] for x in host),
            pool_min=min(x['available_vm_bytes'] for x in host)/MiB,
            free_file_min=min(x['free_file_bytes'] for x in host)/MiB,
            swap_start=host[0]['swap_mib'],swap_max=max(x['swap_mib'] for x in host),swap_end=host[-1]['swap_mib'],
            pageouts=host[-1]['pageout_mib']-host[0]['pageout_mib'],
            anonymous_peak=max(x['pages']['Anonymous pages'] for x in host)/64,
            compressor_peak=max(x['pages']['Pages occupied by compressor'] for x in host)/64),
        process_mib=dict(peak={k:round(max(x[k] for x in rows)/MiB,2) for k in ('rss','footprint','compressed')},
            states={k:sizes(one(k)) for k in ('empty','gemma','done','before_task','restored','after_idle','closed','shutdown')},
            worker_peak=[sizes(max(group,key=lambda x:x['rss'])) for group in
                         [[x for x in host if x['worker']=='ready']] if group]),
        owners={a:dict(opens=sum(x['arch']==a for x in find('open')),
            closes=sum(x['arch']==a for x in find('close')),
            close_s=med(x['seconds'] for x in find('close') if x['arch']==a)) for a in ('gemma4','qwen35')},
        cleared=rows[-1]['event']=='no_holders', periodic=one('timer'), persistence=one('reopened'))


if __name__=='__main__':
    print(json.dumps({key:analyze(key) for key in sys.argv[1:]},indent=2))
