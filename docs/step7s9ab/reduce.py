"""Reduce recorded traces offline. No model imports."""
import json
from pathlib import Path
from statistics import median

here = Path(__file__).parent
rows = {}
for label in ('before', 'after', 'liveBefore', 'liveAfter'):
    cases = json.loads((here/f'{label}.json').read_text())
    group = rows[label] = {}
    warm = []
    for key, r in cases.items():
        q, syn, sources = r['queue'], r['synth'], r['sources']
        assert len(q) == len(syn) == len(sources) == len(r['received']) == len(r['sent'])
        assert all(abs(s['ms']-a['duration']*1000)<.01 for s,a in zip(syn,sources))
        assert r['words'] == sorted(r['words'])
        origin = r['submit']
        mark = lambda value: round(value-origin,1)
        gaps = [1000*(b['t']-a['t']-a['duration']) for a,b in zip(sources,sources[1:])]
        group[key] = dict(
            native_ttft=round(r['native_first_ms'],1) if 'native_first_ms' in r else None,
            native_total=round(r['generation_ms'],1) if 'generation_ms' in r else None,
            first_public=mark(r['first']), ready_and_queued=mark(q[0][0]),
            synthesis=mark(syn[0]['start']), samples=mark(syn[0]['end']),
            pcm_event=mark(r['sent'][0]), received=mark(r['received'][0]),
            scheduled=mark(sources[0]['scheduled']), signal=mark(sources[0]['signal']),
            first_word=mark(r['words'][0]), last_word_minus_end=round(r['words'][-1]-sources[-1]['end'],1),
            chunks=len(sources), queue_peak=max(a[2] for a in q),
            max_scheduling_gap=round(max(gaps,default=0),1),
            audio_ms=round(sum(s['ms'] for s in syn),1))
        if key not in ('casual','paint'):
            warm.extend(syn)
    total = sum(s['end']-s['start'] for s in warm)
    group['warm'] = dict(chunks=len(warm),median_synth_ms=round(median(s['end']-s['start'] for s in warm),1),
                         rtf=round(total/sum(s['ms'] for s in warm),3),
                         process_cpu_percent=round(100*sum(s['cpu_ms'] for s in warm)/total))
for key in ('paint','sky'):
    a,b = [json.loads((here/f'{label}.json').read_text())[key] for label in ('liveBefore','liveAfter')]
    assert a['reply']==b['reply']
for key in ('technical','price'):
    for label in ('before','after'):
        size = (here/f'{label}-{key}.wav').stat().st_size
        assert abs(size - 44 - rows[label][key]['audio_ms']*48) < 3
results = dict(units='Milliseconds from browser submit except native model durations, offsets, counts and warm summaries',
               observation='One pair per input. Muted Chromium analyser, no listening or hardware timing. Word timing estimated.',
               trials=rows,
               concurrency=dict(paired='preflight shortfall',protected='pressure 2 cancellation, unloaded',
                                live_overlap_verified=False, publication='controlled regression only'))
print(json.dumps(results,indent=2))
