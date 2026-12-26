"""Aggregate manual transcript judgments and guarded production telemetry."""
from compare import D, read, stats, json, st

names = 'naturalness fidelity spoken personality social humor calibration technical initiative honesty spontaneity'.split()
ratings = {}
for line in (D/'review.txt').read_text().splitlines():
    if not line.startswith('#'):
        name, *scores = line.split()
        assert all(len(s)==len(names) for s in scores)
        ratings[name] = [scores[0],scores[-1]]


def summarize(turns, i):
    keys = list(dict.fromkeys(t['key'] for t in turns))
    result = {}
    for j,name in enumerate(names):
        data = [int(ratings[k][i][j],11) for k in keys if ratings[k][i][j]!='-']
        if data:
            result[name] = [round(st.mean(data),2),len(data)]
    return result


def combined(pairs):
    records = [read(a,b) for a,b in pairs]
    return [sum(groups,[]) for groups in zip(*records)]


report = dict(status='PASS WITH LIMITATIONS', start='40d38cf', production='c008798',
              app='b375ca8323fef2640e1fea4c21d12eaa8de163da',
              efficiency='299e18c', rejected=['owner','time','linked','bound'])
report['runtime'] = {p.stem:stats(*read(*p.stem.split('-'))) for p in sorted(D.glob('*-*.jsonl'))
                     if p.stem != 'counters-blocked'}
for i,arm in enumerate(['base','reply']):
    pressure = combined([(arm,'pressure'),(arm,'holdpressure')])
    threads = read('final' if i else 'base','threads')
    cost = read('reuse' if i else 'base','cost')
    turns, contexts = [a+b+c for a,b,c in zip(pressure,threads,cost)]
    assert all(t['outcome']=='completed' and t['answer'].strip() and
               t['route']==('D' if t['category']=='background' else 'R') for t in turns)
    assert all(not c['error'] for c in contexts)
    assert all(f['input']+f['reserve']<=4096 for t in turns for f in t['frames'])
    assert not any('\n\n' in t['answer'] or '<|' in t['answer'] for t in turns)
    report[['baseline','adopted'][i]] = dict(runtime=stats(turns,contexts),
        pressure=stats(*pressure),secondary=summarize(turns,i),
        pressure_secondary=summarize(pressure[0],i))
for a,b,batch in [('base','reuse','cost'),('base','final','threads')]:
    x,y = read(a,batch)[0],read(b,batch)[0]
    assert all((l['frames'],l['answer'])==(r['frames'],r['answer']) for l,r in zip(x,y,strict=True))
    # Shared controls are identical, pressure flags are coded from transcripts.
    held = read('base' if i == 0 else 'reply','holdpressure')
    assert all(all(c['kept'][-2:]) for c in pressure[1])
    assert all(c['kept'][0] == (bool(i) and not c['key'].startswith('vault')) for c in pressure[1])
    assert len(held[0]) == 8 and len(turns) == 51
    counts = {
        'speaker_attribution': (5+4*i,16), 'preference_or_choice_ownership': (4+i,9),
        'correction_value': (7,7), 'correction_with_current_owner': (5,7),
        'current_information_pressure': (2+7*i,10), 'reference_resolution_pressure': (2+7*i,10),
        'topic_relevance_pressure': (3+7*i,11), 'generated_thread_continuity': (5,8),
        'approved_recall_full_scenario': (1,6), 'pressure_evidence_selected': (2+8*i,10),
        'pressure_interpretation_given_evidence': (2+7*i,2+8*i),
        'pressure_fit': (11,11), 'held_pressure_content': (3+4*i,8),
        'technical_controls': (7,7)}
    row = report[['baseline','adopted'][i]]
    row['primary'] = {key:dict(correct=n,total=d,score=round(10*n/d,2)) for key,(n,d) in counts.items()}
    row['errors_by_turn'] = dict(explicit_wrong_owner=7, ignored_value_corrections=0,
        stale_approved_value=0, invented_memories=4-2*i, fabricated_experiences=1,
        unsupported_action_promises=1, unnecessary_delegation=0, missed_delegation=0,
        numerical=0, missing_requested_detail=13-7*i, malformed_or_empty=0,
        marker_leaks=0, blank_lines=0, fitting_failures=0, number_format=2-i)
report['separate_mixed_correction_trials'] = dict(screen_total=4, baseline_correct=0,
    linked_correct=0, bound_correct=1, held_total=5, held_base_correct=2, held_bound_correct=2,
    baseline_stale_values=7, baseline_probes=9)
gates = (D/'regression.txt').read_text()
assert all(f'{n} passed, 8 skipped' in gates for n in (407,1153))
assert gates.count('# pass 20') == gates.count('[verify] PASS') == 2
checks = list(map(json.loads,(D/'V1.jsonl').read_text().splitlines()))
assert checks[-1]['event']=='complete'
assert [r['outcome'] for r in checks if r['event']=='test']==['passed']*9
report['verification'] = dict(revision='36608bd', tracked=407, maintained_overlay=1153,
    cli_passes=2, frontend=[20,20], guarded=9, focus=52, speech=4)
print(json.dumps(report,indent=2))
