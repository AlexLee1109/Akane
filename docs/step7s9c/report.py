"""Rebuild the 7S9C report from the sealed logs without loading any models."""
import json
from pathlib import Path
from reduce import analyze, sizes, MiB

here = Path(__file__).parent


def rows(name):
    return list(map(json.loads, (here/f'{name}.jsonl').read_text().splitlines()))


def desktop(name):
    doc = json.loads((here/f'{name}.json').read_text())
    assert doc['complete']
    observations = []
    for turn in doc['rows']:
        src = turn['sources']
        t = turn['submit']
        def delay(seq):
            return round(seq[0]-t, 2) if seq else None
        observations.append(dict(
            message=turn['message'], terminal=turn['terminal'],
            full_text=turn['text']==turn['reply'], received=len(turn['received']), sources=len(src),
            pcm_ms=delay(turn['received']), text_ms=delay(turn['words']),
            schedule_ms=delay([x['scheduled'] for x in src]),
            signal_ms=delay([x['signal'] for x in src if 'signal' in x]),
            stop_ms=delay([x['stop'] for x in src if 'stop' in x]),
            gaps_ms=[round(1000*(b['t']-a['t']-a['duration']),2) for a,b in zip(src,src[1:])],
            mouth_pushes=sum(op=='push' for op,_ in turn['mouth']),
            pushes_after_stop=sum(op=='push' and when>src[0]['stop'] for op,when in turn['mouth'])
                               if src and 'stop' in src[0] else None))
    return dict(turns=observations, **{k:doc[k] for k in (
        'bridge_cancel','old_count','new_count','old_after','delivered') if k in doc})


def trace(label):
    data = analyze(label)
    events = [r for r in rows(label) if r['t']<=data['last_t']]
    data['evidence'] = [r for r in events if r['event'] in (
        'published','switch_pending','pending_reply','seed_checkpoint','final_rows',
        'later_timer','play','played','finish')]
    data['cold_entry_mib'] = [sizes(r['reading']) for r in events if r['event']=='entry'
                              and r['allocation']==data['config']['policy']['qwen_allocation_bytes']]
    data['native'] = [dict(t=r['t'], arch=r['arch'], lazy=r['lazy'], load=r['load'], rows=r['rows'])
                      for r in events if r['event']=='open']
    data['grammar_calls'] = sum(r['grammar'] for r in events if r['event']=='generate')
    data['release'] = [dict(t=r['t'], arch=r['arch'], close=r['seconds'], **sizes(r))
                       for r in events if r['event']=='close']
    if label=='Recovery':
        data['refusal'] = next(r['detail']['terminal'] for r in events if r['event']=='terminal')
    if label=='Concurrent':
        q = next(r['metrics'] for r in events if r['event']=='exit' and r['arch']=='qwen35')
        g = next(r['metrics'] for r in events if r['event']=='exit' and r['arch']=='gemma4'
                 and r['metrics']['started_monotonic']>q['started_monotonic'])
        begin = max(m['started_monotonic']+m['first_token_seconds'] for m in (q,g))
        end = min(q['finding_started_monotonic'] or q['last_checkpoint_monotonic'],g['last_checkpoint_monotonic'])
        data['decode_overlap_s'] = max(0,end-begin)
        start = next(r['t'] for r in events if r['event']=='send' and r['key']=='studio')
        data['studio_s'] = {e:next(r['t'] for r in events if r['event']==e and r['t']>start)-start
                            for e in ('public','pcm','done')}
    return data


if __name__ == '__main__':
    runs = {key:trace(key) for key in ('Protected','Endurance','Persist','PersistRead',
                                       'Recovery','RecoveryLive','Optional','Concurrent')}
    popup = {key:desktop(key) for key in ('Desktop-first','Desktop-restart','Escape-first')}
    assert all(r['cleared'] for r in runs.values())
    assert runs['Endurance']['duration']>=1800 and len(runs['Endurance']['jobs'])==2
    assert runs['Optional']['runtime']['l2']['lazy_input'] and not runs['Concurrent']['runtime']['l2']['lazy_input']
    assert '827 passed, 181 subtests passed' in (here/'pytest.log').read_text()
    assert '# pass 29' in (here/'node.log').read_text() and '# fail 0' in (here/'node.log').read_text()
    result = dict(base='701b25c04cadb3ba149cc3dbcd26a92bb3bd52dc',
        manifests=['initial.sha256','server.sha256','app.sha256','native.sha256','desktop.sha256','suite.sha256'],
        statuses={'A':'QUALIFIED','B':'BOUNDED QUALIFICATION ONLY','C':'NOT QUALIFIED'},
        scope='Endurance covers the server. Popup cancellation was corrected separately. No physical listening or visual sign-off.',
        units='Monotonic seconds unless labelled. Raw memory in bytes. Process and host summaries in MiB. Foreground groups are medians.',
        regressions=dict(python=827,subtests=181,client=29,failures=0),
        postflight=dict(exit_code=1,reason='Second preflight applied the cold worker margin after clean shutdown',
                        event=rows('Endurance')[-1],replacement=['Persist','PersistRead']),
        concurrent_retry=dict(status='DEFERRED — INSUFFICIENT HEADROOM', observations=rows('Recheck')),
        runs=runs, desktop=popup)
    (here/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
