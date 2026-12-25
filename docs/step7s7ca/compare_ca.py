"""Offline validation, shuffled A/B reading and anchored score reduction. No model imports."""
from collections import Counter, defaultdict
import json
from math import ceil
import random
import re
from statistics import mean, median
import sys

from run_evaluation import APP, BASE, HERE, plan, run
from compare import check_turn

DIMS = ('naturalness fidelity personality spontaneity humor rhythm social opinion initiative '
        'length context continuity technical honesty spoken').split()
FLAGS = dict(q='unnecessary_question', e='unnecessary_explanation', a='unsupported_action',
             f='invented_experience', s='speaker_error', n='numeric_error', t='missing_detail',
             p='process_narration', v='unsupported_perception', l='label', i='internal_marker')
ARMS = ('baseline', 'placement')


def validate(name, split, rows):
    meta = rows[0]
    assert meta['event'] == 'plan' and rows[-1]['event'] == 'complete'
    assert (meta['variant'], meta['split'], meta['app']) == (name, split, APP)
    expected = list(plan(split))
    grouped = defaultdict(list)
    state = []
    if split == 'fresh' or name == 'placement':
        assert rows[1]['event'] == 'variant'
    for r in rows[1:-1]:
        event = r['event']
        if event == 'variant':
            if name == 'placement' or split == 'fresh':
                assert r['source'] == run.digest((HERE/'variants.py').read_text())
                assert meta['driver'] == run.digest((HERE/'run_evaluation.py').read_text())
        elif event == 'open':
            assert r['guide'][0] == BASE and r['binding'] == '0.3.38'
            assert r['character'][0] == json.loads((HERE/'app.json').read_text())['app/ai/conversation/character.md']
            assert r['config']['thinking'] is False and not r['l2']['loaded']
            assert r['l1']['context_size'] == 4096 and r['l2']['context_size'] == 2048
            assert r['l1']['profile_reason'] == 'qualified' and r['l2']['execution_policy'] == 'sequential'
            assert r['config']['l1_spoken_sampling']['repeat_penalty'] == (1.08 if name == 'sampling' else 1.10)
            state.append(event)
        elif event in ('entry', 'released'):
            state.append(event)
        elif event == 'turn':
            assert state[-1] == 'open'
            check_turn(r)
            group = grouped[r['key'], r['seed']]
            assert r['index'] == len(group) and (not group or group[-1]['outcome'] == 'completed')
            group.append(r)
        else:
            assert event == 'unasked'
        if 'memory' in r:
            m = r['memory']
            if event == 'entry':
                start = m
            assert m['pressure'] == 1 and m['swap_mib'] <= start['swap_mib']
            assert 0 <= m['pageout_mib']-start['pageout_mib'] <= 8
    assert state == ['entry', 'open', 'released'] * (2 if ('recipe', 320) in grouped else 1)
    if name not in ARMS:
        expected = [row for row in expected if (row[0], row[2]) in grouped]
    assert len(expected) == meta['count'] == len(grouped)
    assert meta['cases'] == run.digest(json.dumps(expected))
    for k, category, s, texts in expected:
        group = grouped[k, s]
        assert group and all(r['category'] == category for r in group)
        assert len(group) == len(texts) or (len(group) < len(texts) and group[-1]['outcome'] == 'failed')
    return dict(grouped)


def read(name, split='known'):
    rows = list(map(json.loads, (HERE/f'{name}-{split}.jsonl').read_text().splitlines()))
    return validate(name, split, rows)


def deck():
    base, candidate = [read(arm, 'fresh') for arm in ARMS]
    rng = random.Random('CA/25Dec/paired')
    cases = list(plan('fresh'))
    rng.shuffle(cases)
    for k, tags, s, texts in cases:
        left, right = base[k, s], candidate[k, s]
        assert left[0]['frames'][0]['neutral'] == right[0]['frames'][0]['neutral']
        flip = rng.choice([True, False])
        yield f'{k}-{s}', tags, texts, flip, (right, left) if flip else (left, right)


def display():
    for code, tags, texts, _, pair in deck():
        print(code, tags)
        for index, text in enumerate(texts):
            print('>', text)
            for label, group in zip('AB', pair):
                print(label, group[index]['answer'] or '[empty]' if index < len(group) else '[unasked]')


def describe(values):
    values = sorted(v for v in values if v is not None)
    if values:
        return dict(median=round(median(values), 4), p95=round(values[ceil(.95*len(values))-1], 4),
                    min=round(values[0], 4), max=round(values[-1], 4))


def key(r):
    return f"{r['key']}-{r['seed']}.{r['index']}"


def measured(rows):
    if not rows:
        return {}
    ok = [r for r in rows if r['outcome'] == 'completed']
    frames = [f for r in rows for f in r['frames']]
    direct = [r['frames'][0] for r in ok if r['route'] == 'R']
    openings, replies, words = [], [], []
    for r in ok:
        tokens = re.findall(r"[\w'’]+", ' '.join(r.get('opening', [])) or r['answer'].casefold())
        if len(tokens) >= 2:
            openings.append((r['seed'], ' '.join(tokens[:2]).casefold()))
        replies.append((r['seed'], r.get('answer_hash', r['answer'].strip().casefold())))
        words.append(r.get('words', len(r['answer'].split())))
    expect = lambda r: 'background' in r['category'] and r['index'] == 0
    return dict(attempted=len(rows), completed=len(ok), empty=[key(r) for r in rows if not r['answer'].strip()],
                failures=[key(r) for r in rows if r not in ok], stops=dict(Counter(f['stop'] for f in frames)),
                delegated=sum(r['route']=='D' for r in rows),
                missed=[key(r) for r in rows if expect(r) and r['route']!='D'],
                unnecessary_jobs=[key(r) for r in rows if not expect(r) and r['route']=='D'],
                questions=sum(r.get('question', '?' in r['answer']) for r in ok),
                repeated_openings=len(openings)-len(set(openings)), repeated_answers=len(replies)-len(set(replies)),
                blank_lines=[key(r) for r in ok if '\n\n' in r['answer']],
                marker_candidates=[key(r) for r in ok if re.search(
                    r'(?im)^(?:akane|user|assistant|decision|[rd]|speak|my response):|<think>|<\|turn>|\(R\)', r['answer'])],
                words=describe(words), total_words=sum(words),
                input=sum(f['input'] for f in frames), input_chars=sum(f['chars'] for f in frames),
                generated=sum(f['output'] for f in frames), reused=sum(f['reused'] for f in frames),
                max_fit=max(f['input']+f['reserve'] for f in frames),
                draw_s=describe(f['draw'] for f in direct), native_text_s=describe(f['text'] for f in direct),
                direct_decode_tps=describe(f['tps'] for f in direct),
                public_delta_s=describe(r['first'] for r in ok), completion_s=describe(r['seconds'] for r in ok),
                min_pool_bytes=min(r['memory']['available_vm_bytes'] for r in rows))


def evidence(name, split='known'):
    base, trial = read('baseline', split), read(name, split)
    lengths = {(k, s): len(ts) for k, _, s, ts in plan(split)}
    out = {}
    for subset, multi in [('all', None), ('single', False), ('multi', True)]:
        pairs = [k for k in trial if multi is None or (lengths[k] > 1) == multi]
        if not pairs:
            continue
        for k in pairs:
            assert base[k][0]['frames'][0]['neutral'] == trial[k][0]['frames'][0]['neutral'], k
        matched = [(a,b) for k in pairs for a,b in zip(base[k], trial[k])
                   if a['outcome'] == b['outcome'] == 'completed' and a['route'] == b['route']]
        out[subset] = dict(scenarios=len(pairs), planned=sum(lengths[k] for k in pairs),
                           observed=measured([r for k in pairs for r in trial[k]]),
                           paired=[measured([pair[i] for pair in matched]) for i in range(2)])
        if len(matched) != out[subset]['planned']:
            out[subset]['baseline_observed'] = measured([r for k in pairs for r in base[k]])
    return out


def reviews():
    rows = {}
    for line in (HERE/'review.tsv').read_text().splitlines():
        code, a, b, pref, fa, fb, note = line.split(maxsplit=6)
        assert code not in rows and pref in ('A','B','=') and note
        rows[code] = (a, b, pref, fa, fb)
    result = []
    for code, tags, texts, flip, _ in deck():
        a, b, pref, fa, fb = rows.pop(code)
        mask = {'humor':'humor' in tags, 'opinion':'opinion' in tags, 'technical':'technical' in tags,
                'continuity':len(texts)>1}
        for score in (a,b):
            assert len(score) == len(DIMS) and set(score) <= set('01234-'), (code, score)
            assert all((v!='-') == mask.get(d, True) for d,v in zip(DIMS, score)), (code, score)
        assert all(f=='-' or set(f)<=FLAGS.keys() for f in (fa,fb)), code
        if flip:
            a, b, fa, fb = b, a, fb, fa
        win = 'tie' if pref=='=' else 'win' if (pref=='A') == flip else 'loss'
        result.append(dict(code=code, multi=len(texts)>1, primary=code.endswith('-320'),
                           scores=[a,b], flags=[fa,fb], left=ARMS[int(flip)], preference=win))
    assert not rows
    return result


def scored(rows):
    def scores(i):
        return {d:round(2.5*mean(values), 3) for j,d in enumerate(DIMS)
                if (values:=[int(r['scores'][i][j]) for r in rows if r['scores'][i][j]!='-'])}
    return dict(n=len(rows), preference=dict(Counter(r['preference'] for r in rows)),
                applicable={d:sum(r['scores'][0][j]!='-' for r in rows) for j,d in enumerate(DIMS)},
                scores=[scores(i) for i in range(2)],
                flags=[{v:sum(r['flags'][i].count(k) for r in rows) for k,v in FLAGS.items()} for i in range(2)])


def reviewed_known():
    counts = {}
    for name, by_flag in json.loads((HERE/'known-flags.json').read_text()).items():
        rows = {key(r):r for g in read(name).values() for r in g}
        for flag, turns in by_flag.items():
            assert flag in FLAGS and len(set(turns)) == len(turns) and set(turns) <= rows.keys()
            if flag == 'q':
                assert all('?' in rows[turn]['answer'] for turn in turns)
        counts[name] = {v:len(by_flag.get(f, [])) for f,v in FLAGS.items()}
    assert counts.keys() == set(ARMS)
    return counts


def integration():
    summary = {}
    for name in ('baseline-protected', 'baseline-controlled', 'placement-controlled', 'baseline-failure',
                 'baseline-fit', 'placement-fit', 'baseline-speech', 'placement-speech'):
        rows = list(map(json.loads, (HERE/f'{name}.jsonl').read_text().splitlines()))
        variant, mode = name.split('-')
        assert rows[0]['variant'] == variant and rows[0]['mode'] == mode
        assert rows[-1]['event'] == 'complete'
        def events(event):
            return [r for r in rows if r['event'] == event]
        entry, = events('entry')
        released, = events('released')
        first, end = entry['memory'], released['memory']
        assert end['pressure'] == first['pressure'] == 1 and end['swap_mib'] <= first['swap_mib']
        assert 0 <= end['pageout_mib'] - first['pageout_mib'] <= 8
        assert all(r['stop'] == 'stop' for r in events('end'))
        row = summary[name] = dict(swap_change=end['swap_mib']-first['swap_mib'],
                                   pageout_change=end['pageout_mib']-first['pageout_mib'])
        if mode == 'speech':
            speech = events('speech')
            assert len(speech) == 2
            for r in speech:
                assert 0 < r['first_public'] <= r['audio'][0][0] < r['first_word'] <= r['last_word']
                assert r['word_events'] >= len(r['answer'].split())
                assert all(duration > 0 for _, duration in r['audio'])
            row.update(speech=speech)
        elif mode == 'fit':
            checks = events('fit')
            assert len(checks) == (4 if variant=='baseline' else 2)
            assert all(r['protected'] and r['offered'] == 1 and r['error'] is None for r in checks)
            row.update(fit=checks, answers=[r['answer'] for r in events('turn')])
        else:
            assert len(events('authorized')) == 1 and events('authorized')[0]['exact']
            assert rows[-1]['pending'] == 0
            row.update(reopened=rows[-1]['reopened'], replies=[r['answer'] for r in events('reply')])
            if mode == 'failure':
                assert events('injected')[0]['status'] == 'FAILED' and not events('delivery')
            else:
                terminal, = events('terminal')
                finding, = events('finding')
                delivery, = events('delivery')
                assert terminal['status'] == 'COMPLETED' and delivery['status'] == 'consumed'
                assert finding['sha'] == run.digest(finding['answer'])
                if mode == 'protected':
                    assert terminal['lease'] == 'protected'
                    row.update(worker_seconds=terminal['terminal']['execution_seconds'])
                else:
                    assert events('pending_chat')[0]['queued']
                    assert not any(r['owner'] == 'qwen35' for r in events('start'))
                row.update(finding=finding['answer'], delivery=delivery['answer'])
    assert summary['baseline-controlled']['finding'] == summary['placement-controlled']['finding']
    return summary


def quantitative(groups, paired):
    primary, threads = groups['primary'], groups['multi']
    base, trial = primary['scores']
    old, new = threads['scores']
    before, after = paired
    pref = primary['preference']
    return {
        'naturalness': trial['naturalness'] - base['naturalness'] >= .75,
        'preference': pref.get('win', 0) >= 16 and pref.get('loss', 0) <= 4,
        'thread_naturalness': new['naturalness'] >= old['naturalness'],
        'thread_expression': all(new[d] >= old[d] - .25 for d in ('personality','initiative','social')),
        'fidelity_grounding_continuity': all(trial[d] >= base[d] for d in ('fidelity','context','continuity')),
        'technical_and_honesty_means': all(trial[d] >= base[d] - .25 for d in ('technical','honesty')),
        'prompt_growth': after['input'] <= 1.1*before['input'],
        'median_first_delta': after['public_delta_s']['median'] <= 1.1*before['public_delta_s']['median'],
        'median_completion': after['completion_s']['median'] <= 1.1*before['completion_s']['median'],
        'p95_completion': after['completion_s']['p95'] <= 1.15*before['completion_s']['p95'],
    }


def report():
    rows = reviews()
    groups = {'primary':[r for r in rows if r['primary']], 'repeat':[r for r in rows if not r['primary']]}
    for name, m in [('single',False),('multi',True)]:
        groups[name] = [r for r in groups['primary'] if r['multi']==m]
    scores = {k:scored(g) for k,g in groups.items()}
    fresh = evidence('placement','fresh')
    changes = {r['code'].rsplit('-',1)[0]:r['preference'] for r in groups['primary']}
    return dict(app=APP, arms=list(ARMS), dimensions=DIMS, flags=FLAGS, integration=integration(),
                verdict='ISSUES', adopted='baseline', production_changes=[],
                disqualifying_known_cases=['send-320.0', 'private-320.0', 'bridge-320.2', 'edit-320.1'],
                score_scale='Unweighted scenario mean x 2.5. Primary and repeat judgments separate.',
                evidence_sha256={path.name:run.digest(path.read_text()) for path in
                                 [*HERE.glob('*.jsonl'), HERE/'review.tsv', HERE/'known-flags.json',
                                  HERE/'fresh.json', HERE/'app.json']},
                repeat_changes={r['code']:[changes[r['code'].rsplit('-',1)[0]], r['preference']]
                                for r in groups['repeat'] if changes[r['code'].rsplit('-',1)[0]]!=r['preference']},
                known={name:evidence(name)['all'] for name in ('roles','response','voice','sampling','examples')},
                reviewed_known=reviewed_known(), known_final=evidence('placement'), fresh=fresh,
                subjective=scores, quantitative=quantitative(scores, fresh['all']['paired']), orientation={r['code']:r['left'] for r in rows})


if __name__ == '__main__':
    if sys.argv[1:] == ['blind']:
        display()
    elif sys.argv[1:] == ['report']:
        print(json.dumps(report(), indent=2, sort_keys=True))
    else:
        raise SystemExit('Use blind or report')
