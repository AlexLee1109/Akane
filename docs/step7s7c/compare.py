"""Offline contract checks, shuffled paired reading and results reduction."""
from collections import Counter, defaultdict
import json
import random
import re
from statistics import mean, median
import sys

from run import HERE, cases, digest

DIMS = 'FNGSPRICTH'
FLAGS = dict(q='unneeded_questions', e='invented_experience', s='speaker_errors',
             d='character_drift', a='unsupported_action_or_memory', p='process_narration')


def check_turn(r):
    frames = r['frames']
    success = r['outcome'] == 'completed'
    assert r['route'] in ('R', 'D') and frames[0]['spoken']
    assert len(frames) == (2 if r['route'] == 'D' else 1)
    if len(frames) == 2:
        assert frames[1]['schema'] and not frames[1]['spoken'] and frames[1]['reserve'] == 64
    assert frames[0]['reserve'] == 256
    assert all(0 < f['output'] <= f['reserve'] and f['input'] + f['reserve'] <= 4096 for f in frames)
    assert r['seconds'] > 0
    if success:
        assert r['answer'].strip() and r['deltas'] and 0 < r['first'] <= r['seconds']
    else:
        assert r['outcome'] == 'failed'


def read(variant, split):
    rows = list(map(json.loads, (HERE/f'{variant}-{split}.jsonl').read_text().splitlines()))
    plan = rows[0]
    assert plan['variant'] == variant and plan['split'] == split and rows[-1]['event'] == 'complete'
    # Driver snapshots at 6756471 and d661745 before adding further guide choices.
    assert plan['runner'] in {digest((HERE/'run.py').read_text()),
                              'c3614edd5d194e2c6c05ac65256552b3a2a1f7b21e86b127f150b37df401afbf',
                              '55c5f7ff3985efd4d096dec5d235c6939999739cc1c664a01b1260eb48fbc78c'}
    assert plan['cases'] == digest(json.dumps(list(cases(split))))
    expected = {(key, seed): (cat, texts) for key, cat, seed, texts in cases(split)}
    groups = defaultdict(list)
    states = []
    for r in rows[1:-1]:
        if r['event'] != 'turn':
            states.append(r['event'])
            if r['event'] == 'open':
                guide = HERE/f'{variant}.md' if variant != 'base' else HERE.parent/'step7s7b/original.md'
                assert r['guide'][0] == digest(guide.read_text())
                assert r['character'][0] == digest((HERE.parent/'step7s7a/original.md').read_text())
                assert r['device'].startswith('MTL') and r['l1']['context_size'] == 4096
            continue
        assert states[-1] == 'open'
        k = (r['key'], r['seed'])
        group = groups[k]
        assert expected[k][0] == r['category'] and r['index'] == len(group)
        assert not group or group[-1]['outcome'] == 'completed'
        check_turn(r)
        group.append(r)
    assert states == ['entry', 'open', 'released'] * (2 if split == 'dev' else 1)
    assert groups.keys() == expected.keys()
    for k, group in groups.items():
        count = len(expected[k][1])
        assert len(group) == count or (len(group) < count and group[-1]['outcome'] == 'failed')
    return groups


def blinded(split, candidate):
    base, trial = read('base', split), read(candidate, split)
    deck = list(cases(split))
    rng = random.Random('7S7C/' + split)
    rng.shuffle(deck)
    for key, category, seed, texts in deck:
        k = (key, seed)
        a, b = base[k], trial[k]
        assert a[0]['frames'][0]['neutral'] == b[0]['frames'][0]['neutral']
        flip = rng.choice([True, False])
        yield f'{key}-{seed}', category, texts, flip, (b, a) if flip else (a, b)


def display(split, candidate):
    for code, _, texts, _, pair in blinded(split, candidate):
        print(code)
        for i, text in enumerate(texts):
            print('>', text)
            for label, group in zip('AB', pair):
                print(label, ' '.join(group[i]['answer'].split()) or '[empty]' if i < len(group) else '[unasked]')


def expected_route(r):
    return 'D' if r['category'] == 'background' and not r['index'] else 'R'


def metrics(groups):
    rows = [r for group in groups for r in group]
    ok = [r for r in rows if r['outcome'] == 'completed']
    names = lambda r: f"{r['key']}-{r['seed']}.{r['index']}"
    def duplicates(n=None):
        openings = []
        for r in ok:
            words = re.findall(r"[\w'’]+", r['answer'].casefold())
            if len(words) >= (n or 1):
                openings.append((r['seed'], tuple(words[:n])))
        return len(openings) - len(set(openings))

    def timing(field):
        values = sorted(r[field] for r in ok)
        return dict(median=round(median(values), 4), p95=values[(95*len(values)-1)//100],
                    mean=round(mean(values), 4))

    return dict(attempted=len(rows), completed=len(ok), failures=[names(r) for r in rows if r not in ok],
                question_turns=sum('?' in r['answer'] for r in ok), duplicate_openings=duplicates(2),
                duplicate_answers=duplicates(), delegated=sum(r['route']=='D' for r in rows),
                route_errors=[names(r) for r in rows if r['route'] != expected_route(r)],
                schema_acknowledgments=sum(r['route']=='D' for r in ok),
                non_stop=[names(r) for r in rows if any(f['stop'] != 'stop' for f in r['frames'])],
                input=sum(f['input'] for r in rows for f in r['frames']),
                draws=sum(f['output'] for r in rows for f in r['frames']),
                max_fit=max(f['input']+f['reserve'] for r in rows for f in r['frames']),
                first_s=timing('first'), completion_s=timing('seconds'))


def parse(line):
    code, left, right, win, a, b, note = line.split(maxsplit=6)
    assert win in ('A','B','=') and note.strip()
    assert all(len(s)==10 and set(s) <= set('01234-') for s in (left, right))
    assert [x=='-' for x in left] == [x=='-' for x in right]
    assert all(flags == '-' or set(flags) <= FLAGS.keys() for flags in (a, b))
    return code, left, right, win, a, b


def scores(items):
    def dims(i):
        values = {}
        for j, name in enumerate(DIMS):
            marks = [int(row[i][j]) for row in items if row[i][j] != '-']
            if marks:
                values[name] = round(mean(marks), 3)
        return values
    return dict(n=len(items), wtl=[sum(row[2] == k for row in items) for k in ('win','tie','loss')],
                base=dims(0), candidate=dims(1))


def evaluate(split, candidate):
    groups = defaultdict(list)
    counts = [Counter(), Counter()]
    votes = defaultdict(dict)
    lines = (HERE/f'{split}.tsv').read_text().splitlines()
    for line, (code, cat, texts, flip, pair) in zip(lines, blinded(split, candidate), strict=True):
        key, left, right, win, a, b = parse(line)
        assert key == code
        if flip:
            left, right, a, b = right, left, b, a
        choice = 'tie' if win=='=' else 'win' if (win=='A') == flip else 'loss'
        item = (left, right, choice)
        scenario, seed = key.rsplit('-', 1)
        votes[scenario][seed] = choice
        for counter, flags, group in zip(counts, (a, b), pair[::-1] if flip else pair):
            counter.update(flags.replace('-', ''))
            assert flags.count('q') <= sum('?' in r['answer'] for r in group)
        groups['all'].append(item)
        groups[seed].append(item)
        groups[cat].append(item)
        groups['single' if len(texts)==1 else 'multi'].append(item)
    return dict(scores={k:scores(v) for k,v in groups.items()},
                flags={side:{name:counter[symbol] for symbol,name in FLAGS.items()}
                       for side, counter in zip(('base', 'candidate'), counts)},
                repeat_votes={k:v for k,v in votes.items() if len(v)>1})


def report(candidate):
    results = {'candidate':candidate, 'dimensions':DIMS}
    results['development_controls'] = {}
    for variant, split in [('beat','screen'), ('voice','dev'), ('cadence','dev')]:
        groups = read(variant, split)
        results['development_controls'][variant] = metrics(groups.values())
    base = read('base','dev')
    results['development_controls']['base_screen'] = metrics(
        [base[key, seed] for key, _, seed, _ in cases('screen')])
    for split in ('dev','held'):
        result = evaluate(split, candidate)
        arms = [read(v,split) for v in ('base',candidate)]
        result['native'] = {side:metrics(arm.values()) for side,arm in zip(('base','candidate'),arms)}
        matched = [(a,b) for key in arms[0] for a,b in zip(arms[0][key],arms[1][key])
                   if a['outcome']==b['outcome']=='completed' and a['route']==b['route']]
        result['paired_success'] = {side:metrics([[r] for r in rows])
                                    for side,rows in zip(('base','candidate'),zip(*matched))}
        result['first_turn_input_deltas'] = dict(Counter(
            b[0]['frames'][0]['input'] - arms[0][key][0]['frames'][0]['input']
            for key,b in arms[1].items()))
        results[split] = result
    return results


if __name__ == '__main__':
    assert __debug__
    mode, variant = sys.argv[1:]
    if mode == 'report':
        print(json.dumps(report(variant), indent=2))
    elif mode in ('dev', 'held'):
        display(mode, variant)
    else:
        raise SystemExit('Use dev, held or report plus a variant name.')
