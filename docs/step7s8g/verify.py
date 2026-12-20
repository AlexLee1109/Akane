"""Check existing 7S8G records offline. No stores, inference, model files or network."""
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import median
from subprocess import check_output

here = Path(__file__).resolve().parent
assert __debug__


def git(*args):
    return check_output(['git', *args], cwd=here.parents[1])


def rows(name):
    data = list(map(json.loads, (here / (name + '.jsonl')).read_text().splitlines()))
    assert data[-1]['event'] == 'complete'
    assert Counter(row['role'] for row in data if row['event'] == 'clear') == {'L1': 2, 'L2': 2}
    return data


def events(data, event):
    return [r for r in data if r['event'] == event]


def one(data, event):
    value, = events(data, event)
    return value


def digest(file):
    return sha256(file).hexdigest()


def validate_runtime():
    data = rows('N1')
    plan = one(data, 'plan')
    assert digest((here / 'native.py').read_bytes()) == plan['script']
    files = git('ls-tree', '-r', '--name-only', 'c931c20', 'app').decode().splitlines()
    assert plan['code'] == {p: digest(git('show', 'c931c20:' + p)) for p in files if p.endswith('.py')}
    defaults = one(data, 'defaults')
    assert defaults['l1']['embedding'] == 'on' and not defaults['l2']['pair_eligible']
    assert all(defaults[key]['outputs'] == 'last' for key in ('l1', 'l2'))
    assert [(r['event'], r['role']) for r in data if r['event'] in ('open', 'close')] == [
        (e, role) for role in ('gemma4', 'qwen35', 'gemma4') for e in ('open', 'close')]
    prompts = events(data, 'prompt')
    assert [p['quotes'] for p in prompts[:4]] == [[], [], [1], [1, 2]]
    worker, = (p for p in prompts if p['role'] == 'qwen35')
    assert (worker['tokens'], worker['output'], worker['reasoning'], worker['private_seconds']) == (372,256,1024,72)
    assert worker['task'] and worker['quotes'] == [5,6] and one(data, 'authorization')['exact']
    result, delivery = one(data, 'result'), one(data, 'delivery')
    assert result['owners'][0] == 'l2' and result['status'] == 'COMPLETED'
    assert all('$88' in text and '$2' in text for text in (result['finding'], delivery['public']))
    assert delivery['mode'] == 'protected' and delivery['status'] == 'consumed'
    assert one(data, 'drain')['drained'] and not one(data, 'drain')['live']
    reopened = one(data, 'reopen')
    assert (reopened['messages'], reopened['pending'], reopened['active']) == (3,0,4)
    print('N1 protected handoff, reopen and cleanup verified. Initial quote miss retained.')


def check_templates():
    totals = []
    for name in ('templates-before', 'templates-current', 'recall'):
        data = rows(name)
        quotes = events(data, 'quote')
        assert len(quotes) == 16 and all(r['tokens'] <= 3840 for r in quotes)
        totals.append(sum(r['net'] for r in quotes))
        if name != 'recall':
            assert one(data, 'plan')['code'] == digest((here / 'templates.py').read_bytes())
        if name == 'templates-current':
            for suite, n in [('B',46), ('D',38), ('F',50)]:
                records = events(data, suite)
                assert len(records) == n and all(not r['unwanted'] for r in records)
                for r in records:
                    assert r['tokens'] <= (3840 if r['role']=='L1' else 768)
                    if suite == 'D':
                        assert not r['duplicate'] and (not r['required'] or
                            r['selected'] and r['fitted'] and r['attributed'])
                    else:
                        assert not r['missing'] and not r['duplicates']
            assert one(data, 'components')['stages'] == [792,830,1005,1129,1201,1369]
    assert totals == [1726,1401,1319]
    assert one(data, 'plan')['code'] == digest(git('show','3935271:app/ai/memory/retrieval.py'))
    assert len(events(data, 'case')) == 64
    assert [(r['role'],r['name'],r['missing']) for r in events(data,'case')
            if r['missing'] or r['unwanted'] or r['duplicates']] == [('L2','mixed',['Z43'])]
    assert [r['exact'] for r in events(data, 'N1')] == [True, True, False, True]
    assert not events(data, 'N1')[-1]['extra']
    for ledger in ('vocabulary', 'shipping-vocabulary'):
        tests = events(rows(ledger), 'test')
        assert len(tests) == 9 and all(r['outcome'] == 'passed' for r in tests)
    print('Template checks, two supplemental passes and quote totals', totals)


def scale():
    growth = json.loads((here/'growth.json').read_text())
    for n in (100,1000,10000,50000):
        d = json.loads((here / f'final-{n}.json').read_text())
        assert d['records'] == n and d['bytes'] == sum(growth[str(n)]['bytes'].values())
        assert d['vectors'] <= 3*64 and d['encoder']
        assert len(d['samples']) == (32 if n<=1000 else 16)
        answers = d['results']
        assert len(answers) == 16 and sum(r['copies'] for r in answers) == 0
        assert sum(len(r['got']) for r in answers) == sum(len(r['expected']) for r in answers) == 13
        assert sum(len(set(r['got']) & set(r['expected'])) for r in answers) == 12
        assert sum(bool(r['got']) and r['got'][0] in r['expected'] for r in answers) == 11
        assert not any(r['got'] for r in answers if not r['expected'])
        assert [r['case'] for r in answers if set(r['got']) != set(r['expected'])] == ['person','paraphrase']
        for field, observed in d['warm'].items():
            xs = sorted(row.get(field,0) for row in d['samples'])
            expected = [median(xs),xs[ceil(.95*len(xs))-1],xs[-1]]
            assert all(abs(x-y) <= .0011 for x,y in zip(observed,expected))
        print(n, 'records', d['warm']['elapsed'], 'ms, lock', d['warm']['lock'], 'ms')


assert git('rev-parse','3935271:app').strip() == b'c935c80a36e871bb521e8cc6f83673626ce5ba29'
assert all(path.startswith('app/ai/memory/') for path in
           git('diff','--name-only','3f41412..3935271','--','app').decode().splitlines())
scale()
validate_runtime()
check_templates()
