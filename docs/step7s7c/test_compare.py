"""No model, app, personal data or network needed."""
import copy
import json
import unittest

from compare import HERE, digest, report, cases, check_turn, expected_route, metrics, parse, read


class Evidence(unittest.TestCase):
    def test_split(self):
        dev, held = ({k: texts for k, _, s, texts in cases(split) if s == 320} for split in ('dev', 'held'))
        self.assertFalse(dev.keys() & held.keys())
        self.assertFalse({t for ts in dev.values() for t in ts} & {t for ts in held.values() for t in ts})
        self.assertEqual([29, 11], [sum(len(x) == 1 for x in d.values()) for d in (dev, held)])
        self.assertEqual([38, 15], [len(dev), len(held)])
        self.assertTrue({k for k, *_ in cases('screen')} <= dev.keys())
        self.assertEqual(12, sum(s == 947 for part in ['dev', 'held'] for _, _, s, _ in cases(part)))

    def test_empty_speech_retained(self):
        data = read('base', 'dev')
        self.assertEqual({'shift-320.0', 'pause-947.0'}, set(metrics(data.values())['failures']))
        self.assertTrue(data['recipe', 320][1]['frames'][0]['approved'])
        with self.assertRaises(AssertionError):
            check_turn(dict(data['shift', 320][0], outcome='completed'))

    def test_broken_contract(self):
        data = read('beat', 'screen')
        row = data['tiles', 320][0]
        self.assertEqual(row['route'], expected_route(row))
        self.assertEqual('R', expected_route(dict(row, index=1)))
        self.assertEqual('R', expected_route(dict(row, category='opinion')))
        for index, field, bad in ((0,'input',4000), (1,'schema',False), (1,'output',65)):
            with self.subTest(field=field), self.assertRaises(AssertionError):
                changed = copy.deepcopy(row)
                changed['frames'][index][field] = bad
                check_turn(changed)

    def test_observed_control_failures(self):
        beat = read('beat', 'screen')
        cadence = read('cadence', 'dev')
        self.assertEqual('80', beat['number',320][0]['answer'])
        self.assertEqual('12', cadence['number',320][0]['answer'])
        self.assertEqual(1, metrics(cadence.values())['duplicate_answers'])
        self.assertEqual([], metrics(cadence.values())['route_errors'])

    def test_published_results(self):
        actual = json.loads(json.dumps(report('grounded')))
        self.assertEqual(actual, json.loads((HERE/'results.json').read_text()))
        self.assertEqual(actual['held']['scores']['320']['n'], 15)

    def test_worker_controls(self):
        paths = [HERE/f'{arm}-{mode}.jsonl' for arm in ('base','grounded') for mode in ('protected','failure')]
        for path in [*paths, HERE/'base-concurrent.jsonl']:
            with self.subTest(path=path.name):
                rows = list(map(json.loads, path.read_text().splitlines()))
                self.assertEqual(rows[0]['driver'], digest((HERE/'worker.py').read_text()))
                self.assertEqual([r['event'] for r in rows[-2:]], ['released', 'complete'])
                self.assertEqual(rows[-1]['pending'], 0)
                self.assertEqual([r['exact'] for r in rows if r['event']=='authorized'], [True])
                delivered = [r for r in rows if r['event']=='delivery']
                if 'failure' in path.name:
                    self.assertFalse(delivered)
                    self.assertEqual([r['status'] for r in rows if r['event']=='injected'], ['FAILED'])
                    continue
                terminal, = [r['terminal'] for r in rows if r['event']=='terminal']
                if 'concurrent' in path.name:
                    self.assertEqual(terminal['failure'], 'memory_pressure')
                    self.assertFalse(delivered)
                    self.assertIsNone(terminal['sampled_tokens'])
                    continue
                self.assertEqual((terminal['lease'],terminal['termination']), ('protected','stop'))
                self.assertEqual([r['status'] for r in delivered], ['consumed'])
                self.assertEqual(rows[-1]['reopened'], 5)
                answer = delivered[0]['answer']
                self.assertTrue(all(str(v) in answer for v in (48, 54, 53)))
                # Check the finding margin separately from successful delivery.
                self.assertEqual('by $5' in answer, path.name.startswith('base-'))

    def test_separate_sensitivity_coverage(self):
        from sensitivity import follow_up
        existing = {(k,s) for split in ['dev','held'] for k,_,s,_ in cases(split)}
        expected = [(k,s,i) for k,_,s,texts in follow_up() for i in range(len(texts))]
        self.assertEqual(len(expected), 15)
        self.assertFalse(any((k,s) in existing for k,s,i in expected))
        for arm in ('base', 'grounded'):
            data = list(map(json.loads, (HERE/f'{arm}-sensitivity.jsonl').read_text().splitlines()))
            self.assertEqual(data[0]['driver'], digest((HERE/'sensitivity.py').read_text()))
            self.assertEqual(data[-1]['event'], 'complete')
            turns = [r for r in data if r['event']=='turn']
            self.assertEqual(expected, [(r['key'], r['seed'], r['index']) for r in turns])
            for r in turns:
                check_turn(r)

    def test_review_keys(self):
        parse('row 3333333--4 2222222--3 A q - test')
        for bad in ('3333333-34', '3333333--5', '1111'):
            with self.assertRaises(AssertionError):
                parse(f'row 3333333--4 {bad} A q - test')


if __name__ == '__main__':
    unittest.main()
