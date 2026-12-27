"""Rebuild the release report from frozen native traces, marks and test logs."""
import json
from hashlib import sha256
import re
import subprocess
import sys

from review import D
from localcheck import verify, crossover
from qualification import integration
from supplement import stable, controls, isolate, history


def checks():
    logs = (D / 'regression.txt').read_text()
    digests = re.findall(r'^([0-9a-f]{64})  (.+\.log)$', logs, re.M)
    assert len(digests)==6
    for digest, name in digests:
        assert sha256((D/'regression-logs'/(name+'.txt')).read_bytes()).hexdigest()==digest
    cli = list(map(int, re.findall(r'^Ran (\d+) tests', logs, re.M)))
    pytest = list(map(int, re.findall(r'^(\d+) passed, 8 skipped', logs, re.M)))
    node = list(map(int, re.findall(r'^# pass (\d+)', logs, re.M)))
    assert logs.count('[verify] PASS') == logs.count('# fail 0') == 2
    assert len(cli) == len(pytest) == len(node) == 2 and 'FAILED' not in logs
    guard = [json.loads(line) for line in (D / 'V1.jsonl').read_text().splitlines()]
    assert guard[-1]['event'] == 'complete'
    deferred = [r['outcome'] for r in guard if r['event'] == 'test']
    assert deferred == ['passed'] * 9
    counts = {}
    for label in ('focused', 'transport', 'cancellation'):
        report = (D / f'{label}.txt').read_text()
        assert ' failed' not in report
        counts[label] = int(re.search(r'(\d+) passed', report).group(1))
    return dict(exports=['tracked', 'maintained'], pytest=pytest, shared_skips=8,
                maintained_digest_deferred=1, cli=cli, node=node, guarded=len(deferred), **counts)


def report():
    audited = json.loads(subprocess.check_output([sys.executable, '-B', str(D/'audit.py'), 'currentrc', *sys.argv[1:]]))
    revision, tree = (D / 'tested.txt').read_text().split()
    assert subprocess.check_output(['git', 'rev-parse', revision+':app'], text=True).strip() == tree
    result = dict(
        status='PASS WITH LIMITATIONS',
        baseline='d1c37a8550b43b6ed1f94c1091bbd9ba1bdf39ed',
        baseline_app='421bb23636b4c0705846721b4405ff8532f25575',
        production=revision, app=tree, adopted='currentrc',
        rejected=['duet','binary','verbs','authority','echo','action','close','retained','steady','heritage','lean','front','cadence'],
        excluded=['excluded-reset.jsonl','excluded-observer.jsonl'],
        continuation=dict(seed_pairs=stable(), technical=controls(), ablations=isolate(), ownership=history()),
        regression=checks(), integration=integration(), replay=verify(), crossover=crossover(),
        limits=['One partially masked evaluator, short synthetic trajectories',
                'Uneven judgment, factual errors, unsupported experiences and public process commentary',
                'Incomplete retrieval and attribution', 'Sequential real worker, no simultaneous load trial',
                'Transport timing only, no physical playback measurement'],
        **audited)
    return result


if __name__ == '__main__':
    print(json.dumps(report(), indent=2))
