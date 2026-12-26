"""Verify measurements independently of a working native runtime."""
import json
from pathlib import Path
import subprocess
import sys

D = Path(__file__).resolve().parent


def test_reduction_and_coverage():
    report = subprocess.check_output([sys.executable, '-B', str(D/'reduce.py')])
    assert report == (D/'results.json').read_bytes()
    data = json.loads(report)
    assert data['baseline_primary']['threads']==16
    assert data['fresh']['primary']['preference']==dict(public=11,baseline=7,tie=6)
    assert data['fresh']['primary']['public']['errors']['a']==1
    for arm in ('public','baseline'):
        metrics=data['fresh']['all'][arm]['observed']
        assert metrics['attempted']==metrics['completed']==64
        assert metrics['missed']==['cables-320.0']
        assert metrics['unnecessary_jobs']==['rules-320.0']


def test_controls_and_pressure():
    data=json.loads((D/'results.json').read_text())['integration']
    for arm in ['baseline','source','chronology']:
        rows=[r for r in data[arm+'-fit'] if r['event']=='fit']
        assert len(rows)==2
        assert all(r['retained']==3 and r['protected'] and r['previous'] and
                   r['supplied']==(arm!='baseline') and r['fitted']+256<=4096 for r in rows)
    for arm in ['baseline','public']:
        rows=[r for r in data[arm+'-speech'] if r['event']=='speech']
        assert len(rows)==2
        assert all(r['last_public']<r['audio'][0][0]<r['first_word'] and r['lag']<1 for r in rows)
    for batch in ['baseline-controlled','public-controlled','baseline-protected']:
        records=data[batch]
        assert records[-1]['pending']==0
        delivery,=[r for r in records if r['event']=='delivery']
        assert delivery['status']=='consumed'
        assert all(s in delivery['answer'] for s in ['Orchid','$48','Willow','$54','Iris','$53','by $5'])
