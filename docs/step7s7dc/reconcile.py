"""Verify candidate identity, seed isolation and authority boundaries across all held logs."""
from compare import frames, compare
from review import D,read
import subprocess, hashlib, json, tempfile

def main():
    expected = {}
    with tempfile.TemporaryDirectory() as scratch:
        from pathlib import Path
        root=Path(scratch)
        paths = [line[6:] for line in (D/'currentrc.patch').read_text().splitlines() if line.startswith('+++ b/')]
        for name in paths:
            (root/name).parent.mkdir(exist_ok=True,parents=True)
            (root/name).write_bytes(subprocess.check_output(['git','show','d1c37a8:'+name]))
        subprocess.run(['patch','-s','-F0','-p1','-d',scratch],input=(D/'currentrc.patch').read_bytes(),check=True)
        for name in paths:
            expected[name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
            if (D.parents[1]/name).read_bytes()!=(root/name).read_bytes():
                raise AssertionError('working tree differs from RC '+name)
    print('RC',expected)
    for p in sorted([*D.glob('currentrc-*.jsonl'), *D.glob('production-*.jsonl')]):
        for r in map(json.loads,p.read_text().splitlines()):
            if r['event']=='export':
                assert all(r['changes'][n]==v for n,v in expected.items())
    for arm in ('base','currentrc'):
        for x,y in (('singles','repeats'),('sessions','returns')):
            a,b=frames(arm,x),frames(arm,y)
            shared=[k for k in b if k[1:]==(0,0)]
            assert all(a[k]['sha']==b[k]['sha'] and a[k]['seed']==2137 and b[k]['seed']==3511 for k in shared)
            print(arm,x,y,'repeat openings identical',len(shared))
            for tag in (x,y):
                records=read(arm,tag)
                data=frames(arm,tag)
                for k,turns in records.items():
                    for t in turns:
                        f=data[k,t['index'],0]
                        assert t['question'] in f['rendered']
                        assert 'reference' not in f['roles']
                        if t['index']==0:
                            assert t['frames'][0]['reused']==0 and 'assistant' not in f['roles']
                        else:
                            assert 'assistant' in f['roles']
                print(arm,tag,'profiles',len(records),'turns',sum(map(len,records.values())))
    for arm in ('base','production'):
        for tag in ('shorts','longer','handover'):
            records=read(arm,tag)
            data=frames(arm,tag)
            for key,turns in records.items():
                for i,t in enumerate(turns):
                    f=data[key,i,0]
                    assert t['seed']==f['seed']==4153
                    assert 'reference' not in f['roles']
                    if i==0:
                        assert 'assistant' not in f['roles'] and not t['frames'][0]['reused']
                    else:
                        assert 'assistant' in f['roles'] and turns[i-1]['answer'] in f['rendered']
            print(arm,tag,'profiles',len(records),'turns',sum(map(len,records.values())))
    print('retrieval',compare('base','retrieval','currentrc','retrieval'))

if __name__=='__main__':main()
