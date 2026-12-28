"""Audit only the private synthetic endurance export after application shutdown."""
from audit import load
from pathlib import Path
import sys,json
from uuid import uuid4
from app import session
from app.ai.memory.findings import recover_findings
root=Path(sys.argv[1]).resolve()
assert root.parent==Path('/private/tmp') and root.name.startswith('dc.')
data=root/'live'/'synthetic'
assert not (root/'live'/'models').is_symlink() and data.is_dir()
logs=load('Pfinal1',False)
assert logs[-1]['event']=='complete' and logs[-15]['event']=='released'
def ev(k):return [r for r in logs if r['event']==k]
assert len(ev('authorized'))==len(ev('result'))==len(ev('delivery'))==1
assert ev('delivery')[0]['status']=='consumed' and ev('duration')[0]['elapsed']>=1800
assert all(r['ok'] for r in ev('guard')) and all(r['seed']==3023 for r in ev('sampler'))
assert len(ev('loaded'))==len(ev('closed'))==5
assert len(ev('non_task_generation'))==1
print('monotonic',ev('duration')[0]['elapsed'],'guards',len(ev('guard')),'samplers',len(ev('sampler')),'samples',len(ev('monitor')))
folder=data/'profiles'/str(session._PROFILE_ID)
tasks=json.loads((folder/'l2-diagnostics.json').read_text())['tasks']
print('diagnostics',[(r['status'],r.get('queue_seconds'),r['failure']) for r in tasks])
assert tasks[0]['task_id']==ev('result')[0]['terminal']['task_id']
answers=[r['answer'] for r in ev('reply')+ev('delivery')+ev('speech')]
with session.JSONContinuityStore(data,session._PROFILE_ID) as store:
    counts=[]
    for item in store.list_sessions():
        target,entries=store.open_session(item.conversation_id,with_entries=True)
        assert not recover_findings(store,target,uuid4())
        counts.append(len(entries))
        for entry in entries:
            if entry.role=='assistant':answers.remove(entry.text)
    assert not answers
    assert sorted(counts)==sorted(r['entries'] for r in ev('reopen'))
    print('reopened',len(counts),sorted(counts),sum(counts),'all emitted answers matched, no pending findings')
segments=list((folder/'summaries').glob('*.segments.json'))
for file in segments:
    doc=json.loads(file.read_text())
    for part in doc['segments']:
        turns=json.loads((folder/'sessions'/(doc['session_id']+'.json')).read_text())['turns']
        assert part['covered_turn_ids']==list(dict.fromkeys(r['turn_id'] for r in turns))[part['start']:part['end']]
        print(doc['kind'],len(part['covered_turn_ids']),'IDs match, source revision',part['source_revision'])
