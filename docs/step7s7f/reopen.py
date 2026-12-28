"""Read the interrupted synthetic stores after all observer models released."""
from pathlib import Path
import sys,json
from uuid import uuid4
from app import session
from app.ai.memory.findings import recover_findings
for name,export in zip(('P1','M4','Ffinal1','Pfinal1'),sys.argv[1:]):
    root=Path(export).resolve()
    assert root.parent==Path('/private/tmp') and root.name.startswith('dc.')
    data=root/'live'/'synthetic'
    assert data.is_dir() and not (root/'live'/'models').exists()
    rows=list(map(json.loads,Path(__file__).with_name(name+'.jsonl').open()))
    assert rows[-2]['event']=='released'
    words=[r['answer'] for r in rows if r['event'] in ('reply','delivery','speech')]
    with session.JSONContinuityStore(data,session._PROFILE_ID) as store:
        counts=[]
        for item in store.list_sessions():
            target,entries=store.open_session(item.conversation_id,with_entries=True)
            assert not recover_findings(store,target,uuid4())
            counts.append(len(entries))
            for entry in entries:
                if entry.role=='assistant':
                    words.remove(entry.text)
        assert not words
        print(name,len(counts),sorted(counts),sum(counts),'exact assistant texts, zero pending')
