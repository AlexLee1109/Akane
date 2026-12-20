"""7S8G. Run in a private Git export. No model, personal store or network."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from random import Random
from resource import getrusage, RUSAGE_SELF
from statistics import median
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter
from unittest.mock import patch
from uuid import UUID

from app.ai.memory import context, memory, retrieval
from app.ai.memory.files import _publish
from scripts import evaluate_step7s5b as b
from scripts import evaluate_step7s5d as d

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)
PROFILE = UUID(int=314)
TARGET = UUID(int=315)
ANCHORS = (
    'The Marigold observatory roof is copper.',
    'My sketchbook cover is moss green.',
    'Navy blue instead.',
    'The Marigold theater roof is slate.',
    'The Marigold observatory opens in March.',
    'Mira Chen prefers jasmine tea.',
    'Mina Chen prefers black coffee.',
    'Kaito chose the Orion sensor for the kiln.',
    'Kaito chose the Orion lens for the camera.',
    'My Glade delivery code is maple.',
    'My Glade delivery code is maple.',
    'The retired kayak was called Otter.',
    'The Quill archive keeps reports for nine years.',
    'For drinks I prefer chilled sparkling water.',
    'My Juniper workshop seats fourteen.',
    'My Juniper studio seats thirty.',
)
# Expected indices refer to individual quotes. Exact duplicates share one primary.
CASES = (
    ('old','What covers the Marigold observatory roof?',(0,)),
    ('sibling','Which material covers the Marigold theater roof?',(3,)),
    ('conflict','What color is my sketchbook cover now?',(2,)),
    ('person','What does Mira Chen prefer to drink?',(5,)),
    ('similar','What does Mina Chen prefer?',(6,)),
    ('topic','Which Orion sensor did Kaito choose for the kiln?',(7,)),
    ('dup','What is my Glade delivery code?',(10,)),
    ('negative','How many wheels does a tricycle have?',()),
    ('none','Hello, thanks!',()),
    ('absent','What day is my dentist appointment?',()),
    ('indirect','What is the retention policy for Quill reports?',(12,)),
    ('paraphrase','Which cold fizzy beverage do I enjoy?',(13,)),
    ('project','What is the Juniper workshop seating capacity?',(14,)),
    ('ambiguous','What is the limit?',()),
    ('two','Compare the Juniper workshop and Juniper studio seats.',(14,15)),
    ('held','When does the Marigold observatory open?',(4,)),
)


def noise(i, rng):
    person = rng.choice('Naomi Luca Suki Zara Hugo Noel Inez Vik'.split())
    project = rng.choice('Rosemary Sable Violet Opal Cedar Birch Foxglove Rose Amber Grove'.split())
    item = rng.choice('garden kitchen gallery classroom museum cafe bakery loft library hall'.split())
    detail = rng.choice('quartz walnut linen velvet birch ivory ochre lilac pearl clay'.split())
    return rng.choice((
        f'{person} reserved {i%83+2} places in the {project} {item} for meeting {i}.',
        f'I chose {detail} for the {project} {item} panels on order {i}.',
        f'{person} filed report {i} about the {item} delivery with {project}.',
        f'The {project} {item} opens at {i%8+8} on route {i}.',
        f'{person} prefers the {detail} cover for the {project} edition {i}.',
        f'We planned {i%51+5} seats for {project} event {i} in the {item}.',
    ))


def seed(root, n):
    rng = Random(701)
    with b.JSONContinuityStore(root, PROFILE, clock=lambda:NOW) as store:
        store.create_session(TARGET)
        # Bulk construction only. Use the production codecs, validation and publication.
        b.JSONMemoryStore(store)
        records = []
        with store._locked():
            for j in range(0,n,2000):
                sid = UUID(int=900000+j)
                data = store._new_session(sid)
                for i in range(j,min(j+2000,n)):
                    turn = UUID(int=100000+i)
                    when = NOW+timedelta(seconds=i)
                    text = ANCHORS[i] if i<len(ANCHORS) else noise(i,rng)
                    for role,value in (('user',text),('assistant',f'Noted item {i}.')):
                        row = store._record(b.HistoryEntry(turn,role,value),sid,when)
                        data['turns'].append(row)
                    user = store._decode_entry(data['turns'][-2],sid)
                    source = memory.MemorySource(sid,NOW,turn,when,0,len(text),user.source)
                    approval = b.MemoryApproval(PROFILE, UUID(int=200000+i), 'supersede' if i==2 else 'admit',when,True)
                    records.append(memory.MemoryRecord(approval.memory_id,PROFILE,text,source,when,approval,
                        supersedes=records[1].memory_id if i==2 else None,
                        details=memory.MemoryDetails('episode',framing='planned') if i>=16 and i%9==0 else None))
                data.update(revision=len(data['turns'])//2,updated_at=data['turns'][-1]['timestamp'])
                store._validate(data,sid)
                _publish(store._sessions_dir,str(sid)+'.json',data,None)
            records[1] = replace(records[1],status='superseded',superseded_by=records[2].memory_id)
            data,_ = memory._load(store)
            data['revision'] = n-1
            memory._save(store,data,tuple(records))
        # Exercise real delivered receipts and multiple sibling origins, not just a flat quote list.
        for i in range(4):
            session = store.create_session(UUID(int=500+i))
            for j in range(5):
                d.publish(store,session,f'Compare parcel {i} route {j} costs.',f'Transit costs {i*10+j} dollars.')


def quant(values):
    return [round(x,3) for x in (median(values),sorted(values)[ceil(.95*len(values))-1],max(values))]


def measure(root,n):
    stats = Counter()
    start = perf_counter
    def timer(action, name):
        def timed(*args,**kwargs):
            t = start()
            try:
                return action(*args,**kwargs)
            finally:
                stats[name] += 1000*(start()-t)
                stats[name+'_calls'] += 1
        return timed
    with b.JSONContinuityStore(root, PROFILE, clock=lambda:NOW+timedelta(days=1)) as store:
        original = store._locked
        acquired = Event()
        @contextmanager
        def locked(*args,**kwargs):
            with original(*args,**kwargs):
                began = start()
                acquired.set()
                yield
                stats['lock'] += (start()-began)*1000
        a = context.ContextAssembler(store)
        target = store.get_session(TARGET)
        token = b.TurnCancellationOwner().begin(UUID(int=78))
        results, observations = [], []
        def select(q):
            return a.assemble(target,use_summary=True,memory_ids=(),max_recent_turns=8,cancellation=token,
                              automatic=True,segment_mode=True,automatic_memory_exclusions=(),memory_query=q)
        with (patch.object(store,'_locked',locked),
              patch.object(store,'_load',timer(store._load,'archive')),
              patch.object(context,'historical_evidence',timer(context.historical_evidence,'history')),
              patch.object(context,'relevant_groups',timer(context.relevant_groups,'rank')),
              patch.object(memory.JSONMemoryStore,'_state',timer(memory.JSONMemoryStore._state,'sources')),
              patch.object(retrieval,'_encode',timer(retrieval._encode,'encode'))):
            for ix,(name,q,want) in enumerate((CASES[0],)+CASES*(2 if n<=1000 else 1)):
                stats.clear()
                began = start()
                assembly = select(q)
                stats['elapsed'] = (start()-began)*1000
                observations.append({k:round(v,3) for k,v in stats.items()})
                if 1 <= ix <= len(CASES):
                    got = [r.memory_id.int-200000 for r in assembly.memories]
                    assert all(r.source.role=='user' and r.source.turn_id.int==r.memory_id.int-100000
                               and r.status=='active' for r in assembly.memories)
                    assert not any(i==1 for i in got)
                    results.append(dict(case=name,expected=want,got=got,characters=sum(len(r.content) for r in assembly.memories),
                                        copies=len(got)-len({r.content for r in assembly.memories})))
            acquired.clear()
            delays = []
            def contend():
                assert acquired.wait(10)
                t = start()
                store.get_session(TARGET)
                delays.append((start()-t)*1000)
            reader = Thread(target=contend)
            reader.start()
            select(CASES[4][1])
            reader.join(30)
            assert delays
        warm = observations[1:]
        hits = sum(len(set(r['expected'])&set(r['got'])) for r in results)
        positives = [r for r in results if r['expected']]
        expected = sum(len(r['expected']) for r in positives)
        returned = sum(len(r['got']) for r in results)
        first = sum(bool(r['got']) and r['got'][0] in r['expected'] for r in positives)
        vectors = sum(len(bank._vectors) for bank in
                      (store._semantic_recall,store._analysis_recall,store._exchange_recall))
        return dict(records=n, files=sum(1 for p in root.rglob('*') if p.is_file()),
                    bytes=sum(p.stat().st_size for p in root.rglob('*') if p.is_file()),
                    encoder=bool(retrieval._encoder()),vectors=vectors,
                    rss_high_mib=round(getrusage(RUSAGE_SELF).ru_maxrss/2**20,2),
                    cold=observations[0],warm={k:quant([r.get(k,0) for r in warm])
                    for k in ('elapsed','lock','rank','history','archive','sources','archive_calls','encode_calls')},
                    contention_ms=round(delays[0],3),hits=hits,expected=expected,returned=returned,
                    first=first,positive_queries=len(positives),negatives_injected=sum(
                        bool(r['got']) for r in results if not r['expected']),results=results,samples=warm)


if __name__=='__main__':
    if not __debug__ or Path('.git').exists() or len(sys.argv)!=3:
        raise SystemExit('Use a private export and arguments seed|measure SIZE')
    mode,count = sys.argv[1],int(sys.argv[2])
    root = Path.cwd().parent/('synthetic-'+str(count))
    if mode=='seed':
        root.mkdir(mode=0o700)
        seed(root,count)
    elif mode=='measure':
        print(json.dumps(measure(root,count),separators=(',',':')))
    else:
        raise SystemExit('Unknown operation')
