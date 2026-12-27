"""Mask whole scripts, require matching inputs and saved ratings before revealing labels."""
import json,random,sys
from statistics import mean
from read import D,events

panels=['singles','sessions','singles2','sessions2']
def turns(arm,panel):
    if arm=='base' and panel.startswith(('solo','arc')):
        arm='reference'
    out={}
    for row in events(arm+'-'+panel):
        if row['event']=='case':
            key=row['name']
            questions=row['questions']
            out[key]=[]
        if row['event']=='turn':
            assert row['category']==key
            out[key].append((questions[row['index']],row['answer']))
    return out

def pairs(arm,panel):
    labels=['base',arm]
    rows={label:turns(label,panel) for label in labels}
    keys=list(rows[arm])
    assert keys==list(rows['base'])
    randomizer=random.Random('e-anon-'+panel)
    randomizer.shuffle(keys)
    for key in keys:
        randomizer.shuffle(labels)
        yield key,[(label,rows[label][key]) for label in labels]

def axes(key,panel):
    fields='natural character personality spontaneous social calibration spoken'.split()
    if panel.startswith(('sessions','stories','arc')):
        return fields+['initiative','continuity']
    for field, cases in {'humor':['receipt','tease','kettle','badge','crown','spoon'],'opinion':['side','rule','seats','season','sand','ending'],'initiative':['boring','smell','tape','snooze','stuck']}.items():
        if key in cases:
            return fields+[field]
    return fields

def score(arm,panel):
    marks={}
    for line in (D/(panel+'.marks')).read_text().splitlines():
        key,*ratings=line.split()
        marks[key]=ratings
    groups={'base':{},arm:{}}
    for key,ordered in pairs(arm,panel):
        for (name,_),digits in zip(ordered,marks[key],strict=True):
            groups[name][key]=dict(zip(axes(key,panel),map(int,digits),strict=True))
    result={}
    differences=[]
    for label,group in groups.items():
        means={k:mean(v.values()) for k,v in group.items()}
        fields={f:[v[f] for v in group.values() if f in v] for f in dict.fromkeys(f for v in group.values() for f in v)}
        result[label]=dict(mean=round(mean(means.values()),3),axes={f:[round(mean(v),3),len(v)] for f,v in fields.items()},
                           scripts=means)
    for key in groups[arm]:
        diff=result[arm]['scripts'][key]-result['base']['scripts'][key]
        differences.append((diff>0)-(diff<0))
    result['wins_ties_losses']=[differences.count(i) for i in [1,0,-1]]
    return result
if __name__=='__main__':
    _,arm,mode,*names=sys.argv
    for panel in names or panels:
        if mode=='reveal':
            print(panel,score(arm,panel))
            continue
        print(panel)
        for key,ordered in pairs(arm,panel):
            print(key,len(axes(key,panel)))
            for i,(_,rows) in enumerate(ordered): print('AB'[i],' | '.join(q+' → '+a for q,a in rows))
