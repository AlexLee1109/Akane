"""Reviewed counts are separate from the machine-checked source and transport."""
from statistics import mean,median
from audit import audit
from read import D
labels=['fare_617','shift_1291','boxes_617','logs_1291','code_617','logic_1291','tie_617']
def workers():
    result={}
    for arm in ('base','team','proof'):
        records=[]
        for i,label in enumerate(labels):
            name=('check' if i<2 and arm=='team' else arm)+'-q'+label
            if not (D/(name+'.jsonl')).exists():continue
            r=audit(name)
            print(name, r['status'],r['input'],r['budget']['boundary'],r['budget']['private'],r['budget']['final'],
                  *[round(r[k],2) for k in ('execution','total','load')])
            records.append(r)
        if not records: continue
        result[arm]=dict(n=len(records),private=sum(r['budget']['private'] for r in records),
                         finding=sum(r['budget']['final'] for r in records),
                         sampled_boundary=sum(r['budget']['boundary']=='sampled' for r in records),
                         seconds=round(sum(r['execution'] for r in records),3),
                         median=round(median(r['execution'] for r in records),3),
                         median_total=round(median(r['total'] for r in records),3),
                         loaded=round(mean(r['load'] for r in records),3))
        print(arm,result[arm])
    return result
if __name__=='__main__': workers()
