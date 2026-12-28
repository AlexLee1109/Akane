from audit import turns
from statistics import median
for batch in ('localgate','owners','recall'):
    a,b=turns('../step7s7e/production-'+batch),turns('final-'+batch)
    for (n,f,r),(m,g,s) in zip(a,b,strict=True):
        assert n==m and r['index']==s['index'] and r['seed']==s['seed']
    print(batch,len(a),'equal inputs, routes, answers',sum(f==g for (_,f,_),(_,g,_) in zip(a,b)),
          *[sum(r[key]==s[key] for (_,_,r),(_,_,s) in zip(a,b)) for key in ('route','answer')])
    for label,rows in [('E',a),('F',b)]:
        print(label,'delegations',sum(r['route']=='D' for _,_,r in rows),
              'local first/complete',*[round(median(r[field] for _,_,r in rows if r['route']=='R'),3) for field in ('first','seconds')])
