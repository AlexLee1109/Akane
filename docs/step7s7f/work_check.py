"""Final Qwen checks against prior native and controlled Gemma observations."""
from audit import load
from review_runs import samples
def only(rows,event):
    result,=[r for r in rows if r['event']==event]
    return result
for name,seed in [('final-qcode_617',617),('final-qclock_7901',7901)]:
    rows=load(name)
    assert all(r['seed']==seed for r in rows if r['event']=='sampler')
    assert only(rows,'work')['seed']==seed and only(rows,'authorized')['exact']
    job=only(rows,'terminal')
    assert job['lease']=='protected' and job['status']=='COMPLETED'
    delivery=only(rows,'delivery')
    assert delivery['status']=='consumed' and rows[-1]['reopened']==5 and not rows[-1]['pending']
    finding=only(rows,'finding')['answer']
    if seed==617:
        assert finding==only(load('../step7s7e/production-qcode_617'),'finding')['answer']
        assert delivery['answer']==next(d for k,n,f,d,r,t in samples('layout-replaylayout') if n==617 and 'code' in k)
    print(name,'execution',job['terminal']['execution_seconds'],'to delivery',round(delivery['t']-job['t'],4))
    print(finding,delivery['answer'],[r['answer'] for r in rows if r['event']=='reply'][-1],sep='\n')
