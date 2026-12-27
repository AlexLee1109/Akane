"""Compare routes and complete rendered frames, excluding only volatile wall times."""
from audit import load,turns
import sys
from statistics import median
def compare(name):
    panel=name.split('-',1)[1]
    prior=turns('E-'+panel)
    current=turns(name)
    assert len(prior)==len(current)
    same=same_answer=0
    for (key,frame,reply),(label,trial,answer) in zip(prior,current):
        assert key==label and answer['seed']==reply['seed']
        same+=frame==trial
        same_answer+=reply['answer']==answer['answer']
        if panel=='collision':
            if key.startswith(('same','remember','recall','noise')):
                assert frame==trial and answer['answer']==reply['answer']
            if key.startswith(('room','museum','proof','loop')):
                assert '$176' in frame and '$176' not in trial and answer['route']=='D'
        if panel=='after':
            assert answer['route']=='R'
            if key.startswith(('named','other')):
                assert frame==trial and answer['answer']==reply['answer']
            else:
                assert frame!=trial
            if key.startswith('room'):
                assert '15:25' in answer['answer'] and 'charter' not in answer['answer']
    print(name,len(current),'same frame',same,'same speech',same_answer)
    for arm,values in [('E',prior),('trial',current)]:
        print(arm,'positions',sum(x['frames'][0]['input'] for k,f,x in values),'D',sum(x['route']=='D' for k,f,x in values),
              'median first, complete',*[round(median(x[field] for k,f,x in values),3) for field in ['first','seconds']])
if __name__=='__main__':
    for name in sys.argv[1:]: compare(name)
