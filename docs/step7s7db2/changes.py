"""Classify causal effects of post-distribution stopping without semantic rules."""
from review import *

def changes(batch):
    old,new=(read(a,batch) for a in ('base','majority'))
    result={'unchanged':0,'earlier':[],'changed_context':[]}
    for x,y in zip(old,new,strict=True):
        key=x['key']+'_'+str(x['index'])
        assert (x['key'],x['index'])==(y['key'],y['index'])
        xf,yf=x['frames'][0],y['frames'][0]
        if xf['sha']!=yf['sha']:
            result['changed_context'].append(key)
        elif x['answer']!=y['answer']:
            assert x['answer'].startswith(y['answer']) and y['answer'].strip(),key
            assert y['route']==x['route']=='R' and yf['stop']=='stop'
            result['earlier'].append(key)
        else:
            assert x['route']==y['route']
            result['unchanged']+=1
    return result

if __name__=='__main__':
    for batch in sys.argv[1:]:
        print(batch,changes(batch))
        for x,y in zip(read('base',batch),read('majority',batch)):
            if x['answer']!=y['answer']:
                print(y['key'],y['index'],y['answer'],'|',x['answer'][len(y['answer']):] if
                      x['answer'].startswith(y['answer']) else x['answer'])
