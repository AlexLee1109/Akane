"""Confirm production outcomes against independent candidate exports."""
from compare import compare,frames
from audit import check
from review import read

def verify():
    report={}
    live=read('production','localgate')
    for panel in ('gate','transfer'):
        other=read('current',panel)
        report[panel]=compare('current',panel,'production','localgate')
        report[panel]['equal_answers']=sum(v['answer']==w['answer'] for k in other for v,w in zip(other[k],live[k]))
        report[panel]['equal_routes']=sum(v['route']==w['route'] for k in other for v,w in zip(other[k],live[k]))
    report['local']=check('production','localgate')
    return report

if __name__=='__main__':print(verify())

def crossover():
    counts={}
    for panel,other in [('feedback','cross'),('cross','feedback')]:
        b=read('base',panel)
        c=read('production',other)
        eq=compare('base',panel,'production',other)
        assert eq['same']==eq['shared']==6 and list(b)==list(c)
        for key in b:
            assert b[key][0]['answer']==c[key][0]['answer']
            rendered=frames('base',panel)[key,0,0]['rendered']
            assert 'earlier_conversations' in rendered
            if key.startswith('albumrecall'):
                assert 'pigeon' not in rendered
        counts['base-'+panel+' vs production-'+other]=dict(equal_answers=len(b),equal_frames=eq['same'])
    return counts
