"""Print the matched tables embedded in the handoff."""
from report import metrics, read, here, fidelity


def fmt(x):
    if isinstance(x,float):
        return f'{x:.3f}' if x<10 else f'{x:.2f}'
    if isinstance(x,list):
        return ' / '.join(fmt(v) for v in x) or '—'
    return str(x) if x is not None else '—'


def table(headers,rows):
    def line(values):
        print('| '+' | '.join(fmt(x) for x in values)+' |')
    line(headers.split(','))
    line(['---']*len(headers.split(',')))
    for r in rows:
        line(r)
    print()


def matched(role):
    cases={}
    for code in '0ABFL'+('X' if role=='G' else ''):
        name=role+code
        if (here/(name+'.jsonl')).exists() and read(name)[-1]['event']=='complete':
            cases[name],=metrics(read(name))
    print('### '+('Gemma' if role=='G' else 'Qwen')+' · matched single-owner observations\n')
    table('ID,Context,Batch / micro,K and V,Attention,State,Rotation,Metal / CPU compute',
        ([n,d['shape'][0],d['shape'][1:],d['kv'][0][0],d['attention'],d['state'],d['rotation'],d['compute']]
        for n,d in cases.items()))
    table('ID,Load s,Peak RSS / footprint,Entry margin,Pool decline,Reserve margin,OS min %,Pressure,Swap / pageouts,Close s,Pool +2 s',
        ([n,d['constructor'],d['peak'],d['margin'],d['decline'],d['reserve'],d['available'],d['pressure'],
          [d['swap'],d['pageout']],d['release'],d['recovery'][-1][1]] for n,d in cases.items()))
    labels=['short','boxes','warm'] if role=='G' else ['reason','reason_long','warm']
    def timing():
        for n,d in cases.items():
            s,l,w=[d['cases'][label] for label in labels]
            yield [n,[s['backend_pp'],l['backend_pp']],l['prefill'],[s['draw'],l['draw']],l['decode'],
                   l['total'],w['reuse'],w['draw'],w.get('delta'),fidelity(read(n),read(role+'0'))]
    table('ID,Prefill short / long,Long eval s,Draw short / long s,Long decode,Long total s,Warm reused,Warm draw s,Warm delta s,Top matches / mean / max drift',timing())


if __name__=='__main__':
    for role in ('G','Q'):
        matched(role)
