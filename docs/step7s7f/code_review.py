"""Check syntax and exact reviewed trees before running code. Use python -I -B."""
from pathlib import Path
import ast,json,sys
D=Path(__file__).resolve().parent
expected={
'push':'''def push(x, bag=None):
    if bag is None:
        bag = []
    bag.append(x)
    return len(bag)''',
'first_even':'''def first_even(xs):
    for num in xs:
        if num % 2 == 0:
            return num
    return None''',
'drop_first':'''def drop_first(xs):
    return xs[1:]''',
'count_zero':'''def count_zero(xs):
    count = 0
    for x in xs:
        if x == 0:
            count += 1
    return count'''}
def review(answer):
    if 'def ' not in answer: return 'missing'
    tail='def '+answer.partition('def ')[2]
    name=tail[4:].partition('(')[0]
    code=[tail.splitlines()[0]]
    for line in tail.splitlines()[1:]:
        if line and not line[0].isspace(): break
        code.append(line)
    try: tree=ast.parse('\n'.join(code))
    except SyntaxError:return 'syntax failure'
    if name not in expected:return 'needs review'
    allowed=[expected[name]]
    if name=='drop_first':
        allowed.append('''def drop_first(xs):
    if not xs:
        return []
    return xs[1:]''')
    if not any(ast.dump(tree)==ast.dump(ast.parse(c)) for c in allowed):return 'needs review'
    scope={'__builtins__':{'len':len}}
    exec(compile(tree,'<compared AST>','exec'),scope)
    f=scope[name]
    if name=='push':
        v=[]
        assert f(4)==f(9)==f(8,None)==1 and f(3,v)==1 and v==[3] and f(9,v)==2 and v==[3,9]
    if name=='first_even':
        assert f([]) is f([3,5]) is None and f([3,5,8,4])==8 and f([0,2])==0 and f([-4,0])==-4
    if name=='drop_first':
        v=[0,2,3]
        assert f(v)==[2,3] and v==[0,2,3] and f([])==[]
    if name=='count_zero':
        assert f([])==f([3])==0 and f([0,3,0])==2 and f([0,0,0])==3
    return name+' passed'
for name in sys.argv[1:]:
    rows=list(map(json.loads,(D/(name+'.jsonl')).open()))
    for r in rows:
        if r['event']=='replay':key=r['source']+'-'+str(r['seed'])
        if r['event']=='frame':frame=r
        if r['event']=='delivery' and ('def ' in r['answer'] or ('-replay' in name and key.startswith(('p1','copy','count','production-qcode','block-qloop')))):
            print(name,key if '-replay' in name else r.get('key'),review(r['answer']),frame['positions'] if '-replay' in name else '')
