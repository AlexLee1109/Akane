"""Validate generated source against a reviewed function before executing that function."""
from read import events
import ast
expected='''def push(x, bag=None):
    if bag is None:
        bag = []
    bag.append(x)
    return len(bag)'''
def verify(answer):
    actual=answer[answer.index('def push'):]
    assert ast.dump(ast.parse(actual))==ast.dump(ast.parse(expected))
    namespace={'__builtins__':{'len':len}}
    exec(compile(actual,'<reviewed function>','exec'),namespace)
    push=namespace['push']
    given=[]
    assert push(4)==push(9)==1
    assert push(3,given)==1 and given==[3]
    assert push(8,given)==2 and given==[3,8]
    print('Exact delivered function passed fresh defaults and explicit empty and nonempty lists.')
if __name__=='__main__':
    for name in ('proof-qcode_617','block-replaybase','production-qcode_617'):
        print(name)
        verify(next(r['answer'] for r in events(name) if r['event']=='delivery' and 'def push' in r['answer']))
    loop='''def first_even(xs):
    for num in xs:
        if num % 2 == 0:
            return num
    return None'''
    before=next(r['answer'] for r in events('base-qloop_3181') if r['event']=='finding')
    after=next(r['answer'] for r in events('block-qloop_3181') if r['event']=='finding')
    assert before==after
    actual=next(r['answer'] for r in events('block-qloop_3181') if r['event']=='delivery').split('\nThe failure return')[0]
    assert ast.dump(ast.parse(actual))==ast.dump(ast.parse(loop))
    namespace={'__builtins__':{}}
    exec(compile(actual,'<reviewed loop>','exec'),namespace)
    first=namespace['first_even']
    assert first([]) is first([3,5]) is None
    assert first([3,5,8,4])==8 and first([0,2])==0 and first([-4,0])==-4
    print('Block loop passed empty, odd-only, multiple matches, zero and negative inputs.')
