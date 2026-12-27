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
