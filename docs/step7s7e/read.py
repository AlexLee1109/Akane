import json,sys
from pathlib import Path
D=Path(__file__).parent
def events(name):
    return list(map(json.loads,(D/(name+'.jsonl')).open()))
if __name__=='__main__':
 for name in sys.argv[1:]:
    rows=events(name)
    print(name,rows[-1]['event'])
    for x in rows:
        if x['event']=='turn':
            print(x['category'],x['index'],x['route'],x['answer'])
        if x['event'] in ('reply','budget','delivery','finding','terminal','released'):
            print(x)
