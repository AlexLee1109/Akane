"""Display paired exchanges compactly. Review full answers in live_review before scoring."""
from live_review import blind, read, D
import sys,json
if __name__=='__main__':
    a = sys.argv[1]
    for name,flip in blind(a):
        if len(sys.argv)>2 and 'confirmation' not in sys.argv and name not in sys.argv[2:]:
            continue
        ref,trial=[read(arm,name) for arm in ('base',a)]
        print(name)
        for x,y in zip(ref,trial,strict=True):
            pair=[t['answer'].replace('\n',' ') for t in (x,y)]
            print(' | '.join((s if len(s)<=130 else s[:85]+'…'+s[-40:]) for s in pair[::(-1 if flip else 1)]))
