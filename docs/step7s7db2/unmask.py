from review import *
a=sys.argv[1]
order={k:swap for k,swap,_ in panel(a)}
base={}
trial={}
for line in (D/f'{a}-pairs.txt').read_text().splitlines():
    k,x,y=line.split()
    base[k],trial[k]=[x,y][::(-1 if order[k] else 1)]
for arm,m in [('base',base),(a,trial)]:
    print(arm,scores(m)['947'])
    (D/f'{arm}-scores.json').write_text(json.dumps(m,indent=1)+'\n')
