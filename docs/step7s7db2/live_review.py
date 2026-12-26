from review import *
cases='cafe mail jury duo seat talk duel busker'.split()

def blind(arm):
    rng=random.Random('live-'+arm)
    names=(['mail2','cafe2','duel2','seat2'] if 'confirmation' in sys.argv else cases.copy())
    rng.shuffle(names)
    for name in names:
        yield name, rng.randrange(2)

if __name__=='__main__':
    a=sys.argv[1]
    for name,flip in blind(a):
        if len(sys.argv)>2 and 'confirmation' not in sys.argv and name not in sys.argv[2:]:continue
        ref,candidate=[read(arm,name) for arm in ('base',a)]
        print(name)
        for q,x,z in zip(json.load((D/(name+'.json')).open())[0][4],ref,candidate,strict=True):
            print('>',q)
            pair=[x['answer'],z['answer']]
            print(' | '.join(pair[::(-1 if flip else 1)]) if pair[0]!=pair[1] else '='+pair[0])
