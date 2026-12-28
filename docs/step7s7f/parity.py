from audit import turns
for a,b in [('scope-after','final-after'),('narrow-collision','final-collision')]:
    trial,final=turns(a),turns(b)
    for (k,f,r),(key,g,s) in zip(trial,final,strict=True):
        assert (k,f,r['seed'],r['route'],r['answer'])==(key,g,s['seed'],s['route'],s['answer'])
    print(a,b,len(trial),'same first frame, seed, route and answer')
