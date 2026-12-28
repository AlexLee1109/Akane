"""Before live conversation randomly assign arms within each trajectory."""
from pathlib import Path
import random,json
D=Path(__file__).resolve().parent
arms=['F','echo']
mapping={}
for panel in ('play1','play2'):
    random.SystemRandom().shuffle(arms)
    mapping[panel]=dict(zip(('X','Y'),arms))
with (D/'order.json').open('x') as out:
    json.dump(mapping,out)
    out.write('\n')
