"""Unmask after recording a whole-script judgment. Emit review-compatible files."""
from pathlib import Path
import json,sys
from compare import D,pairs
panel=sys.argv[1]
assert panel in ('play1','play2')
review=(D/(panel+'.review')).read_text()
choice=review.split()[0]
assert choice in ['X','Y','=']
order=json.loads((D/'order.json').read_text())[panel]
for label,arm in order.items():
    path=D/f'{label}-{panel}.jsonl'
    target=D/f'{arm}-{panel}.jsonl'
    if path.exists():
        assert not target.exists()
        path.rename(target)
[(key,swap,pair)]=pairs('echo',panel)
verdict='=' if choice=='=' else ('A' if (order[choice]=='echo')==swap else 'B')
(D/f'echo-{panel}.marks').write_text(f'{key} {verdict} See {panel}.review\n')
print(order)
