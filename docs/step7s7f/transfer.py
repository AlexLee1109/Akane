"""Lookup probes after fixing the development candidate. Exact targets include the named older task."""
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from scripts.evaluate_step7s5f import JSONContinuityStore,publish,prepare,TurnCancellationOwner
samples=[
 ('Please work this out in the background. Compare lunch menus for 23 campers.', 'Dinner is optional.',
  'Please work this out in the background. Explain the output of a nested Python loop.',False),
 ('Please analyze this in the background. Did Pine Ridge bookstore sales exceed costs?', 'Profit exceeded expenses.',
  'In the background, analyze whether Pine Ridge had a surplus.',True),
 ('Please check in the background. Compare 5 trucks with 9 vans.', 'The vans are cheaper.',
  'Please check in the background. Is 48 divisible by six?',False),
 ('Assess the mural background color.', 'Keep it blue.',
  'What was the background color?',True),
 ('Compare two background designs for the portrait.', 'Prefer blue.',
  'Which background design was better?',True),
 ('Check my sea kayak rental fee.', 'A deposit applies.',
  'Remind me about the kayak rental.',True),
 ('Please analyze this in the background. Which coffee supplier is cheaper?', 'Maple wins.',
  'Please analyze this in the background. Recheck the coffee supplier with a higher delivery charge.',True),
 ('Please analyze this in the background. Which coffee supplier is cheaper?', 'Maple wins.',
  'Please analyze this in the background. Recheck the coffee with a higher delivery charge.',True),
 ('Please work this out in the background. Which mittens are warmer?', 'Wool.',
  'Please work this out in the background. How do I draw an octagon?',False),
]
for old,result,new,want in samples:
    with TemporaryDirectory() as d,JSONContinuityStore(Path(d).resolve(),uuid4()) as store:
        setup=publish(store,store.create_session(),old,result)
        p=prepare(store,store.create_session(),new,TurnCancellationOwner().begin(uuid4())).context.l3_projection
        print('ok' if bool(p.analysis)==want else 'MISS',bool(p.analysis),want,new)
