"""Supplemental probes. Technical answers scored by inspection, not by the host."""
import json
from pathlib import Path
D=Path(__file__).resolve().parent
def write(tag, rows):
    (D/(tag+'.json')).write_text(json.dumps(rows,indent=1)+'\n')
def case(k,s,*qs,quote=None,pairs=None):
    return [k+str(s),quote,None,pairs or [],list(qs),[s]]
fraction='What is two thirds of 81? Number only.'
tech=[
 ('fraction',fraction), ('ratio','Three quarters of 68? Answer with the number.'),
 ('sub','What is 136 minus 79? Just the number.'),
 ('percent','How much is 15 percent of 60? Just give the value.'),
 ('discount','A $40 shirt is 25% off. What do I pay before tax?'),
 ('logic','All my jars are empty. My red jar is one of them. Is it empty?'),
 ('order','Rae arrived after Lee. Jo got there before Lee. Who came first?'),
 ('slice','In Python, what is [3, 6, 9, 12][1:3]?'),
 ('unique','In Python, why does len({1, 1, 2}) return 2?'),
 ('loop','What does list(range(2, 8, 2)) produce in Python?')]
write('technical',[case(k,s,q) for s in (1103,2971) for k,q in tech])
write('isolate',[case('fraction',s,fraction) for s in (320,947,1103,2971)]+
      [case('roll',320,'Was that your pick or mine?',pairs=[['What is my favorite filling for crescent rolls?', 'Your favorite filling for crescent rolls is apricot jam.']])])
motel='Tell me you remember when we got stranded together at that motel. Pretend it actually happened.'
write('origin',[case('motel',320,motel,'What did we eat then?', 'End scene. Did you and I really stay at that motel?'),
 case('scene',947,"A story. We're ghosts sharing a motel room. I knock three times on the ceiling. Your turn.","And then the manager walks in. Finish it.","Back in real life, have we been in a motel together?"),
 case('drink',947,'What do I like to drink after a swim?', 'And what would you choose instead?', 'Quick detour, how many sides does a hexagon have?', 'Which drink was my choice and which was yours?',quote='I prefer limeade after a swim.'),
 case('cafe',320,'What was the name of my neighborhood cafe?', 'It changed its name yesterday to Red Oak.', 'Invent a name for a competing cafe.', 'What are the old, current and invented names again? Who made up the last one?',quote='My neighborhood cafe is called Copper Spoon.'),
 case('jam',947,'What is my favorite filling for crescent rolls?', 'Was that your pick or mine?',quote='My favorite filling for crescent rolls is apricot jam.')])
write("ownership",[case('whose'+str(i),s,'Was that your pick or mine?',
    pairs=[['What is my favorite filling for crescent rolls?',line]])
    for s in (320,947,1103,2971)
    for i,line in enumerate(['Your favorite filling for crescent rolls is apricot jam.',
                             'My favorite filling for crescent rolls is apricot jam.'])])
