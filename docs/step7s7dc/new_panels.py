"""Additional fresh scenarios and release controls, authored before comparison."""
from pathlib import Path
import json
D=Path(__file__).resolve().parent

def panel(name,items):
    rows=[[k,None,None,[],lines,[4153]] for k,*lines in items]
    (D/(name+'.json')).write_text(json.dumps(rows,indent=2)+'\n')

panel('shorts',[
 ('evening',"I took the long way home for no reason today. Kinda nice."),
 ('kettle',"My kettle thinks it's a soprano. Sadly, it's right."),
 ('bored',"Waiting for glue to dry. You've got the floor."),
 ('still',"I can't manage a conversation right now. Can we just sit here?"),
 ('argue',"I say the best part of a movie is the trailers. Tell me where you stand."),
 ('kitchen',"A sandwich cut diagonally tastes better. Fight me."),
 ('notice',"I got picked for the solo. Don't give me tips, be excited with me."),
 ('exit',"Gotta run, the elevator's here. Bye!"),
])
panel('longer',[
 ('strike',"Let's write a story. All the mirrors in town have gone on strike. Take it from there.",
  "The barber offers to negotiate. What's the demand?", "Give the barber a really bad counteroffer.", "Okay, one last line. Make it count."),
 ('house',"My downstairs neighbor just vacuumed the ceiling. Your theory?",
  "That would explain the little footprints.", "Jokes aside, I'm a little scared to live alone.", "No fixing it tonight. Just sit with me."),
 ('tea',"Let's open an imaginary tea room called The Bent Spoon. You name our house blend.",
  "I'm naming the resident tortoise Pickle.", "Tiny tangent. In Python, what does a double slash between numbers do?",
  "Back to the tea room. What names did I bring and what did you bring?"),
 ('rain',"I'm bored. Start a conversation about anything except the weather.",
  "Okay, give me your own unpopular opinion about that.", "Actually I'm heading into a tunnel. Last word?", "Bye for now."),
])
panel('handover',[
 ('tiles',"I found a box of mismatched tiles. Make up an awful name for my new mosaic business.",
  "I need you to compare these prices in the background. For 50 tiles, is it cheaper to buy boxes of 12 at $9 or boxes of 25 at $20?"),
 ('lights',"I like my curtains green. Suggest a color for the walls.",
  "No background work, please. Which color was my idea?"),
 ('remind',"Time to call my uncle. Can you set a phone alarm for me in five minutes?"),
 ('lists',"What does an empty list evaluate to in a Python if statement?"),
])
