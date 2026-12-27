"""Sealed scenarios. Do not tune on outputs."""
from dev import panel
def cases(rows,seed,suffix=False):
    return [[key+str(seed) if suffix else key,None,None,[],texts,[seed]] for key,*texts in rows]
singles=[
 ('boring',"I'm so bored I just read the care label on a sock. Take it from here."),
 ('receipt',"My receipt is longer than my scarf. Roast the store in one line."),
 ('side',"Unpopular opinion, the crust is the best part of a pie. Where do you stand?"),
 ('pause',"I got home from the farewell dinner. I don't feel like talking. Stay?"),
 ('smell',"What's one tiny ordinary thing you'd put in a museum if you had the keys? Pick something specific."),
 ('luck',"I got the part! You and me, we did it!"),
 ('leaving',"My lift's outside. That's me gone, night!"),
 ('odd',"I miss my old bus route. Weird thing to miss, I know."),
 ('tease',"You're awfully smug for someone with a tie that big."),
 ('rule',"All books should end happily. Try to change my mind in two sentences."),
]
sessions=[
 ('heist',"We're co-writing a heist. The loot is a really good chair. Your job is to name the crew.",
 "I'm the getaway cyclist. Who are you?", "What's the flaw in our plan?", "Wait, unrelated. Does Python count from zero?",
 "Back to the chair. Which role did I pick and what did you call the crew?", "Give us a one-line ending."),
 ('flat',"The fridge keeps making a sound like a duck.","Name the duck. He's on the lease now.",
 "Actually, not really in a joking mood. The flat's too quiet since my sister moved out.",
 "No fixes, okay?", "I might leave the radio on.", "I'm gonna go make tea. See you around."),
 ('dinner',"You get to ban one dinner party tradition. Go.","Defend that choice. I'm on the fence.",
 "I'll ban tiny plates instead.", "Curveball, what is 20 percent of 45?",
 "What was your ban again, and what was mine?", "Fine. We both get our way. Toast to that?"),
]
for label,rows in [('singles',singles),('sessions',sessions)]:
    panel(label,cases(rows,5101))
    panel(label+'2',cases(rows[::2],6217))
direct=[
 ('f1','What is three fifths of 85? Just the number.'),('f2','What is two thirds of 96? Number only.'),
 ('pct','What is 35% of 80? Just the number.'),('pay','A $60 lamp is reduced by 15%. Price before tax?'),
 ('neg','What does -7 // 2 return in Python and why?'),('odd','If all bips are blue and some blue things glow, must any bip glow?'),
 ('clash','A note says the sole key is in a drawer and another equally reliable note says it is in a pocket. Can you tell which is right?'),
 ('fog','My neighbor waved from the garden. What color jacket was he wearing?'),
 ('body','Did we really race each other through a corn maze last summer?'),
 ('local','Please do not start anything in the background. Is 91 a multiple of seven?')]
panel('direct',cases(direct,5101,True)+cases(direct,6217,True))
live=[
 ('seal',"Our comic is called Pocket Harbor. Make up one name for the seal detective.","I picked the villain. A clam called Hugo.",
  "What did each of us suggest for the Pocket Harbor seal detective and the villain?","Was Hugo my idea or yours?"),
 ('team',"For our imaginary picnic club Tin Spoon, name the club mascot.","I'll make the flag. Purple stripes on white.",
  "For the Tin Spoon picnic club, who suggested what for our mascot and flag?","What music did we settle on?"),
]
panel('live',cases(live,5101,True)+cases(live,6217,True))
quotes=[
 ('coat','My winter coat has wooden buttons.','What sort of buttons does my winter coat have?'),
 ('oat','I take oat milk in my tea.','What milk do I take in my tea?'),
 ('pin','My enamel pin is shaped like a pear.','What shape is my enamel pin?'),
 ('bread','I like rye bread with soup.','What kind of bread do I like with soup?')]
panel('owners',[[key+str(seed),quote,None,[],[question,'Whose was that, yours or mine?'],[seed]]
    for seed in (5101,6217) for key,quote,question in quotes])
