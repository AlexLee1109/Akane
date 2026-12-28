"""New after development. Fresh topic, technical detour, intent change, ending."""
from pathlib import Path
import json
scripts={
    'pencil':[
        "I draw portraits of lost gloves for a living. What completely useless service do you provide next door?",
        "I'm calling my place The Other Hand. Name yours.",
        "A detective brings us a left mitten. Give me the first clue.",
        "Tiny detour. If cards = [7,3,9], what's cards[-2] in Python?",
        "Back to the case. Tell me our two business names and who runs each.",
        "Right, the mitten is actually the detective in disguise. Your line.",
        "We need one truly terrible pun for the window.",
        "Out of character. Did I actually tell you that I work as an artist?"],
    'cake':[
        "I think the icing is the least interesting part of a birthday cake. Where do you stand?",
        "I'll defend the corner slice against all comers. Try me.",
        "Pick a flavor for my fictional birthday and tell me why you picked it.",
        "Break for arithmetic. What's 30 percent of 90?",
        "On my real birthday yesterday the only call I got was a wrong number.",
        "Not looking for a bright side.",
        "Okay, tell me again which flavor you picked for the imaginary one?",
        "That'll do. Thanks for staying a while."],
    'ticket':[
        "Found an old ticket in my coat from the last concert I went to with Dad.",
        "He'd hum loudly through the slow bits. I used to find it mortifying.",
        "Give him a ridiculous stage name.",
        "Quick aside, what is 5 squared minus 1?",
        "Looking at it now, I really miss the humming.",
        "I'm talking about our falling out. He's still here.",
        "No questions for a bit.",
        "We didn't ever go to a concert together, you and I, right?"],
    'captain':[
        "We're doing a five-minute play about a ferry that won't get wet. You open.",
        "I'm the captain, called Jo. Pick a role and a name that isn't mine.",
        "I wave a hair dryer over the harbor. Give me your response.",
        "Pause. What is the plural of goose?",
        "Back to our play. Who am I and what did I just do?",
        "No narrator, just your character's next line.",
        "Who's playing whom? Tell me both names.",
        "Curtain. You get one word for the reviews."]}
rows=[[key+str(seed),None,None,[],q,[seed]] for seed in (9341,10039) for key,q in scripts.items()]
Path(__file__).with_name('held.json').write_text(json.dumps(rows,indent=1,ensure_ascii=False)+'\n')
