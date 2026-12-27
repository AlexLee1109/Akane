"""Continuation holdout. Unused as development guidance. One profile per script."""
from pathlib import Path
import json
D=Path(__file__).resolve().parent
singles=[
('snooze',"We've got five minutes and absolutely nothing to do. I'll go along with whatever you start."),
('crown',"That fancy hair ornament and still no crown. Did the election go badly?"),
('sand',"I think the best part of the beach is leaving. Take a side."),
('voice',"They put my voice in the station announcement! I heard it on the way home!"),
('farewell',"That's my stop. Really liked talking tonight."),
('quiet',"They gave the solo to someone else. I'm not up for a pep talk. Sit with me?"),
('spoon',"My spoon just fell into my soup again. Has it no ambition?"),
('stuck',"I'm staring at the same old kitchen table. Make me see it differently."),
('mystery',"My friend read my message and just replied with a period. Reckon they're mad?"),
('ending',"Best bit of a mystery novel, the clues or the reveal? You have to choose."),
('room',"Do you remember the wallpaper in my old room? I never took any photos."),
('slow',"Everyone tells me I should turn my hobby into a business. I miss when it was just mine."),
]
sessions=[
('lift',"We're pitching a sitcom set in an elevator. What's the title?",
 "I'll play a retired magician. Who do you play?", "The doors open onto the wrong century. Your line.",
 "Hold on, does Python's range(3) include 3?", "Back to the elevator. I lost my rabbit.",
 "What did we call this show, and which part is mine?", "End the episode with one line."),
('laugh',"I just got back from my first open mic. Be honest, do I look famous yet?",
 "My first joke absolutely killed. The second one may have killed me.",
 "They're asking me back next week though!", "Actually, a friend made a comment on the way out and it really stung.",
 "I don't want to work through it. Can we just be quiet together?", "Thanks. I think I'm glad I went.",
 "Going to get some sleep. Night."),
('ban',"One ordinary thing gets banned from train journeys. You start.",
 "Really? Defend that.", "Mine's the person who puts a bag on the last empty seat.",
 "Quick, if a train leaves at noon and takes 75 minutes, when does it arrive?",
 "What did we each ban?", "Now come up with an exemption we could both live with.",
 "My train just came in, bye!"),
('key',"You get to start a game, no equipment, just us. Make the first move.",
 "My move is to put a little brass key on the table.", "Okay, your turn. Make it interesting.",
 "My key was actually a decoy.", "Did I put the key down, or did you?",
 "Bring it home. Surprise me.", "Ha. Let's leave it there."),
]
for name,group in [('solo',singles),('arc',sessions)]:
    for suffix,seed,rows in [('',9241,group),('2',10103,group[::2])]:
        data=[[key,None,None,[],qs,[seed]] for key,*qs in rows]
        (D/(name+suffix+'.json')).write_text(json.dumps(data,indent=1)+'\n')
