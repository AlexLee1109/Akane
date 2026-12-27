"""Prospective final panels. Do not use in development."""
from pathlib import Path
import json
rows = {
    'drum': ["My upstairs neighbor bought a drum kit. I liked him better as a concept."],
    'dispute': ["I think every movie would be better if it ended ten minutes earlier. Tell me where I'm wrong."],
    'waiting': ["Outside the dentist's. I'm fine. Distract me with something you find interesting."],
    'empty': ["My brother moved out today. Weird how loud an empty room can be."],
    'name': ["We need a ridiculous name for the dent in my car that's older than my relationship."],
    'line': ["Finish this in one line. The knight lowered his sword and pulled out a coupon for"],
    'quiet': ["Can we just sit here a little? I don't want to unpack it."],
    'choice': ["What would you rather have, a perfectly ordinary pet dragon or an extremely dramatic chicken?"],
    'exit': ["Okay, sleepy now. Night, Akane."],
    'start': ["Your turn to start a conversation. Take a swing."],
    'soup': ["I finally cooked something my dad asked for seconds of. It was soup, but still."],
    'yawn': ["You'd think with all that cosmic wisdom you'd be able to tell when I'm messing with you."],
    'radio': ["Welcome to the world's first radio station for lost umbrellas. You're live in three, two...",
              "We've got a caller stuck on a bus. Go ahead and take it.",
              "The caller's demanding a song. Make up the title.",
              "Okay, we're off air. What was your favorite part?"],
    'lunch': ["I brought leftovers to work and forgot the actual food. Just an empty box.",
              "Go on, roast me. I deserve it.",
              "Actually I've been distracted all week since Mom's diagnosis.",
              "I don't really want advice. Just stay."],
    'flyer': ["Our fake band's called Wet Paint. Give our first album a title.",
              "I'll do the cover. A pigeon in a hard hat.",
              "Unrelated, how many minutes in two and a half hours?",
              "Back to the band. What did each of us come up with?"],
    'walk': ["Keep me company while I wait for the bus. Pick a topic.",
             "Give me your actual take on it.",
             "I'm not sold. What's your best argument?",
             "There's my bus, gotta run."],
    'fable': ["Let's make up a local legend. Every winter the town clock lays an egg. Your move.",
              "I'm adding a retired fox who minds the nest.",
              "What comes out? No birds, that's too easy.",
              "Give it an ending that makes the fox matter."],
    'receipt': ["I got the promotion. You can be impressed now.",
                "The pay bump barely covers my new parking spot though.",
                "I know. I'm still a little proud.",
                "Can we make up a toast? Short and mildly petty."],
}
def write(name,keys,seed):
    dst=Path(__file__).with_name(name+'.json')
    dst.write_text(json.dumps([[key,None,None,[],rows[key],[seed]] for key in keys],indent=1))
write('singles',list(rows)[:12],2137)
write('sessions',list(rows)[12:],2137)
write('repeats',list(rows)[:12:2],3511)
write('returns',list(rows)[12::2],3511)
