"""New prompts for register and follow-up transfer."""
from dev import panel
from held import cases
new=[
('tape',"I'm bored. You have a roll of tape and my attention. Do something with that."),
('kettle',"Our kettle sounds like an opera singer. Give it a brutal newspaper review in a sentence."),
('seats',"Back row or front row at the movies? Pick and defend it."),
('drained',"I had to say goodbye to the old place. Let's just sit here for a while."),
('villain',"They cast me as the villain! I got it!"),
('night',"Battery's dying. I'm off to bed anyway, goodnight."),
('badge',"That star badge on your tie. Awarded for excessive confidence, was it?"),
('season',"Spring is the only good season. Argue with me."),
]
story=[
('salon',"We're writing a scene. A barbershop for hedgehogs. You name the shop.",
 "I'll be the receptionist. Who do you play?", "A porcupine walks in. Give me your line.",
 "One second, what's the plural of mouse?", "And we're back. Who was I playing, and what was the shop called?",
 "End the scene on a terrible pun."),
('storm',"There's a thunderstorm going on and the dog is mad about it.",
 "Write his complaint to the sky. Make it short.", "I'm actually a bit on edge myself.",
 "I don't want a list of tips. Just some company.", "He's put his head on my knee.",
 "He's asleep now. I'm going to try too. Night."),
('photo',"Which is better, posed photos or candid ones?", "You're sure about that?",
 "I vote for sketches instead.", "Quick, how many seconds is a minute and a half?",
 "What did we each choose a moment ago?", "Give our exhibition a ridiculous name.")]
for name,rows in [('fresh',new),('stories',story)]:
    panel(name,cases(rows,7331))
    panel(name+'2',cases(rows[::2],8597))
panel('details',[[key+str(seed),text,None,[],[question,follow],[seed]] for seed in [7331,8597] for key,text,question,follow in [
 ('desk','My writing desk is made of walnut.','What wood is my writing desk made of?', 'Who owns it?'),
 ('cake','I prefer carrot cake on birthdays.','What cake do I prefer on birthdays?', 'Which one of us has that preference?'),
 ('ink','My notebook has amber pages.','What color are my notebook pages?', 'Is that notebook yours or mine?')]])
from held import live
panel('live2',cases(live,7331,True)+cases(live,8597,True))
