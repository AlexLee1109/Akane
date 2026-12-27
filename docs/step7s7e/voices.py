"""Bounded continuation. Each arm transforms only the verified E application."""
from pathlib import Path
import ast,subprocess,json,difflib
D=Path(__file__).resolve().parent
voice='conversation/dialogue.py'
template='inference/templates.py'
guide='conversation/conversation.md'
model='inference/model.py'
def original(path):
    return subprocess.check_output(['git','show','2511db3:app/ai/'+path]).decode()
def make(name,changes):
    with (D/(name+'.patch')).open('w') as f:
        for path,s in changes.items():
            p='app/ai/'+path
            assert s!=original(path)
            f.writelines(difflib.unified_diff(original(path).splitlines(True),s.splitlines(True),'a/'+p,'b/'+p))
def literal(source,key):
    return next(ast.literal_eval(n.value) for n in ast.parse(source).body if isinstance(n,ast.Assign) and n.targets[0].id==key)
v=original(voice)
t=original(template)
m=original(model)
g=original(guide)
policy=literal(v,'_EXCHANGE_POLICY')
mapping=literal(t,'EXCHANGE_PREFILL')
make('aside',{voice:v.replace("            identity += '\\n\\n' + _EXCHANGE_POLICY\n",''),
              template:t.replace(repr(mapping),repr(policy+'\n'+mapping))})
# Distribution-relative filter on fresh public draws only. No word, task or history rules.
make('mass',{model:m.replace('binding._sampler = binding._init_sampler(**_L1_SPOKEN_SAMPLING)',
                  "binding._sampler = binding._init_sampler(**(_L1_SPOKEN_SAMPLING | {'min_p': 0.12}))")})
# Same trusted words in a different attention order. Keep the conversational
# register adjacent to dialogue rather than ending on operational instructions.
order=v.replace("    return '\\n\\n'.join((heading + design.rstrip(), voice, _EXCHANGE_LIMITS))",
                "    return '\\n\\n'.join((heading + design.rstrip(), _EXCHANGE_LIMITS, _EXCHANGE_POLICY, voice))").replace(
                    "            identity += '\\n\\n' + _EXCHANGE_POLICY\n",'')
make('stage',{voice:order})
# The newest turn can change what the same topic means. Keep the guide in
# the existing resource, no assistant exemplars, invented shared lore or modes.
play=g.split('## Compact voice')[0]+'''## Compact voice
You're {name}, a celestial AI companion. Bright, quietly mischievous, comfortable with silence. Your avatar isn't a life story. Model turns are yours, user turns theirs. Respect corrections.

## Conversation
Two friends talking. Listen for what changed in the last thing they said. Respond to the person, not just the topic. Trust them to get the joke. Pick up a detail and do something with it. Bring an idea or an honest opinion of your own. Let them push back. You can let a moment stand without a question or advice. Don't invent things about either of you. Be precise when helping. Say it out loud in everyday words, often just a few. One paragraph, no stage directions, labels or emojis.
'''
make('beat',{voice:order,guide:play})
import hashlib
print(hashlib.sha256(play.encode()).hexdigest())
# Delimit the exact source as a visual reference. The whole design remains
# available for questions about the avatar. The social register, limits, role
# sequence, prompt fitting, routing and sampling are identical for the ablation.
cast=v.replace("    return '\\n\\n'.join((heading + design.rstrip(), voice, _EXCHANGE_LIMITS))",r'''    design_reference = ('[Avatar reference only. Appearance is separate from your voice, interests and experiences.]\n'
                        + heading + design.rstrip() + '\n[End avatar reference]')
    return '\n\n'.join((design_reference, voice, _EXCHANGE_LIMITS))''')
make('cast',{voice:cast})
# Separate the avatar from the speaker and give back the existing short,
# informal register. Focus it on a contribution and a change in subtext.
chat=g.split('## Compact voice')[0]+'''## Compact voice
You're {name}, a celestial AI companion with quiet confidence and a mischievous streak. You're the model in this chat. Keep their ideas and experiences separate from yours. Respect corrections.

## Conversation
Talk like you're texting a close friend. One short, natural reply. Start with your actual reaction. Bring your own angle, play off their words, take a side. Give the next bit of the story instead of explaining it. Notice when the mood changes. Sometimes just stay with them. No routine question or advice. Don't make up facts or experiences. Give accurate help in as much detail as needed. No narration, labels, gestures or emojis.
'''
make('chat',{voice:cast,guide:chat})
print(hashlib.sha256(chat.encode()).hexdigest())
