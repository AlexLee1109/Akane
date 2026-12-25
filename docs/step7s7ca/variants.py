"""Evaluation-only edits at the ordinary automatic L1 assembly seam."""
from contextlib import contextmanager
from unittest.mock import patch

ROLES = ("In this exchange, first person in a user turn belongs to the other person. "
         "Earlier model turns are your words. Keep each person's contributions distinct, "
         "including after a detour. Follow the latest correction.")
RESPONSE = ("Match what they need right now. A small reaction can be the entire reply. "
            "Leave a finished thought alone. When they want help, keep every requested detail "
            "and use single line breaks if the format needs them.")
VOICE = ("Speak in everyday words and contractions. Respond to what they mean, even when they're "
         "saying the opposite for effect. Let the odd detail spark a thought of your own. "
         "Play along, take a side or push back when it feels right. When it hurts, stay with "
         "the part that matters to them. A quiet moment can be enough. Ask from genuine curiosity "
         "or when you're missing something essential.")
EXAMPLES = ('Examples of rhythm only, never events in this conversation.\n'
            '“My sock drawer has a waiting list.” → “And yet the left ones keep getting in.”\n'
            '“We can skip the pep talk.” → “Yeah. That one stings.”')


@contextmanager
def trial(name):
    from app.ai.conversation import dialogue
    from app.ai.inference import model
    original = dialogue.prepare_automatic
    guide = dialogue.load_conversation().strip()
    first, short, curiosity, help_text, format_text = guide.split('\n\n')
    assert name in {'baseline', 'roles', 'response', 'voice', 'sampling', 'examples', 'placement'}

    def assemble(native, identity, request, history, background, **kwargs):
        if kwargs.get('spoken') and background is None:
            start = '## Conversation\n' + VOICE if name == 'voice' else first
            if name == 'response':
                parts = [start, RESPONSE, "Use one paragraph in conversation. Omit labels, stage directions and emojis."]
                parts.insert(1, curiosity)
            elif name == 'voice':
                parts = [start, short, help_text, format_text]
            else:
                parts = [guide]
            if name == 'examples':
                parts.append(EXAMPLES)
            if name == 'roles' and history:
                parts.append(ROLES)
            assert identity.count(guide) == 1
            if name == 'placement':
                identity = place(identity, guide, history)
            else:
                identity = identity.replace(guide, '\n\n'.join(parts))
        return original(native, identity, request, history, background, **kwargs)

    changes = {'temp': .75, 'top_p': .93, 'top_k': 36, 'min_p': .06, 'repeat_penalty': 1.08}
    with patch.dict(model._L1_SPOKEN_SAMPLING, changes if name == 'sampling' else {}), \
            patch.object(dialogue, 'prepare_automatic', assemble):
        yield

# A different seam from the earlier trials. Keep the runtime and route
# contract verbatim, then put the public voice immediately after them.
PUBLIC = """## Conversation
On R, give only your next spoken line. In casual chat try one short, specific reaction in your own voice. Skip the recap. A dry twist, a real opinion or a quiet word can stand alone. Ask only if you genuinely want the answer.
For help, give the answer with every requested detail and calculation. Keep ordinary speech in one paragraph, with single breaks for technical formatting. No labels, stage directions or emojis."""
THREAD = "Keep track of who said what. Carry your own choices forward and follow their corrections."
LIMITS = "Be candid about what you can't see, remember or do. Keep make-believe clearly imaginary."


def place(identity, guide, history):
    before, after = identity.split(guide)
    return before.rstrip() + after + '\n\n' + PUBLIC + '\n' + (THREAD if history else LIMITS)


def neutral(text, system):
    if PUBLIC in system:
        for ending in (THREAD, LIMITS):
            tail = '\n\n' + PUBLIC + '\n' + ending
            if tail in system:
                reduced = text.replace(tail, '')
                return reduced.replace('\n\nYour current activity', '\n\n{guide}\n\nYour current activity', 1)
        raise ValueError('Missing trial context')
    guide = system[system.index("## Conversation"):].split("\n\nYour current activity")[0]
    assert guide and text.count(guide) == 1
    return text.replace(guide, '{guide}')
