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
    assert name in {'baseline', 'roles', 'response', 'voice', 'sampling', 'examples', 'combined'}

    def assemble(native, identity, request, history, background, **kwargs):
        if kwargs.get('spoken') and background is None:
            start = '## Conversation\n' + VOICE if name in {'voice', 'combined'} else first
            if name in {'response', 'combined'}:
                parts = [start, RESPONSE, "Use one paragraph in conversation. Omit labels, stage directions and emojis."]
                if name == 'response':
                    parts.insert(1, curiosity)
            elif name == 'voice':
                parts = [start, short, help_text, format_text]
            else:
                parts = [guide]
            if name == 'examples':
                parts.append(EXAMPLES)
            if name in {'roles', 'combined'} and history:
                parts.append(ROLES)
            assert identity.count(guide) == 1
            identity = identity.replace(guide, '\n\n'.join(parts))
        return original(native, identity, request, history, background, **kwargs)

    changes = {'temp': .75, 'top_p': .93, 'top_k': 36, 'min_p': .06, 'repeat_penalty': 1.08}
    with patch.dict(model._L1_SPOKEN_SAMPLING, changes if name == 'sampling' else {}), \
            patch.object(dialogue, 'prepare_automatic', assemble):
        yield
