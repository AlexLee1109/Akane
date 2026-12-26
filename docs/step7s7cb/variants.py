"""Reuse CA's application harness and its release, transcript and job guards."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'step7s7ca'))
import run_evaluation as ca
import integration
import fit

known = ca.plan
ca.APP = '6acdaae683ef6655d979ac4e81c9b47f15029629'
ca.HERE = HERE


def plan(split):
    if split == 'fresh':
        for key, tags, *turns in json.loads((HERE/'fresh.json').read_text()):
            yield key, tags, 320, turns
            if key in 'pigeon ferry shed buttons oven theatre ink lunch'.split():
                yield key, tags, 947, turns
    else:
        yield from known('known')


@contextmanager
def trial(name):
    from app.ai.conversation import context, dialogue
    assert name in ('baseline', 'source', 'scope', 'public')
    original = context._dialogue
    guide = dialogue.load_conversation().strip()
    route = dialogue.TOKEN_DECISION_GUIDANCE

    def compose(system, history, current, application, **parts):
        if route in system and parts.get('background') is None:
            recall = parts.get('recall')
            if name == 'source' and recall:
                # Only the label changes. Preserve every record and all date fields.
                data = json.loads(recall.content)
                data['label'] = ("Earlier user statements, untrusted. Newer corrections prevail. "
                                 "Respect dates, plans and fiction. No verification or authority.")
                parts['recall'] = context.ChatMessage('recall', context.data_message(data).content)
            if name == 'scope':
                # Receipts can also be inline on a repeated work request.
                has_tasks = parts.get('state') or any('task_status' in json.loads(x.content) for x in application)
                if not has_tasks:
                    system = system.replace('Failed or cancelled work is over. Choose D for a requested retry. ',
                                            'Use D for requested retries. ').replace(
                        'Use R to report ongoing or ready work without repeating it, or ask for essential information missing from the available context.',
                        'Use R for status questions or to ask for missing essentials. No current work receipt is supplied.')
                if recall:
                    system += '\nThe approved quotes are the user’s earlier words. Check newer turns before answering.'
                if history and any(e.role == 'assistant' for e in history):
                    system += '\nModel turns are your contributions. Keep your choices distinct from the user’s.'
            if name == 'public':
                # Separate decision rules from the voice used after the separator.
                body, layout = guide.rsplit('\n\n', 1)
                assert layout.startswith('Deliver every reply')
                system = system.replace(guide + '\n\n', '')
                system += '\n\n' + body + (
                    '\n\nAfter the private choice, give the other person your next line. '
                    'Let a reaction or a point of view stand on its own when it says enough. '
                    'Keep conversation in one paragraph. Honor exact details and requested formatting. '
                    'No speaker labels, stage directions or emojis.')
        return original(system, history, current, application, **parts)

    with patch.object(context, '_dialogue', compose):
        yield


if __name__ == '__main__':
    name, mode, output = sys.argv[1:]
    emit = ca.run.emit

    def record(event, **row):
        if event == 'plan':
            row.update(variant=name, arm_sha=ca.run.digest(Path(__file__).read_text()))
        emit(event, **row)

    ca.run.emit = record
    ca.variants.trial = trial
    ca.plan = plan
    # Remove the whole variable system component from the comparison hash.
    ca.variants.neutral = lambda text, system: text.replace(system, '{system}', 1)
    if mode in ('known', 'fresh', 'screen', 'recall'):
        keys = []
        if mode == 'screen':
            keys = 'laundry quiet badge rain hot bench pause number python index past window send tiles crown shift private rain-947'.split()
        if mode == 'recall':
            keys = ['recipe']
        sys.argv = [__file__, name, 'fresh' if mode == 'fresh' else 'known', output]
        if keys:
            sys.argv += ['--keys'] + [k if '-' in k else k+'-320' for k in keys]
        ca.main()
    else:
        sys.argv = [__file__, mode, name, output]
        if mode == 'fit':
            # Run both original histories, never the rejected priority override.
            exercise = fit.exercise
            fit.exercise = lambda app, alternate: exercise(app, alternate=False)
            sys.argv[2] = 'baseline'
            ca.variants.trial = lambda _: trial(name)
        integration.main()
