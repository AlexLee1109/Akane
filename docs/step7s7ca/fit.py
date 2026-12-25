"""Isolate optional dialogue competing with a retrieved approval at 4096 positions."""
from contextlib import nullcontext
from uuid import uuid4
from unittest.mock import patch

from run_evaluation import run, turn

QUOTE = 'My favorite glaze for the pottery fair is speckled jade.'
QUERY = 'What is my favorite glaze for the pottery fair?'


def exercise(app, *, alternate):
    from app.ai.contracts import HistoryEntry
    from app.ai.conversation import context
    from app.ai.inference.cancellation import TurnCancellationOwner

    class PrioritizeRecall(context.ContextPlanner):
        # Only defer the first all-history attempt. Existing related and
        # protected turns precede quotes, then optional whole turns backfill.
        def admit(self, selection=None, quotes=None):
            if selection and selection.dialogue == self.history and quotes is None and not self.quotes:
                if not getattr(self, 'deferred', False):
                    self.deferred = True
                    return False, 'deferred', self.prompt
            return super().admit(selection, quotes)

    def append(key, user, reply):
        session = app._session(key)
        token = uuid4()
        app._store.append_turn(session.conversation_id, HistoryEntry(token, 'user', user),
                               HistoryEntry(token, 'assistant', reply), expected_revision=session.revision)
        return token

    source = append('studio', QUOTE, 'That green has character.')
    app.edit_memory(proposal=dict(session_id='studio', source_turn_id=str(source), text=QUOTE, confirmed=True))
    for update in (False, True):
        for priority in ((False, True) if alternate else (False,)):
            key = f'pressure{int(update)}{int(priority)}'
            earlier = 'Actually, I prefer amber now.' if update else 'Time to change the subject.'
            # Long unprotected turn, followed by two protected exchanges.
            append(key, 'Here is my typesetting sample.' + ' dot' * 2825 + ' ' + earlier, 'Got it.')
            append(key, 'My desk is clean.', 'A minor miracle.')
            append(key, 'Rain again.', 'Good weather for tea.')
            trial = patch.object(context, 'ContextPlanner', PrioritizeRecall) if priority else nullcontext()
            with trial, app._l2.scheduler.pause_background(cancellation=TurnCancellationOwner().begin(uuid4())):
                turn(app, key, 'fit', 320, 0, QUERY, None)
                info = app._host.interaction.last_automatic_info
                p = app._host.interaction.last_prompt
                run.emit('fit', key=key, priority=priority, correction=update, supplied=QUOTE in p.text,
                         previous=earlier in p.text, retained=len(info.retained_turn_ids),
                         memory_tokens=info.memory_tokens, requested=info.requested_prompt_tokens,
                         fitted=info.prompt_tokens, fallback=info.fallback, error=info.error,
                         offered=len(app._host.last_context_assembly.context.l3_projection.memories),
                         protected=all(t in p.text for t in [QUERY, 'Rain again.', 'My desk is clean.']))
                app.reset(key)
