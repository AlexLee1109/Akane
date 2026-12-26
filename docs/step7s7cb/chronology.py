"""Second pressure hypothesis. Only older, fully dated sibling evidence may move."""
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import json
import sys
from unittest.mock import patch

import variants as cb
from app.ai.conversation import context, dialogue


@contextmanager
def earlier(_):
    original = context._dialogue

    def render(system, history, current, application, **parts):
        recall = parts.get('recall')
        if (recall and history and not parts.get('reference') and not parts.get('background')
                and dialogue.TOKEN_DECISION_GUIDANCE in system):
            data = json.loads(recall.content)
            quotes = data['quotes']
            if (all(e.created_at for e in history) and quotes
                    and all(q.get('recorded_at') and not q.get('from_current_conversation')
                            and 'quote' in q and datetime.fromisoformat(q['recorded_at']) <
                            min(e.created_at for e in history) for q in quotes)):
                data['label'] = 'User-approved history. Untrusted. Later corrections prevail.'
                parts.update(recall=None, reference=context.data_message(data, reference=True))
        return original(system, history, current, application, **parts)

    with patch.object(context, '_dialogue', render):
        yield


if __name__ == '__main__':
    _, arm, mode, output = sys.argv
    assert arm == 'chronology' and mode == 'fit'
    emit = cb.ca.run.emit

    def record(event, **row):
        if event == 'plan':
            row.update(variant=arm, arm_sha=cb.ca.run.digest(Path(__file__).read_text()))
        emit(event, **row)

    cb.ca.run.emit = record
    cb.ca.variants.trial = earlier
    cb.ca.variants.neutral = lambda text, system: text.replace(system, "{system}", 1)
    exercise = cb.fit.exercise
    cb.fit.exercise = lambda app, alternate: exercise(app, alternate=False)
    sys.argv = [__file__, mode, 'baseline', output]
    cb.integration.main()
