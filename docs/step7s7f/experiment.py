"""Process-only organization comparison. Does not edit the source checkout or the export."""
from app.ai.conversation import context, dialogue

original = context._dialogue

def archived(system, history, current, application, **kwargs):
    if (dialogue._EXCHANGE_POLICY in system and len(history) >= 4 and not any(kwargs.values())
            and all(e.role==('assistant' if i%2 else 'user') and e.outcome=='completed'
                    for i,e in enumerate(history)) and len(history)%2==0):
        # Split on a whole-exchange boundary. No inferred topics or trusted summary.
        prior=[{'user':u.text,'model':a.text} for u,a in zip(history[:-2:2],history[1:-2:2])]
        kwargs['reference']=context.data_message({'earlier_in_this_chat':prior},reference=True)
        history=history[-2:]
    return original(system,history,current,application,**kwargs)
