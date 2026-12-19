"""No generation. Measure isolated text and minimum rendered context on fresh sessions."""
from pathlib import Path
from tempfile import TemporaryDirectory
from scripts import evaluate_step7s5g4 as g
from scripts.native_step7s5g6 import B
from app.ai.inference.model import ContextBudgetExceeded

with g.b.vocabulary('L1') as model:
    for count in (72,138,202):
        text = ''.join(f'Box {i}: {i%7+1} blue pens, {i%3+1} red.\n' for i in range(count))
        text += 'What does the last box contain? Answer in one sentence.'
        with TemporaryDirectory() as root, g.b.JSONContinuityStore(Path(root).resolve(),g.PROFILE) as store:
            session = store.create_session()
            token = g.token()
            context = g.f.prepare(store,session,text,token).context
            request = g.b.InteractionRequest(session.conversation_id,token.turn_id,text,context,'decision')
            engine = g.b.InteractionModel(model,decision_protocol='spoken')
            try:
                engine._assemble(request,())
            except ContextBudgetExceeded:
                assert count==202
            info = engine.last_automatic_info
            print(count,len(text),len(model._llm.tokenize(text.encode(),add_bos=False,special=False)),
                  info.prompt_tokens,info.output_tokens,info.error)
with g.b.vocabulary('L2') as model:
    for name,text in [('press',g.FRESH['dev']['press']['task']),('fee',g.CHANGE),('B',B)]:
        print(name,len(model._llm.tokenize(text.encode(),add_bos=False,special=False)))
