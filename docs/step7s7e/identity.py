"""Compare the source projection with both original system strings."""
import ast,hashlib,subprocess
from types import SimpleNamespace
from app.ai.conversation.dialogue import InteractionModel
def old(name):
    return subprocess.check_output(['git','show','402e000:app/ai/conversation/'+name]).decode()
character=old('character.md')
previous=next(ast.literal_eval(n.value) for n in ast.parse(old('dialogue.py')).body if isinstance(n,ast.Assign) and n.targets[0].id=='_EXCHANGE')
model=SimpleNamespace(architecture='gemma4',supports_exchange=True,spoken_token_grammar='test')
engine=InteractionModel(model,decision_protocol='spoken')
for label,before,after in [('full',character.rstrip()+'\n\n'+old('conversation.md').lstrip(),engine._identity),
                            ('compact',character[character.index('## Virtual design'):].rstrip()+'\n\n'+previous,engine._exchange)]:
    assert before==after
    print(label,'identical',len(after.encode()),hashlib.sha256(after.encode()).hexdigest())
