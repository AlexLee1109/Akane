from types import SimpleNamespace

import pytest

from app.ai.contracts import ReasoningContext
from app.ai.inference.model import PreparedPrompt, ContextBudgetExceeded
from app.ai.reasoning.findings import _fit_automatic_finding
from app.ai.reasoning.tasks import production_limits


@pytest.mark.parametrize('length,cap,private', [(500,512,1024),(513,384,1024),(640,384,1024),
                                                (641,256,1024),(768,256,1024),(800,256,992)])
def test_finding_uses_only_spare_context(length,cap,private):
    class Model:
        context_size = 2048
        def prepare(self, messages, *,max_tokens,reasoning_tokens,reasoning_seconds):
            assert reasoning_tokens==1024 and reasoning_seconds==72
            assert str(max_tokens) in messages[0].content and 'Exact source' in messages[1].content
            return PreparedPrompt(messages,'fixture',(0,)*length,max_tokens,
                                  reasoning_tokens=min(reasoning_tokens,2048-length-max_tokens))
    request=SimpleNamespace(task='Exact source',source_context=[SimpleNamespace(text='Exact source')])
    limits=production_limits(bounded_reasoning=True, remote_timeout=None, execution_seconds=120).worker_limits()
    prompt,_=_fit_automatic_finding(Model(),request,limits,ReasoningContext(),deliberate=True,
                                   bounded_reasoning=True,cancellation=SimpleNamespace(raise_if_cancelled=lambda:None))
    assert (prompt.max_tokens,prompt.reasoning_tokens)==(cap,private)
    assert length+cap+private<=2048
