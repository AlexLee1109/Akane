"""Supplemental regression only. One metadata/grammar and read-only digest pass."""
from dataclasses import asdict
import json
from pathlib import Path
from time import monotonic
from uuid import uuid4

import pytest

from app.ai.inference import resources as r
from app.ai.inference.cancellation import CancellationToken, CancellationSignal
from app.config import SETTINGS


cases = [
    'test_automatic_finding_delivery.py::test_continuation_fits_real_template_under_history_pressure',
    'test_step7s5c.py::test_finding_grammar_masks_control_tokens_inside_json_string',
    'test_step7s5g3.py::test_recovered_synthesis_includes_fitted_inputs',
    'test_step7s5g3.py::test_retry_evidence_is_separate_from_execution_authority',
    'test_step7s5g5.py::test_editor_outcome_is_scoped_and_cannot_be_supplied_by_chat',
    'test_step7s6c.py::test_adjacent_assistant_rendering_and_reopened_delivery',
    'test_llama_memory_benchmark.py::LlamaMemoryBenchmarkTests::test_resume_guard_never_retries_a_native_failure',
]
assert __debug__ and Path.cwd().name=='maintained' and not Path('.git').exists()
output = Path(__file__).with_name('V1.jsonl').open('x')
start = monotonic()
token = CancellationToken(uuid4(),CancellationSignal())


def emit(event,**fields):
    print(json.dumps(dict(t=monotonic()-start,event=event,**fields)),file=output,flush=True)


def holders():
    for name,path in SETTINGS.model_files():
        r.check_model_holders(path,name=name)
        emit('clear',role=name)


def read():
    sample = r.mac_memory()
    emit('sample',memory=asdict(sample))
    return sample


class Record:
    def pytest_runtest_setup(self,item):
        token.raise_if_cancelled()

    def pytest_runtest_logreport(self,report):
        if report.when=='call' or report.outcome!='passed':
            emit('test',node=report.nodeid,outcome=report.outcome)


policy = r.UNIFIED_NATIVE_MEMORY
emit('plan',case='V1',tests=cases,policy=asdict(policy))
holders()
first = read()
policy.check(first,first,allocation_bytes=policy.qwen_allocation_bytes,entry=True)
try:
    with r.guard_sequential_work(token,read=read,baseline=first,memory_policy=policy):
        result = pytest.main(['-q','-x','--tb=short','-p','no:cacheprovider',
                              *['tests/'+x for x in cases]],plugins=[Record()])
        emit('exit',code=int(result))
        assert result==0
finally:
    holders()
emit('complete',case='V1')
