"""D4. One new case, with the exact D3 observer and no D3 ledger edits."""
from hashlib import sha256
from pathlib import Path
import sys

if not __debug__ or sys.argv[1:] != ["OUT"]:
    raise SystemExit("D4 requires OUT and normal assertions")
harness = Path(__file__).with_name("compare_gemma.py").read_text()
assert sha256(harness.encode()).hexdigest() == "a57ac7f224b923e89738a524878f5d4f3669e34ae7aedfb25a80cb792214a626"


def change(old, new):
    global harness
    assert harness.count(old) == 1
    harness = harness.replace(old, new)


# Pin observer source. Only the new ID, logger allowlist, provenance and
# single-output context differ from AUTO. Observe batch flags before decode.
change('not in ("LZ", "ST")', '!= "OUT"')
change("r'lazy read|enabling prefetch", "r'n_outputs_max|lazy read|enabling prefetch")
change('here/"compare_gemma.py"', 'here/"output_probe.py"')
change("    return load_original(llama, lib, cancelled, **kw)", """
    class LastOnly(llama):
        def __setattr__(self, name, value):
            if name == "context_params":
                assert value.n_outputs_max == 0 and value.n_seq_max == 1
                value.n_outputs_max = 1
            super().__setattr__(name, value)
    return load_original(LastOnly, lib, cancelled, **kw)""")
change('            with resources.guard_sequential_work', r'''            assert not llm._logits_all and llm.context_params.n_outputs_max == 1
            assert re.search(r"n_outputs_max\s+= 1$", logs, re.M)
            emit("outputs_limit", rows=llm.context_params.n_outputs_max)
            with resources.guard_sequential_work''')
change('with patch.object(model,"_load_with_checkpoints",select):', '''
from llama_cpp._internals import LlamaBatch
original_batch = LlamaBatch.set_batch
counts = []
def checked_batch(self, batch, n_past, logits_all):
    assert not logits_all and len(batch) > 0
    result = original_batch(self, batch, n_past, logits_all)
    assert self.batch.logits[len(batch)-1] and sum(bool(self.batch.logits[i]) for i in range(len(batch))) == 1
    counts.append(len(batch))
    return result
with patch.object(LlamaBatch,"set_batch",checked_batch), patch.object(model,"_load_with_checkpoints",select):''')
change('emit("complete",case=case)', '''emit("batch_contract", calls=len(counts), largest=max(counts), rows=1)
emit("complete",case=case)''')
exec(compile(harness, "D4-observer", "exec"))
