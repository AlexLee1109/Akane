"""G2 observes the new production setting, with no native argument changes in the observer."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch

source = Path(__file__).with_name("gemma.py").read_text()
assert source.count("('G1',)") == 1
source = source.replace("('G1',)", "('G2',)")
source = source.replace("    assert len(chosen)", """    assert status['l1']['outputs'] == 'last'
    assert llm.context_params.n_outputs_max == 1 and not llm._logits_all
    assert re.search(r'n_outputs_max += 1$',logs,re.M)
    assert '102.09 MiB' in logs
    assert len(chosen)""")
source = source.replace("    main()\nassert not denied", """    from llama_cpp._internals import LlamaBatch
    original_batch = LlamaBatch.set_batch
    counts = []
    def check_batch(self, batch, n_past, logits_all):
        assert not logits_all and batch
        result = original_batch(self, batch, n_past, logits_all)
        assert self.batch.logits[len(batch)-1] and sum(bool(self.batch.logits[i]) for i in range(len(batch))) == 1
        counts.append(len(batch))
        return result
    with patch.object(LlamaBatch,'set_batch',check_batch):
        main()
    emit('batch_contract',calls=len(counts),largest=max(counts),rows=1)
assert not denied""")
exec(compile(source, "one-row-observer", "exec"))
