"""No model construction. Inspect the installed binding and derived configuration."""
from dataclasses import replace, asdict
from hashlib import sha256
import inspect
import json
from pathlib import Path
import subprocess

import llama_cpp as lc
from app import session
from app.ai.inference import resources, model

settings = session.SETTINGS
path = Path('docs/step7s8e')
matrix = json.loads((path/'experiment-matrix.json').read_text())
host = subprocess.check_output(['sysctl','-n','hw.memsize','machdep.cpu.brand_string',
                                'hw.perflevel0.physicalcpu','hw.perflevel1.physicalcpu'], text=True).splitlines()
assert host == ['19327352832','Apple M3 Pro','6','6']
assert lc.__version__ == '0.3.38'
files = [[r,p.name,p.stat().st_size] for r,p in settings.model_files()]
baseline = next(d for d in map(json.loads,Path('docs/step7s8b/measurements.jsonl').read_text().splitlines())
                if d['event']=='binding')
assert files == baseline['files']
assert baseline['sampling'] == [model._TEMPERATURE, model._SAMPLING, model._QWEN_THINKING_SAMPLING]
assert baseline['policy'] == asdict(resources.local_native_memory(*dict(settings.model_files()).values(),4096,2048))
assert baseline['policy'] == json.loads((path/matrix['policy']).read_text())
derived = []
for g,q in [(4096,2048),(4096,4096),(8192,2048),(8192,4096)]:
    s = replace(settings,next_l1_context_size=g,next_l2_context_size=q)
    derived.append(dict(contexts=[g,q],qualified=s.qualified_local_l2,thinking=s.deliberate_l2,
                        execution=s.l2_execution_seconds,within_overlap_sizes=g<=4096 and q<=2048))
source = inspect.getsource(lc.Llama.__init__)
lib = Path(lc.__file__).parent/'lib'
print(json.dumps(dict(host=host,version=lc.__version__,files=files,sampling=baseline['sampling'],
    sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in (lib/'libllama.dylib',lib/'libggml-metal.dylib')},
    derived=derived, assignments=[s.strip() for s in source.splitlines() if '=' in s and
        s.lstrip().startswith(('self.context_params.','self.model_params.','self.n_threads')) and
        any(name in s for name in ('thread','offload','mmap','gpu_layers','flash','batch','type_k','type_v'))],
    getters=[n for n in ('llama_n_threads','llama_n_threads_batch','llama_n_batch','llama_n_ubatch','llama_n_ctx',
             'llama_perf_context','llama_memory_seq_pos_min','llama_memory_seq_pos_max') if hasattr(lc.llama_cpp,n)]),indent=2))
