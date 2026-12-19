"""Inspect the linked implementation and prior evidence without constructing models."""
import inspect
import json
from pathlib import Path
import re
import subprocess
import llama_cpp as lc
from app import session
from app.ai.inference import model, resources

def inventory():
    lib = Path(lc.__file__).parent/'lib'
    def strings(name):
        return subprocess.check_output(['strings',str(lib/('lib'+name+'.dylib'))],text=True,errors='replace')
    metal, native = strings('ggml-metal'), strings('llama')
    names = re.findall(r'host_name\("(kernel_flash_attn_ext_[^"]+)"',metal)
    host = subprocess.check_output(['/usr/sbin/sysctl','-n','hw.memsize','machdep.cpu.brand_string'],text=True).splitlines()
    assert host==['19327352832','Apple M3 Pro'] and lc.__version__=='0.3.38'
    paths = dict(session.SETTINGS.model_files())
    assert resources.local_native_memory(*paths.values(),4096,2048)==resources.UNIFIED_NATIVE_MEMORY
    source = inspect.getsource(lc.Llama.__init__)
    old = list(map(json.loads,Path('docs/step7s8b/measurements.jsonl').read_text().splitlines()))
    binding = next(r for r in old if r['event']=='binding')
    sizes = [[k,p.name,p.stat().st_size] for k,p in paths.items()]
    assert sizes==binding['files']
    assert binding['sampling']==[model._TEMPERATURE,model._SAMPLING,model._QWEN_THINKING_SAMPLING]
    assert session.SETTINGS.qualified_local_l2 and session.SETTINGS.deliberate_l2
    return dict(host=host,version=lc.__version__,files=sizes,sampling=binding['sampling'],
        assignments=[s.strip() for s in source.splitlines() if re.search(r'context_params\.(n_batch|n_ubatch|type_k|type_v|swa_full) =',s)],
        types={t:getattr(lc,'GGML_TYPE_'+t,None) for t in ('F16','Q8_0','Q4_0','Q4_1','Q5_0','Q5_1','BF16')},
        flash_symbols=sorted(set(s for s in names if re.search(r'_dk(256_dv256|512_dv512)$',s) and 'tensor' not in s)),
        quantized_v_requires_flash='quantized V cache requires flash_attn' in native,
        matched_mixed_symbol=any('q8_0' in s and 'q4_0' in s for s in names),
        prefix_apis=[s for s in ('llama_memory_seq_pos_min','llama_memory_seq_pos_max','llama_memory_seq_rm','llama_get_logits_ith') if hasattr(lc,s)],
        prior=[s for r in old if r['event']=='construction_end' for s in r['allocations']
               if any(k in s for k in ('compute buffer size','rotation buffer size','KV buffer size','RS buffer size'))][:13])

if __name__=='__main__':
    print(json.dumps(inventory(),indent=2))
