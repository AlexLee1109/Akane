"""Run after all timed workloads to avoid warming the file cache."""
import ctypes
from datetime import datetime, timezone
from hashlib import file_digest
from importlib.util import find_spec
import inspect
from pathlib import Path
from subprocess import check_output
import llama_cpp as lc
from llama_cpp import llama_cpp as api
from app.ai.inference.model import _metal_device

print(datetime.now(timezone.utc).isoformat())
print(check_output(['sysctl','hw.model','hw.memsize','hw.physicalcpu','hw.perflevel0.physicalcpu',
                    'hw.perflevel1.physicalcpu','machdep.cpu.brand_string','vm.swapusage'], text=True))
print(check_output(['sw_vers'],text=True))
for line in check_output(['system_profiler','SPDisplaysDataType'],text=True).splitlines():
    if any(s in line for s in ('Chipset Model','Total Number of Cores','Metal Support')):
        print(line.strip())
print('llama-cpp-python',lc.__version__,inspect.signature(lc.Llama))
print(api.llama_print_system_info().decode(),_metal_device(api))
lib = api._lib
for key in ('ggml_commit','ggml_version'):
    fn = getattr(lib,key)
    fn.restype = ctypes.c_char_p
    print(key,fn().decode())
for i in range(lib.ggml_backend_dev_count()):
    device = lib.ggml_backend_dev_get(i)
    print(i,lib.ggml_backend_dev_name(device).decode(),lib.ggml_backend_dev_description(device).decode())
print('coremltools available',find_spec('coremltools') is not None)
print('loaded',Path(lib._name).name)
for path in [Path(lib._name),*sorted(Path(lib._name).parent.glob('libggml*.1.0.0.dylib')),
             *sorted(Path('models').glob('*.gguf'))]:
    with path.open('rb') as stream:
        print(path.name,path.stat().st_size,file_digest(stream,'sha256').hexdigest())
