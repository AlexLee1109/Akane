"""G1A verifies explicit stock override with the G1 instrumented startup and restore path."""
from pathlib import Path
from hashlib import sha256
import os

g1 = Path(__file__).with_name("gemma.py")
source = g1.read_text()
assert "('G1',)" in source
os.environ["AKANE_NEXT_L1_EMBEDDING"] = "auto"
source = source.replace("('G1',)", "('G1A',)").replace("cfg.next_l1_embedding == 'on'", "cfg.next_l1_embedding == 'auto'")
source = source.replace("['embedding'] == 'on'", "['embedding'] == 'auto'").replace("api.LLAMA_LAZY_MODE_ON", "api.LLAMA_LAZY_MODE_AUTO")
source = source.replace("assert len(chosen) == 1 and 'per_layer_token_embd.weight' in chosen[0]", "assert not chosen")
source = source.replace("""embd.weight'" in logs""", """embd.weight'" not in logs""")
exec(compile(source,"stock-control","exec"))
