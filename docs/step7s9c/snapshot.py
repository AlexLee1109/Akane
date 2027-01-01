"""Seal the local maintained-suite inputs and identify non-versioned desktop assets."""
from pathlib import Path
from hashlib import file_digest
import tarfile
import subprocess
import tempfile

here = Path(__file__).parent.resolve()
base = '701b25c04cadb3ba149cc3dbcd26a92bb3bd52dc'
with tempfile.TemporaryDirectory() as d:
    archive = subprocess.check_output(['git','archive',base,'app'])
    subprocess.run(['tar','-x','-C',d], input=archive, check=True)
    subprocess.run(['git','apply',str(here/'runtime.patch')],cwd=d,check=True)
    subprocess.run(['shasum','-a','256','-c',str(here/'initial.sha256')],cwd=d,check=True,stdout=subprocess.DEVNULL)
    subprocess.run(['git','apply',str(here/'fix.patch')],cwd=d,check=True)
    subprocess.run(['shasum','-a','256','-c',str(here/'server.sha256')],cwd=d,check=True,stdout=subprocess.DEVNULL)
    subprocess.run(['git','apply',str(here/'playback.patch')],cwd=d,check=True)
    subprocess.run(['shasum','-a','256','-c',str(here/'app.sha256')],cwd=d,check=True,
                   stdout=subprocess.DEVNULL)
    assert not any(Path(d, 'app/ai/conversation', f).exists() for f in ('routing.py','context_selection.py'))

def seal(target, files):
    if (here/target).exists():
        subprocess.run(['shasum','-a','256','-c',str(here/target)],check=True,stdout=subprocess.DEVNULL)
        return
    with (here/target).open('x') as output:
        for f in sorted(files):
            with f.open('rb') as stream:
                print(file_digest(stream,'sha256').hexdigest(),f,sep='  ',file=output)

inputs = [f for pattern in ('tests/*.py','tests/*.cjs','tests/fixtures/*','scripts/*.py',
                            'scripts/*.json','docs/step7b-planning/gguf.json','docs/step5b-baseline-character.md')
          for f in Path('.').glob(pattern) if f.is_file()]
seal('suite.sha256', inputs)
if not (here/'local-suite.tar.gz').exists():
    with tarfile.open(here/'local-suite.tar.gz', 'x:gz') as store:
        for f in inputs:
            store.add(f)
art = Path('app/ui/static')
seal('desktop.sha256', [art/'vtuber_model.png', *(f for f in (art/'.akane-mouth-v18').iterdir() if f.is_file())])
