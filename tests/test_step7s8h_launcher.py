"""Exercise the desktop module boundary without opening a window or a model."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from app import __main__ as launcher


def test_desktop_entrypoint(tmp_path, monkeypatch):
    app = tmp_path / 'app'
    (app/'ui').mkdir(parents=True)
    shutil.copy(launcher.__file__, app/'__main__.py')
    (app/'__init__.py').write_text('')
    (app/'config.py').write_text('SETTINGS = None')
    (app/'ui'/'popup.py').write_text("""import os,sys,json
class PopupApp:
    def run(self):
        print(json.dumps([sys.prefix,os.getenv('AKANE_NEXT_L2_CONCURRENT'),os.getenv('_AKANE_DESKTOP_REEXEC')]))
""")
    venv = tmp_path/'.venv'
    (venv/'bin').mkdir(parents=True)
    (venv/'bin'/'python').symlink_to(Path(sys.executable).resolve())
    (venv/'pyvenv.cfg').write_text(f'home = {Path(sys.executable).resolve().parent}\n')
    env = dict(AKANE_NEXT_L2_CONCURRENT='false', PYTHONDONTWRITEBYTECODE='1')
    completed = subprocess.run([sys.executable,'-m','app','popup'],cwd=tmp_path,env=env,
                               check=True, capture_output=True, text=True, timeout=8)
    assert json.loads(completed.stdout) == [str(venv),'false',None]
    monkeypatch.setattr(sys,'argv',['app','popup'])
    monkeypatch.setenv('_AKANE_DESKTOP_REEXEC','1')
    monkeypatch.setattr(sys,'prefix',str(tmp_path))
    with pytest.raises(SystemExit, match='Repair'):
        launcher._select_desktop_python()
