"""Launch the Akane Next runtime in popup or server mode with `python -m app`."""

from __future__ import annotations

import os
from pathlib import Path
import sys


def _select_desktop_python():
    """Select the checkout interpreter once, before importing configuration."""
    marker = '_AKANE_DESKTOP_REEXEC'
    attempted = os.environ.pop(marker, None)
    if len(sys.argv) > 1 and sys.argv[1].strip().lower() != 'popup':
        return
    venv = Path(__file__).resolve().parent.parent / '.venv'
    if Path(sys.prefix).resolve() == venv.resolve():
        return
    if attempted:
        raise SystemExit('Desktop interpreter did not enter .venv. Repair the environment before restarting.')
    if not venv.exists():
        return  # Standalone installation.
    python = venv / 'bin' / 'python'
    if not python.is_file() or not os.access(python, os.X_OK) or not (venv / 'pyvenv.cfg').is_file():
        raise SystemExit('Incomplete desktop .venv. Repair it before restarting.')
    os.execve(str(python), [str(python), '-m', 'app', *sys.argv[1:]], {**os.environ, marker: '1'})


def main() -> None:
    _select_desktop_python()
    from app.config import SETTINGS

    mode = str(sys.argv[1]).strip().lower() if len(sys.argv) > 1 else SETTINGS.app_mode
    if mode == "server":
        from app.server import serve
        serve(host=SETTINGS.server_host, port=SETTINGS.server_port)
        return
    if mode == "popup":
        from app.ui.popup import PopupApp
        PopupApp().run()
        return
    raise SystemExit(f"Unknown mode '{mode}'. Use 'popup' or 'server'.")


if __name__ == "__main__":
    main()
