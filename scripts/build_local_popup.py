"""Stage a private popup build from committed runtime and explicit local UI files."""

import argparse
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "app/ui"


def stage(destination: Path):
    # Build outside the checkout. No recursive copies of local or ignored paths.
    destination = destination.resolve()
    if destination.is_relative_to(ROOT):
        raise ValueError("Choose a new private directory outside the checkout.")
    if destination.exists():
        raise FileExistsError(destination)
    files = [
        "assets.py", "popup.py", "static/index.html", "static/styles.css", "static/app.js",
        "static/runtime-settings.js", "static/appearance.js", "static/mouth-animation.js",
        "static/vtuber_model.png", "static/.akane-mouth-v18/config.js", "static/.akane-mouth-v18/mouth.png",
        *(f"static/.akane-mouth-v18/{i:03}.png" for i in range(186)),
        *(f"static/icons/{name}.svg" for name in ("close", "memory", "minimize", "send", "settings", "trash")),
    ]
    with TemporaryDirectory(dir=destination.parent) as directory:
        root = Path(directory)
        archive = root / "runtime.tar"
        subprocess.run(["git", "archive", "-o", archive, "HEAD", "app", "pyproject.toml"], cwd=ROOT, check=True)
        shutil.unpack_archive(archive, root, filter="data")
        archive.unlink()
        for name in files:
            source = UI / name
            if source.resolve(strict=True) != source or not source.is_file():
                raise ValueError(f"Expected a regular local file at {name}")
            target = root / "app/ui" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        config = root / "pyproject.toml"
        base = config.read_text()
        marker = '"static/*.icns"]'
        if base.count(marker) != 1:
            raise ValueError("Review popup package data before building.")
        config.write_text(base.replace(marker, '"static/*.icns", "static/vtuber_model.png", '
                                       '"static/icons/*.svg", "static/.akane-mouth-v18/*.png", '
                                       '"static/.akane-mouth-v18/config.js"]'))
        root.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    stage(parser.parse_args().destination)
