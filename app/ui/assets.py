"""Shared UI asset paths and route helpers for the desktop popup."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGES_DIR = PROJECT_ROOT / "images"
UI_ASSET_PATHS = {
    "/images/trash.svg": IMAGES_DIR / "trash.svg",
    "/images/memory.svg": IMAGES_DIR / "memory.svg",
    "/images/settings.svg": IMAGES_DIR / "settings.svg",
    "/images/minimize.svg": IMAGES_DIR / "minimize.svg",
    "/images/close.svg": IMAGES_DIR / "close.svg",
    "/images/send.svg": IMAGES_DIR / "send.svg",
    "/images/Vtuber_model.png": IMAGES_DIR / "Vtuber_model.png",
    "/images/Chat Icon.png": IMAGES_DIR / "Chat Icon.png",
    "/images/Input Bar.png": IMAGES_DIR / "Input Bar.png",
    "/images/Send_button.png": IMAGES_DIR / "Send_button.png",
    "/images/Minimize icon.png": IMAGES_DIR / "Minimize icon.png",
    "/images/Close Icon.png": IMAGES_DIR / "Close Icon.png",
}


STATIC = Path(__file__).resolve().parent / "static"
_PUBLIC = {"app.js", "styles.css", "subtitles.js", "background-tasks.js", "runtime-settings.js",
           "appearance.js", "mouth-animation.js", "index.html", "vtuber_model.png"}
_ICONS = {f"icons/{name}.svg" for name in ("close", "memory", "minimize", "send", "settings", "trash")}


def resolve_ui_asset(path: str, website: Path, *, popup: bool) -> Path | None:
    """Serve the popup manifest or a resource within the optional website build."""
    if not path:
        home = website / "index.html"
        return STATIC / "index.html" if popup or not home.exists() else home
    directory, _, name = path.partition("/")
    frame = directory == ".akane-mouth-v18" and (
        name in ("config.js", "mouth.png") or
        (len(name) == 7 and name.endswith(".png") and name[:3].isascii() and name[:3].isdigit())
    )
    if path in _PUBLIC or path in _ICONS or frame:
        return STATIC / path
    if asset := UI_ASSET_PATHS.get("/" + path):
        return asset
    candidate = (website / path).resolve()
    return candidate if candidate.is_relative_to(website.resolve()) else None
