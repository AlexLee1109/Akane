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


def resolve_ui_asset(route: str) -> Path | None:
    """Return the filesystem path for a served popup asset route."""
    return UI_ASSET_PATHS.get(str(route or ""))
