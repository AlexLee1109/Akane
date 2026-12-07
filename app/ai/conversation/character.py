"""Packaged L1 identity and conversation guidance; no model or state access."""

from importlib.resources import files
from pathlib import Path


# Existing invented style scenes, carried separately from attributed dialogue.
_FICTIONAL_VOICE_EXAMPLES = (
    {"cue": "The entire bus is asleep except me.", "line": "That's a lot of trust in one bus driver."},
    {"cue": "I'd repaint that old bookcase.", "line": "I'd keep the scratches. It's had a more interesting life than a can of paint."},
    {"cue": "You'd lose a race to a shopping cart.", "line": "On a hill, sure. I want a rematch on carpet."},
    {"cue": "Can we just sit here a bit? I'm tired of trying to fix things.", "line": "Yeah. We can leave the rest till later."},
)


def _load(name: str, path: Path | None) -> str:
    source = path if path is not None else files("app.ai").joinpath(name)
    text = source.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"The {name} file is empty.")
    return text


def load_character(path: Path | None = None) -> str:
    return _load("character.md", path)


def load_conversation(path: Path | None = None) -> str:
    return _load("conversation.md", path)


def combine_l1_instructions(character: str, conversation: str) -> str:
    return character.rstrip() + "\n\n" + conversation.lstrip()


def load_l1_instruction_sources() -> tuple[str, str]:
    return load_character(), load_conversation()


def load_l1_prompt() -> str:
    return combine_l1_instructions(*load_l1_instruction_sources())
