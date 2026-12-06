import json
from pathlib import Path
from typing import Any


def load_text(path: Path) -> str:
    """Read a UTF-8 text file."""
    return path.read_text(encoding="utf-8")


def save_json(path: Path, data: dict[str, Any]) -> None:
    """Save data as indented UTF-8 JSON, replacing an existing file."""
    path.write_text(json.dumps(data, ensure_ascii=False, indent=4) + "\n", encoding="utf-8")
