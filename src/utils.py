from __future__ import annotations

from datetime import datetime


def clamp_text(text: str, max_chars: int = 280) -> str:
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def now_utc_iso() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"
