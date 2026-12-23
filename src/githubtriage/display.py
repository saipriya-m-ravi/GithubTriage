"""Make untrusted text safe to SHOW to a maintainer (terminal now, HTML later).

Issue titles, candidate titles and model output come from the public. Printed
raw in a terminal, control characters can recolour text, move the cursor or
overwrite earlier lines (ANSI escape sequences), and bidirectional-override
characters can reorder what is displayed ("Trojan Source"). Either can make a
line look like something it isn't. This is the terminal's version of XSS; the
approval page (slice 7) adds HTML auto-escaping on top.

Different job from issue_text.sanitise, which prepares text for the LLM prompt.
"""

import re
import unicodedata

# Bidi embeddings/overrides (U+202A-202E) and isolates (U+2066-2069).
_BIDI = re.compile("[\u202a-\u202e\u2066-\u2069]")
_SPACES = re.compile(r"\s+")


def clean_block(text: str, max_chars: int | None = None) -> str:
    """Several display lines (code, program output): like clean_line, but
    newlines and tabs are KEPT — code is unreadable on one line. Other control
    characters (ESC, CR, BEL…) and bidi overrides are still removed (slice 8)."""
    text = _BIDI.sub("", text)
    text = "".join(
        ch for ch in text if ch in "\n\t" or unicodedata.category(ch) != "Cc"
    )
    if max_chars is not None and len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "…"
    return text


def clean_line(text: str, max_chars: int | None = None) -> str:
    """One display line: control and bidi characters removed, whitespace runs
    (including newlines) collapsed to one space, optionally capped with '…'."""
    text = _BIDI.sub("", text)
    # ESC, BEL, CR, … are category Cc; whitespace ones become spaces first.
    text = "".join(
        " " if ch.isspace() else ch
        for ch in text
        if ch.isspace() or unicodedata.category(ch) != "Cc"
    )
    text = _SPACES.sub(" ", text).strip()
    if max_chars is not None and len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "…"
    return text
