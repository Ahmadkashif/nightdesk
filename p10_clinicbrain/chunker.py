"""Cut a token stream into sentences, so speech can start before the text ends.

Why it exists: a voice model needs a whole phrase to sound right, but the
caller should not wait for the whole answer. The first full sentence is the
earliest good moment to start talking.
"""
from __future__ import annotations

import re

# [S23] A full stop ends a sentence only when a space follows and it is not an abbreviation.
NEVER_ENDS = ("dr.", "mr.", "mrs.", "ms.", "st.", "e.g.", "i.e.")
MAYBE_ENDS = ("a.m.", "p.m.")                              # ends one only before a capital letter
_BOUNDARY = re.compile(r"[.!?]+[\"')]*\s+")


class SentenceChunker:
    def __init__(self):
        self.buffer = ""

    def push(self, piece: str) -> list[str]:
        """Add text; return the sentences that are now certainly complete."""
        self.buffer += piece
        out, start = [], 0
        for match in _BOUNDARY.finditer(self.buffer):
            candidate = self.buffer[start:match.end()].strip()
            following = self.buffer[match.end():match.end() + 1]
            lowered = candidate.lower()
            if lowered.endswith(NEVER_ENDS) or (lowered.endswith(MAYBE_ENDS) and not following.isupper()):
                continue                                   # "8 a.m. to": wait for more text
            out.append(candidate)
            start = match.end()
        self.buffer = self.buffer[start:]
        return out

    def flush(self) -> str:
        rest, self.buffer = self.buffer.strip(), ""
        return rest
