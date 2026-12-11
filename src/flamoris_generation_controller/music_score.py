"""Provider-neutral immutable ABC revisions for editing and score-driven reruns.

No storage, parsing, conversion, transcription or execution authority. Callers
retain access checks and bind snapshots to their existing owned records.
"""

import hashlib
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def validate_abc_text(value: str) -> str:
    if not value.strip() or len(value) > 32768:
        raise ValueError("ABC score must be nonempty and bounded")
    try:
        size = len(value.encode("utf-8"))
    except UnicodeEncodeError:
        raise ValueError("Invalid Unicode ABC score") from None
    if size > 131072 or any(ord(c) < 32 and c not in "\n\t" or ord(c) == 127 for c in value):
        raise ValueError("ABC score contains unsupported characters or exceeds byte limit")
    if re.search(r"(?im)^\s*%%(?:include|abc-include|write|exec)\b", value):
        raise ValueError("External ABC directives are not supported")
    return value


class ABCScoreRevision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    abc: str = Field(strict=True)
    source: Literal["provided", "generated", "transcribed", "edited"]
    parent_sha256: str | None = Field(default=None, strict=True, pattern=r"^[0-9a-f]{64}$")

    @field_validator("abc")
    @classmethod
    def bounded_abc(cls, value):
        return validate_abc_text(value)

    @property
    def sha256(self) -> str:
        """Identity of exact UTF-8 score bytes; no newline/Unicode normalization."""
        return hashlib.sha256(self.abc.encode("utf-8")).hexdigest()

    def edit(self, abc: str) -> "ABCScoreRevision":
        return ABCScoreRevision(abc=abc, source="edited", parent_sha256=self.sha256)
