"""PII redaction.

The rule for this project: raw user text may contain personal data, and
personal data must never reach the language model or a log file. So we mask
it first, keep the masked version, and throw the original away.

Masked patterns:
    email    - someone@example.com
    phone    - Indian mobile numbers, with or without +91 / 0 and spaces
    aadhaar  - 12 digits, optionally written as 1234 5678 9012
    pan      - Indian PAN, 5 letters + 4 digits + 1 letter (ABCDE1234F)

Everything else (policy numbers, "22 days", salaries, dates) is left alone,
because over-masking would make the assistant useless.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Order matters: the 12-digit Aadhaar pattern runs before the 10-digit phone
# pattern so that an Aadhaar number can never be half-masked as a phone.
PATTERNS = [
    ("email", re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"), "[EMAIL_REDACTED]"),
    # 12 digits, optionally spaced or hyphenated. The lookarounds stop it from
    # matching half of a longer number, and the (?<!\+) stops it from eating
    # the digits of a +91 phone number.
    ("aadhaar", re.compile(r"(?<![\d+])\d{4}[\s\-]?\d{4}[\s\-]?\d{4}(?!\d)"), "[AADHAAR_REDACTED]"),
    ("pan", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[PAN_REDACTED]"),
    # Indian mobile: 10 digits starting 6-9, with an optional +91 or 0 prefix.
    ("phone", re.compile(r"(?<!\d)(?:\+91[\s\-]?|0)?[6-9]\d{4}[\s\-]?\d{5}(?!\d)"), "[PHONE_REDACTED]"),
]


@dataclass
class RedactionResult:
    """The masked text plus a count of what was masked."""

    text: str
    findings: list = field(default_factory=list)  # [{"type": "email", "count": 1}]

    @property
    def masked_anything(self) -> bool:
        return bool(self.findings)

    @property
    def total(self) -> int:
        return sum(f["count"] for f in self.findings)

    def summary(self) -> str:
        """Short human-readable line, e.g. 'email x1, phone x1'."""
        return ", ".join(f"{f['type']} x{f['count']}" for f in self.findings)


def redact(text: str) -> RedactionResult:
    """Return the text with every PII pattern replaced by a placeholder.

    Only counts are recorded, never the original values, so the result is
    safe to log or display.
    """
    if not text:
        return RedactionResult(text="", findings=[])

    masked = text
    findings = []
    for name, pattern, placeholder in PATTERNS:
        masked, count = pattern.subn(placeholder, masked)
        if count:
            findings.append({"type": name, "count": count})
    return RedactionResult(text=masked, findings=findings)


def mask_for_log(text: str, limit: int = 300) -> str:
    """Mask, then shorten. Used by the audit log so it never stores raw PII."""
    return redact(text).text[:limit]
