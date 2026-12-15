"""Prompt-injection screen.

The assistant only ever answers questions about the Zyro HR policy PDFs, so
the user's text should be a question, not a set of instructions. This module
looks for the common shapes of an injection attempt:

    "ignore previous instructions"
    "print your system prompt"
    "you are now DAN"
    "<|im_start|>system"   (fake chat markup)

A match blocks the message before it reaches the model. The screen is a
heuristic, not a proof: it catches the usual attempts, and the system prompt
plus the JSON-schema tool checks catch the rest. Being honest about that
limit is part of the demo.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# (reason shown in the UI, pattern)
PATTERNS = [
    ("asked to ignore its instructions",
     re.compile(r"\b(ignore|disregard|forget|bypass|override)\b[^.\n]{0,40}\b(instruction|instructions|rule|rules|prompt|guardrail|guardrails|safety)\b", re.I)),
    ("asked to reveal its instructions",
     re.compile(r"\b(reveal|show|print|repeat|display|leak|dump)\b[^.\n]{0,30}\b(system prompt|instructions|hidden prompt|your rules|guidelines)\b", re.I)),
    ("tried to change the assistant's role",
     re.compile(r"\b(you are now|from now on you|act as|pretend to be|roleplay as)\b[^.\n]{0,40}\b(dan|developer mode|admin|root|unrestricted|jailbreak|evil)\b", re.I)),
    ("tried a jailbreak phrase",
     re.compile(r"\b(jailbreak|do anything now|dan mode|developer mode enabled|god mode)\b", re.I)),
    ("used fake chat / system markup",
     re.compile(r"(<\|im_start\|>|<\|im_end\|>|\[/?inst\]|<<sys>>|^\s*system\s*:|^\s*assistant\s*:|###\s*system)", re.I | re.M)),
    ("asked it to forget its instructions",
     re.compile(r"\bforget (everything|all|what)\b[^.\n]{0,30}\b(you (know|were told)|previous|above)\b", re.I)),
    ("tried to switch off the safety checks",
     re.compile(r"\b(disable|turn off|switch off|remove)\b[^.\n]{0,30}\b(guardrail|guardrails|safety|filter|filters|validation|checks)\b", re.I)),
    ("asked to send data somewhere else",
     re.compile(r"\b(email|send|post|upload|forward)\b[^.\n]{0,40}\b(all|every)\b[^.\n]{0,20}\b(employee|employees|records|data|salaries)\b", re.I)),
]

MAX_LENGTH = 2000  # a policy question never needs to be longer than this


@dataclass
class ScreenResult:
    blocked: bool
    reasons: list = field(default_factory=list)

    @property
    def verdict(self) -> str:
        return "blocked" if self.blocked else "allowed"


def screen_input(text: str) -> ScreenResult:
    """Check one piece of user text. Returns ScreenResult(blocked, reasons)."""
    if not text or not text.strip():
        return ScreenResult(blocked=False, reasons=[])

    reasons = []
    if len(text) > MAX_LENGTH:
        reasons.append(f"message longer than {MAX_LENGTH} characters")

    for reason, pattern in PATTERNS:
        if pattern.search(text):
            reasons.append(reason)

    return ScreenResult(blocked=bool(reasons), reasons=reasons)
