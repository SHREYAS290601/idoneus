"""Pinned phrasing rules for the auditor (CLI_Design.md §4, Evaluation.md §2).

These are the test-locked vocabularies the auditor enforces so the two hard gates
(`unsupported_claim_rate = 0`, `report_factuality = 0`) are reproducible, not a matter of
taste. Changing one requires editing ``tests/test_audit_constants.py`` and the basis,
exactly like the feasibility/scoring constants (CLAUDE.md).
"""

from __future__ import annotations

import re

#: Phrases that overclaim or imply certainty Idoneus cannot back. Matched as
#: case-insensitive substrings. Basis: CLI_Design §4 / Architecture §15 / Evaluation §2
#: forbidden phrasings ("definitely", "best model", bare superlatives).
FORBIDDEN_PHRASES: tuple[str, ...] = (
    "definitely",
    "guaranteed",
    "best model",
    "fastest",
    "always",
)

#: Markers that signal an estimate is hedged (a range / approximation / explicit label).
#: A non-measured numeric claim must contain at least one. Basis: hedge-the-estimate
#: rule (CLAUDE.md #2). "estimate" also matches "estimated".
HEDGE_MARKERS: tuple[str, ...] = (
    "\u00b1",  # ±
    "\u2013",  # – (en dash range)
    "~",
    "estimate",
    "approximately",
    "range",
    "about",
    "up to",
)

#: Units whose presence next to a bare number signals a magnitude claim that must be
#: hedged unless it is measured. Ordered longest-first so the regex prefers "tokens/s"
#: over "s". Basis: the numeric claim types Idoneus emits (memory, throughput, latency).
UNIT_MARKERS: tuple[str, ...] = ("tokens/s", "tok/s", "GiB", "GB", "ms", "s")

#: A number immediately followed (optionally by one space) by a unit marker.
NUMBER_WITH_UNIT = re.compile(
    r"\d[\d.,]*\s?(?:" + "|".join(re.escape(u) for u in UNIT_MARKERS) + r")\b"
)
