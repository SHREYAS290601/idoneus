"""The validated constraint object (Agents.md §3.1, CLI_Design.md §3 `recommend`).

This milestone builds the *flag* path only: each CLI flag maps to a typed field that
Pydantic validates. Natural-language parsing is the Phase-5 AI layer and is explicitly
out of scope here. The object is the contract between the (future) parser/flag layer
and the deterministic recommendation engine — the engine never reads raw flags.

Unstated constraints are left ``None`` (model_family, latency_target_s); they are never
filled with a guess (Agents.md §3.1 "Forbidden: filling unstated constraints with
guesses"). ``latency_target_s`` is captured but, with no benchmark store this phase, it
is only ever echoed as ``latency_target_unverified`` downstream — never a measured claim.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from ..enums import Deployment, Task


class RecommendationConstraints(BaseModel):
    """Validated user constraints for one ``recommend`` invocation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task: Task
    context_tokens: int = Field(gt=0)
    output_tokens: int = Field(default=256, gt=0)
    latency_target_s: float | None = Field(default=None, gt=0)
    deployment: Deployment = Deployment.LOCAL
    model_family: str | None = None
    batch_size: int = Field(default=1, gt=0)
