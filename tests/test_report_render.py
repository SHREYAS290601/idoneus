"""Reporter: deterministic Markdown, inline labels, verdict; optional AI paraphrase."""

from idoneus.core.ai.client import NullLLMClient
from idoneus.core.constraints.models import RecommendationConstraints
from idoneus.core.doctor.engine import diagnose
from idoneus.core.enums import Quantization, Runtime, Task
from idoneus.core.hardware.loader import load_hardware
from idoneus.core.metadata.loader import load_model
from idoneus.core.recommend.engine import recommend
from idoneus.core.report.render import build_report, paraphrase_report, to_markdown

HW = load_hardware("rtx_4090")


def _result(**kw):
    base = dict(task=Task.CODING, context_tokens=16384)
    base.update(kw)
    return recommend(RecommendationConstraints(**base), HW)


def test_report_has_top_rejected_assumptions_sections():
    report = build_report(_result())
    headings = [s.heading for s in report.sections]
    assert any(h.startswith("#1") for h in headings)
    assert "Rejected" in headings
    assert "Assumptions" in headings


def test_top_section_carries_a_verdict():
    report = build_report(_result())
    top = report.sections[0]
    assert any(c.backing == "rule:verdict" for c in top.claims)


def test_markdown_renders_inline_labels():
    md = to_markdown(build_report(_result(latency_target_s=10.0)))
    assert md.startswith("# Idoneus recommendation")
    assert "`[estimated]`" in md
    assert "`[derived_from_general_observation]`" in md  # the quality heuristic label


def test_markdown_is_deterministic():
    r = _result()
    assert to_markdown(build_report(r)) == to_markdown(build_report(r))


def test_doctor_section_included_when_provided():
    doc = diagnose(load_model("qwen2.5-coder-14b"), Quantization.GGUF_Q4,
                   Runtime.OLLAMA, load_hardware("rtx_3060"), 32768)
    report = build_report(_result(), doctor=doc)
    assert "Operational risks" in [s.heading for s in report.sections]


def test_none_feasible_renders_a_verdict():
    res = recommend(
        RecommendationConstraints(task=Task.CODING, context_tokens=200000,
                                  model_family="qwen"),
        HW,
    )
    md = to_markdown(build_report(res))
    assert "No feasible configuration" in md
    assert "no configuration fits" in md


def test_null_llm_paraphrase_is_a_noop():
    report = build_report(_result())
    same = paraphrase_report(report, NullLLMClient())
    assert to_markdown(same) == to_markdown(report)


def test_paraphrase_never_touches_decision_bearing_claims():
    # AI must not soften a verdict / fit decision / rejection reason (Agents.md §2/§6).
    class SofteningClient:
        def complete(self, prompt: str, system: str | None = None) -> str:
            return "it'll probably be totally fine"

    res = recommend(
        RecommendationConstraints(task=Task.CODING, context_tokens=200000,
                                  model_family="qwen"),  # forces rejections + no-feasible
        HW,
    )
    report = build_report(res)
    para = paraphrase_report(report, SofteningClient())
    for section in para.sections:
        for claim in section.claims:
            if (
                claim.backing.startswith(("rule:fit", "rule:verdict"))
                or claim.backing in {"model_weights_exceed_vram", "context_exceeds_model_max"}
            ):
                assert claim.text != "it'll probably be totally fine"


def test_stub_llm_paraphrase_preserves_labels():
    class UpperClient:
        def complete(self, prompt: str, system: str | None = None) -> str:
            return prompt.upper()

    from idoneus.core.report.render import _is_decision_bearing

    report = build_report(_result())
    para = paraphrase_report(report, UpperClient())
    # Labels/backings always preserved; non-decision claims are paraphrased, while
    # decision-bearing claims (fit/verdict/reasons) are left verbatim.
    changed = 0
    for orig_s, new_s in zip(report.sections, para.sections, strict=True):
        for orig_c, new_c in zip(orig_s.claims, new_s.claims, strict=True):
            assert new_c.label is orig_c.label
            assert new_c.backing == orig_c.backing
            if _is_decision_bearing(orig_c):
                assert new_c.text == orig_c.text  # untouched
            else:
                assert new_c.text == orig_c.text.upper()
                changed += 1
    assert changed > 0  # some claims were actually paraphrased
