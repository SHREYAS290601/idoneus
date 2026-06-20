"""`doctor` operational risk checks — distinct from fit (Rule_Engine §6, Eval §3)."""

from idoneus.core.doctor import constants as dc
from idoneus.core.doctor.engine import diagnose
from idoneus.core.doctor.results import RiskName, RiskStatus
from idoneus.core.enums import Quantization, Runtime
from idoneus.core.hardware.loader import load_hardware
from idoneus.core.metadata.loader import load_model


def _find(result, name):
    return next(f for f in result.findings if f.name is name)


def test_thresholds_pinned():
    assert dc.DOCTOR_CONCURRENCY_BATCH == 4
    assert dc.DOCTOR_LOAD_MIN_CONTEXT == 512
    assert dc.OFFLOAD_RUNTIMES == frozenset({Runtime.OLLAMA, Runtime.LLAMA_CPP})
    assert dc.GPU_RESIDENT_QUANT is Quantization.AWQ_4BIT
    assert dc.GPU_RESIDENT_RUNTIME is Runtime.VLLM


def test_diagnose_returns_all_five_risks_once():
    res = diagnose(
        load_model("deepseek-r1-distill-qwen-7b"),
        Quantization.AWQ_4BIT,
        Runtime.VLLM,
        load_hardware("rtx_4090"),
        16384,
    )
    names = {f.name for f in res.findings}
    assert names == set(RiskName)
    assert len(res.findings) == 5


def test_load_passes_for_small_model_on_4090():
    res = diagnose(
        load_model("deepseek-r1-distill-qwen-7b"),
        Quantization.AWQ_4BIT,
        Runtime.VLLM,
        load_hardware("rtx_4090"),
        4096,
    )
    assert _find(res, RiskName.LOAD).status is RiskStatus.PASS


def test_context_oom_and_offload_are_flagged_distinctly():
    # 14B GGUF-Q4 on Ollama on a 12 GiB 3060 at 32k: the KV overruns headroom AND the
    # runtime will silently spill to RAM. These are two SEPARATE findings — operational
    # risk is not the same axis as the fit verdict (Eval §3).
    res = diagnose(
        load_model("qwen2.5-coder-14b"),
        Quantization.GGUF_Q4,
        Runtime.OLLAMA,
        load_hardware("rtx_3060"),
        32768,
    )
    context_oom = _find(res, RiskName.CONTEXT_OOM)
    offload = _find(res, RiskName.OFFLOAD)
    assert context_oom.status is RiskStatus.FAIL
    assert offload.status is RiskStatus.WARN
    # Distinct risks, distinct reasons.
    assert context_oom.name is not offload.name
    assert context_oom.reason != offload.reason
    assert offload.fix and context_oom.fix
    assert res.blocking  # the context-OOM fail is blocking


def test_apple_doctor_uses_unified_memory_copy():
    res = diagnose(
        load_model("qwen2.5-coder-32b"),
        Quantization.GGUF_Q5,
        Runtime.OLLAMA,
        load_hardware("m2_pro_16gb"),
        32768,
    )
    text = "\n".join(f.reason for f in res.findings)
    assert "unified" in text
    assert "VRAM" not in text


def test_offload_passes_for_vllm():
    # vLLM does not silently offload — it OOMs. So offload risk is a pass for vLLM.
    res = diagnose(
        load_model("qwen2.5-coder-14b"),
        Quantization.AWQ_4BIT,
        Runtime.VLLM,
        load_hardware("rtx_4090"),
        4096,
    )
    assert _find(res, RiskName.OFFLOAD).status is RiskStatus.PASS


def test_runtime_mismatch_warns_when_gpu_path_feasible():
    # GGUF on Ollama on a CUDA 4090 while AWQ-on-vLLM is feasible -> structural warn.
    res = diagnose(
        load_model("qwen2.5-coder-14b"),
        Quantization.GGUF_Q4,
        Runtime.OLLAMA,
        load_hardware("rtx_4090"),
        4096,
    )
    mismatch = _find(res, RiskName.RUNTIME_MISMATCH)
    assert mismatch.status is RiskStatus.WARN
    # It is a structural path observation, not a measured speed claim.
    assert "GPU-resident" in mismatch.reason


def test_runtime_mismatch_passes_for_vllm_path():
    res = diagnose(
        load_model("qwen2.5-coder-14b"),
        Quantization.AWQ_4BIT,
        Runtime.VLLM,
        load_hardware("rtx_4090"),
        4096,
    )
    assert _find(res, RiskName.RUNTIME_MISMATCH).status is RiskStatus.PASS


def test_concurrency_is_stricter_than_single_request():
    # qwen-14b AWQ vLLM on a 24 GiB 3090 fits at batch=1/16k, but batch=4 KV growth
    # pushes the estimate band over the limit — a risk a single-request fit hides.
    res = diagnose(
        load_model("qwen2.5-coder-14b"),
        Quantization.AWQ_4BIT,
        Runtime.VLLM,
        load_hardware("rtx_3090"),
        16384,
    )
    assert _find(res, RiskName.CONTEXT_OOM).status is RiskStatus.PASS
    # Concurrency at batch=4 is no longer a clean pass.
    assert _find(res, RiskName.CONCURRENCY).status in (RiskStatus.WARN, RiskStatus.FAIL)


def test_findings_labeled_estimated_never_measured():
    res = diagnose(
        load_model("qwen2.5-coder-14b"),
        Quantization.GGUF_Q4,
        Runtime.OLLAMA,
        load_hardware("rtx_3060"),
        32768,
    )
    assert all(f.confidence.value == "estimated" for f in res.findings)
