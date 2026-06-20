"""CLI: profile + recommend (flags, --text, --json, exit codes), via CliRunner."""

import json
from unittest.mock import patch

import pytest
import yaml
from typer.testing import CliRunner

from idoneus.cli.app import app
from idoneus.core.enums import ConfidenceLabel, FitStatus, Quantization, ReasonCode, Runtime
from idoneus.core.metadata.loader import load_model
from idoneus.core.recommend.results import Candidate, CandidatePool
from idoneus.core.schemas import FitResult

runner = CliRunner()


class CannedLLM:
    def complete(self, prompt: str, system: str | None = None) -> str:
        return '{"task": "coding", "context_tokens": 8192, "model_family": "mistral"}'


@pytest.fixture(autouse=True)
def isolated_dirs(monkeypatch, tmp_path):
    # Never touch the real OS data/cache dirs.
    monkeypatch.setenv("IDONEUS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("IDONEUS_CACHE_DIR", str(tmp_path / "cache"))


# --------------------------------- profile ----------------------------------
def test_profile_vendored_gpu():
    res = runner.invoke(app, ["profile", "--gpu", "rtx_4090"])
    assert res.exit_code == 0
    assert "RTX 4090" in res.stdout
    assert "24 GB VRAM" in res.stdout
    assert "1008 GB/s" in res.stdout
    assert "FP8" in res.stdout


def test_profile_declared():
    res = runner.invoke(app, ["profile", "--gpu", "mine", "--vram", "16", "--ram", "32"])
    assert res.exit_code == 0
    assert "16 GB VRAM" in res.stdout


def test_profile_json():
    res = runner.invoke(app, ["profile", "--gpu", "rtx_4090", "--json"])
    assert res.exit_code == 0
    assert json.loads(res.stdout)["hardware_id"] == "rtx_4090"


def test_profile_apple_uses_unified_memory_label():
    res = runner.invoke(app, ["profile", "--gpu", "m3_max_36gb"])
    assert res.exit_code == 0
    assert "Apple M3 Max" in res.stdout
    assert "36 GB unified memory" in res.stdout
    assert "300 GB/s" in res.stdout
    assert "engine=metal_llama_cpp" in res.stdout
    assert "VRAM" not in res.stdout


def test_profile_no_hardware_exits_4():
    with patch("idoneus.cli.commands.profile.probe_hardware", return_value=None):
        res = runner.invoke(app, ["profile"])
    assert res.exit_code == 4


# -------------------------------- recommend ----------------------------------
def test_recommend_flags_success():
    res = runner.invoke(
        app,
        ["recommend", "--gpu", "rtx_4090", "--task", "coding", "--context", "16384"],
    )
    assert res.exit_code == 0
    assert "Idoneus recommendation" in res.stdout
    assert "Verdict:" in res.stdout
    assert "confidence:" in res.stdout


def test_recommend_json_is_valid():
    res = runner.invoke(
        app,
        ["recommend", "--gpu", "rtx_4090", "--task", "coding", "--context", "16384",
         "--json"],
    )
    assert res.exit_code == 0
    payload = json.loads(res.stdout)
    assert payload["status"] == "found"
    assert payload["top"]


def test_recommend_from_config_uses_config_hardware_and_family(tmp_path):
    path = tmp_path / "rec.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "model_id": "codellama-7b-instruct",
                "quant": "GGUF-Q4",
                "runtime": "Ollama",
                "hardware_id": "rx_7900_xtx",
                "context_tokens": 4096,
            }
        )
    )
    res = runner.invoke(app, ["recommend", "--config", str(path), "--task", "coding"])
    assert res.exit_code == 0
    assert "Idoneus recommendation — rx_7900_xtx" in res.stdout
    assert "codellama" in res.stdout


def test_recommend_apple_uses_unified_memory_and_no_vllm_top():
    res = runner.invoke(
        app,
        ["recommend", "--gpu", "m3_max_36gb", "--task", "coding", "--context", "16384"],
    )
    assert res.exit_code == 0
    assert "Unified memory" in res.stdout
    assert "    VRAM" not in res.stdout
    payload = runner.invoke(
        app,
        [
            "recommend",
            "--gpu",
            "m3_max_36gb",
            "--task",
            "coding",
            "--context",
            "16384",
            "--json",
        ],
    )
    assert payload.exit_code == 0
    data = json.loads(payload.stdout)
    assert data["top"]
    assert all(row["runtime"] != "vLLM" for row in data["top"])


def test_recommend_neutral_drops_verdict():
    res = runner.invoke(
        app,
        ["recommend", "--gpu", "rtx_4090", "--task", "coding", "--context", "16384",
         "--neutral"],
    )
    assert res.exit_code == 0
    assert "Verdict:" not in res.stdout


def test_recommend_none_feasible_exits_2():
    # qwen models in the wedge max out below 200k; this leaves nothing feasible.
    res = runner.invoke(
        app,
        ["recommend", "--gpu", "rtx_4090", "--task", "coding", "--context", "200000",
         "--model-family", "qwen"],
    )
    assert res.exit_code == 2


def test_recommend_requires_hardware():
    res = runner.invoke(app, ["recommend", "--task", "coding", "--context", "16384"])
    assert res.exit_code == 1


def test_recommend_requires_task_and_context():
    res = runner.invoke(app, ["recommend", "--gpu", "rtx_4090"])
    assert res.exit_code == 1


def test_recommend_text_without_model_exits_1():
    res = runner.invoke(
        app, ["recommend", "--gpu", "rtx_4090", "--text", "fast coding model 16k"]
    )
    assert res.exit_code == 1
    assert "natural-language" in res.stderr or "flags" in res.stderr


def test_recommend_text_with_configured_llm_parses():
    with patch("idoneus.cli.commands.recommend.resolve_llm_client", return_value=CannedLLM()):
        res = runner.invoke(
            app,
            ["recommend", "--gpu", "rtx_4090", "--text", "mistral coding at 8k"],
        )
    assert res.exit_code == 0
    assert "mistral-7b-instruct-v0.3" in res.stdout


def test_recommend_all_unknown_exits_3():
    # Evaluation §3: when every candidate is unknown metadata, recommend exits 3.
    model = load_model("qwen2.5-coder-14b")
    unknown_fit = FitResult(
        status=FitStatus.UNKNOWN,
        reason_codes=[ReasonCode.UNKNOWN_MODEL_METADATA],
        available_gib=24.0,
        confidence=ConfidenceLabel.UNKNOWN,
    )
    pool = CandidatePool(
        feasible=[],
        rejected=[
            Candidate(
                model=model,
                quant=Quantization.AWQ_4BIT,
                runtime=Runtime.VLLM,
                hardware_id="rtx_4090",
                context_tokens=16384,
                batch_size=1,
                fit=unknown_fit,
            ),
        ],
    )
    with patch(
        "idoneus.core.recommend.engine.generate_candidates", return_value=pool
    ):
        res = runner.invoke(
            app,
            ["recommend", "--gpu", "rtx_4090", "--task", "coding", "--context", "16384"],
        )
    assert res.exit_code == 3
    assert "No feasible configuration" in res.stdout
