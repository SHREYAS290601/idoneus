"""``idoneus test`` — live integration checks for real hardware and runtimes."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import typer

from ...core.benchmark.measure import MeasurementUnavailable
from ...core.benchmark.store import BenchmarkStore
from ...core.hardware.probe import probe_local_hardware
from ...paths import data_dir, sqlite_path
from ..app import ExitCode, app
from ..benchmark_run import execute_benchmark, format_benchmark_result
from ..hardware import probe_hardware, resolve_hardware
from ..runtime.measurer import resolve_measurer
from ..runtime.ollama import ollama_reachable

test_app = typer.Typer(
    help="Live integration checks (GPU probe, Ollama benchmarks, pytest suite).",
    no_args_is_help=True,
)
app.add_typer(test_app, name="test")


@test_app.command("env")
def test_env() -> None:
    """Check data dir, SQLite path, GPU probe, and Ollama reachability."""
    lines: list[str] = []
    ok = True

    ddir = data_dir()
    lines.append(f"data dir: {ddir} ({'writable' if _writable(ddir) else 'NOT writable'})")
    ok &= _writable(ddir)

    db = sqlite_path()
    lines.append(f"sqlite:   {db}")

    probed = probe_local_hardware()
    if probed is None:
        lines.append("gpu probe: unavailable (nvidia-smi missing or GPU outside wedge)")
        ok = False
    else:
        ram = f", {probed.ram_gb:.0f} GB RAM" if probed.ram_gb else ""
        memory = (
            f"{probed.memory_capacity_gib:.1f} GB unified memory"
            if probed.is_unified_memory
            else f"{probed.memory_capacity_gib:.1f} GB VRAM"
        )
        lines.append(
            f"gpu probe: {probed.name} · {memory}{ram} "
            f"→ {probed.hardware_id} (source=probed)"
        )

    ollama_ok = ollama_reachable()
    lines.append(f"ollama:    {'reachable' if ollama_ok else 'NOT reachable'}")
    if not ollama_ok:
        ok = False

    for line in lines:
        typer.echo(line)
    if not ok:
        raise typer.Exit(ExitCode.ENVIRONMENT)


@test_app.command("probe")
def test_probe(
    json_: bool = typer.Option(False, "--json", help="emit structured JSON"),
) -> None:
    """Run the local GPU probe (same path as ``idoneus profile`` without flags)."""
    hw = probe_hardware()
    if hw is None:
        typer.echo(
            "probe failed: nvidia-smi unavailable or GPU outside RTX 3060/3090/4090 wedge; "
            "use `idoneus profile --gpu rtx_4090`",
            err=True,
        )
        raise typer.Exit(ExitCode.ENVIRONMENT)
    if json_:
        from ..format import to_json

        typer.echo(to_json(hw))
    else:
        from ..format import format_profile

        typer.echo(format_profile(hw))


@test_app.command("benchmark")
def test_benchmark(
    config: Path = typer.Option(..., "--config", help="RunConfig YAML/JSON path"),
    measurer: str = typer.Option(
        "ollama",
        "--measurer",
        help="benchmark runner (default ollama for live testing)",
    ),
    context: int | None = typer.Option(None, "--context"),
    output_tokens: int | None = typer.Option(None, "--output-tokens"),
    batch_size: int | None = typer.Option(None, "--batch-size"),
) -> None:
    """Run a live benchmark and append a measured row (defaults to Ollama)."""
    try:
        active = resolve_measurer(measurer)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(ExitCode.USAGE) from exc

    store = BenchmarkStore()
    try:
        row_id = execute_benchmark(
            config,
            active,
            store,
            context=context,
            output_tokens=output_tokens,
            batch_size=batch_size,
        )
    except MeasurementUnavailable as exc:
        store.close()
        typer.echo(str(exc), err=True)
        raise typer.Exit(ExitCode.ENVIRONMENT) from exc
    except (OSError, ValueError) as exc:
        store.close()
        typer.echo(str(exc), err=True)
        raise typer.Exit(ExitCode.USAGE) from exc
    store.close()
    typer.echo(format_benchmark_result(row_id))


@test_app.command("calibrate")
def test_calibrate(
    gpu: str | None = typer.Option(
        None,
        "--gpu",
        help="hardware id (default: probed id, else rtx_4090)",
    ),
    config: list[Path] | None = typer.Option(
        None,
        "--config",
        help="RunConfig(s) to benchmark before calibrating",
    ),
    measurer: str = typer.Option("ollama", "--measurer"),
) -> None:
    """Benchmark wedge configs via Ollama, then learn a correction factor."""
    hw = resolve_hardware(gpu) or probe_hardware()
    target = gpu or (hw.hardware_id if hw else "rtx_4090")
    _run_live_calibrate(target, config, measurer)


def _run_live_calibrate(
    gpu: str,
    configs: list[Path] | None,
    measurer: str,
) -> None:
    from .calibrate import _DEFAULT_CALIBRATE_CONFIGS

    try:
        active = resolve_measurer(measurer)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(ExitCode.USAGE) from exc

    store = BenchmarkStore()
    paths = list(configs or [p for p in _DEFAULT_CALIBRATE_CONFIGS if p.is_file()])
    if not paths:
        store.close()
        typer.echo("no calibrate configs found; pass --config", err=True)
        raise typer.Exit(ExitCode.USAGE)

    for path in paths:
        typer.echo(f"benchmarking {path.name} …")
        try:
            execute_benchmark(path, active, store)
        except MeasurementUnavailable as exc:
            store.close()
            typer.echo(str(exc), err=True)
            raise typer.Exit(ExitCode.ENVIRONMENT) from exc
        except (OSError, ValueError) as exc:
            store.close()
            typer.echo(str(exc), err=True)
            raise typer.Exit(ExitCode.USAGE) from exc

    from ...core.calibrate.engine import CalibrationError
    from ...core.calibrate.engine import calibrate as run_calibrate

    try:
        cal = run_calibrate(store, gpu)
    except CalibrationError as exc:
        store.close()
        typer.echo(str(exc), err=True)
        raise typer.Exit(ExitCode.ENVIRONMENT) from exc
    store.close()
    typer.echo(
        f"Ran {len(paths)} config(s). learned correction_factor={cal.correction_factor:.3f} "
        f"(scope={cal.scope}, n={cal.n_samples}). {cal.notes}"
    )


@test_app.command("suite")
def test_suite(
    offline: bool = typer.Option(
        True,
        "--offline/--live",
        help="offline: pytest only; live: also run `test env` first",
    ),
) -> None:
    """Run the unit test suite (pytest). With ``--live``, preflight the environment."""
    if not offline:
        test_env()

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=str(Path(__file__).resolve().parents[3]),
        check=False,
    )
    if proc.returncode != 0:
        raise typer.Exit(ExitCode.ENVIRONMENT)


def _writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".idoneus_write_probe"
        probe.write_text("ok")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False
