# Example RunConfigs

Saved configs for `doctor`, `benchmark`, `compare`, and `report`. Each file is a
validated `RunConfig` (see `idoneus/cli/config.py`).

| File | Purpose |
|------|---------|
| `rtx4090-qwen14b-awq.yaml` | Clean 4090 coding pick at 16k — doctor exit 0; benchmark target once a runner exists |
| `rtx3060-qwen14b-gguf-ollama.yaml` | Long-context GGUF on Ollama — doctor surfaces blocking context-OOM risk (exit 2) |

See [`DEMO.md`](../DEMO.md) for the full offline walkthrough.
