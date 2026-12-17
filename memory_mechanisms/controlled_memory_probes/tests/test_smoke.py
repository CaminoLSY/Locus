"""End-to-end smoke test for the controlled-memory-probes CLI."""
import json
import os
import subprocess
import sys
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parents[1]


def test_smoke_cli_produces_all_outputs(tmp_path):
    env = {**os.environ, "MPLBACKEND": "Agg"}
    proc = subprocess.run(
        [
            sys.executable, "-m", "controlled_memory_probes.cli",
            "--config", "configs/smoke.yaml",
            "--output", str(tmp_path),
            "--quiet",
        ],
        cwd=STUDY_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    for name in (
        "main_results.csv",
        "main_summary.csv",
        "scaling_results.csv",
        "scaling_summary.csv",
        "conflict_results.csv",
        "conflict_summary.csv",
        "summary.json",
        "manifest.json",
        "main_metrics.png",
        "scaling_d.png",
        "scaling_k.png",
        "conflict_sweep.png",
    ):
        assert (tmp_path / name).is_file(), name
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["study"] == "controlled_memory_probes"
    assert summary["n_keys"] == 6
    assert {row["model"] for row in summary["conflict"]} == {
        "gru", "linear_ungated", "linear_gated", "transformer"
    }
    assert {row["model"] for row in summary["main"]} == {
        "gru", "linear_ungated", "linear_gated", "transformer"
    }
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"] == "smoke.yaml"
