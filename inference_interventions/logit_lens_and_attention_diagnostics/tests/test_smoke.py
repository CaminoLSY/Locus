"""End-to-end smoke test for the logit-lens diagnostic CLI."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

STUDY_ROOT = Path(__file__).resolve().parents[1]


def test_smoke_cli_produces_all_outputs(tmp_path):
    env = {**os.environ, "MPLBACKEND": "Agg", "HF_HUB_OFFLINE": "1"}
    proc = subprocess.run(
        [
            sys.executable, "-m", "logit_lens_and_attention_diagnostics.cli",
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
        "logit_lens_by_layer.csv",
        "final_accuracy.csv",
        "attention_by_layer.csv",
        "intervention_curve.csv",
        "manifest.json",
        "logit_lens.png",
        "attention_diagnostic.png",
        "intervention.png",
    ):
        assert (tmp_path / name).is_file(), name
    lens = pd.read_csv(tmp_path / "logit_lens_by_layer.csv")
    assert set(lens["condition"]) == {"conflict", "single"}
    assert lens["layer"].max() == 2
    final = pd.read_csv(tmp_path / "final_accuracy.csv")
    assert set(final["condition"]) == {"conflict", "single"}
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"] == "smoke.yaml"
    assert manifest["model_name"] == "tiny"
