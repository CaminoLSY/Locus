"""Command-line entry point for logit-lens and attention diagnostics."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import load_config
from .diagnostics import aggregate_attention, intervention_curve, logit_lens_run
from .prompts import COLORS, NEUTRAL_PROMPTS, make_prompts
from .runtime import color_token_ids, load_runtime


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _save_figures(lens_df: pd.DataFrame, attention_df: pd.DataFrame,
                  intervention_df: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for condition, group in lens_df.groupby("condition"):
        group = group.sort_values("layer")
        ax.plot(group["layer"], group["accuracy"], marker="o", markersize=3, label=condition)
    ax.set_xlabel("layer")
    ax.set_ylabel("top-1 accuracy (candidate colors)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Logit-lens accuracy by layer")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "logit_lens.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    attention_df = attention_df.sort_values("layer")
    ax.plot(attention_df["layer"], attention_df["conflict_latest_mass"], marker="o", markersize=3, label="conflict: latest value")
    ax.plot(attention_df["layer"], attention_df["conflict_stale_mass"], marker="o", markersize=3, label="conflict: stale values")
    ax.plot(attention_df["layer"], attention_df["single_latest_mass"], marker="o", markersize=3, label="single: latest value")
    ax.set_xlabel("layer")
    ax.set_ylabel("attention mass from final token")
    ax.set_title("Attention to value tokens")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "attention_diagnostic.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(intervention_df["alpha"], intervention_df["accuracy"], marker="o")
    axes[0].set_xlabel("steering strength alpha")
    axes[0].set_ylabel("conflict accuracy")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_title("Attention-output steering: accuracy")
    axes[0].grid(alpha=0.3)
    axes[1].plot(intervention_df["alpha"], intervention_df["mean_kl"], marker="o", color="#dd8452")
    axes[1].set_xlabel("steering strength alpha")
    axes[1].set_ylabel("mean KL on neutral prompts")
    axes[1].set_title("Side effect on neutral next-token distribution")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "intervention.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run(config: dict, output_dir: str | None = None, config_path: str | None = None, verbose: bool = True) -> dict:
    out_dir = Path(output_dir or config["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    n_prompts = int(config["n_prompts"])
    conflict_records = make_prompts(n_prompts, int(config["n_updates"]), int(config["seed"]), "conflict")
    single_records = make_prompts(n_prompts, 1, int(config["seed"]) + 1, "single")
    neutral_prompts = NEUTRAL_PROMPTS[: int(config["n_neutral"])]
    all_texts = [r["user"] for r in conflict_records + single_records] + neutral_prompts + COLORS
    model, tokenizer, n_layers = load_runtime(config, all_texts)
    color_ids = color_token_ids(tokenizer)
    use_chat = bool(config["use_chat_template"]) and config["model_name"] != "tiny"

    all_per_record = []
    lens_frames = []
    attention_rows = []
    for records in (conflict_records, single_records):
        condition = records[0]["condition"]
        per_record, lens_rows, att_rows = logit_lens_run(
            model, records, tokenizer, use_chat, color_ids
        )
        for row in lens_rows:
            row["condition"] = condition
        lens_frames.extend(lens_rows)
        all_per_record.extend(per_record)
        attention_rows.extend(att_rows)

    lens_df = pd.DataFrame(lens_frames)[["condition", "layer", "accuracy", "target_prob"]]
    lens_df.to_csv(out_dir / "logit_lens_by_layer.csv", index=False)
    final_df = pd.DataFrame(all_per_record)
    final_summary = (
        final_df.groupby("condition", as_index=False)
        .agg(n=("correct", "count"), accuracy=("correct", "mean"), target_prob=("target_prob", "mean"))
    )
    final_summary.to_csv(out_dir / "final_accuracy.csv", index=False)
    attention_df = pd.DataFrame(aggregate_attention(attention_rows, ["conflict", "single"], n_layers))
    attention_df.to_csv(out_dir / "attention_by_layer.csv", index=False)

    configured_layer = config.get("layer")
    layer_index = int(round(0.75 * (n_layers - 1))) if configured_layer is None else int(configured_layer)
    layer_index = max(0, min(layer_index, n_layers - 1))
    intervention_df = pd.DataFrame(
        intervention_curve(
            model, conflict_records, neutral_prompts, tokenizer, use_chat, color_ids,
            layer_index=layer_index, alphas=[float(a) for a in config["alphas"]],
        )
    )
    intervention_df.to_csv(out_dir / "intervention_curve.csv", index=False)

    if config.get("save_figures", True):
        _save_figures(lens_df, attention_df, intervention_df, out_dir)

    import torch
    import transformers

    manifest = {
        "study": "logit_lens_and_attention_diagnostics",
        "config": Path(config_path).name if config_path else "default",
        "command": f"python -m logit_lens_and_attention_diagnostics.cli --config {config_path or '<default>'}",
        "date_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _git_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "model_name": config["model_name"],
        "n_layers": n_layers,
        "intervention_layer": layer_index,
        "seed": int(config["seed"]),
        "n_prompts": n_prompts,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if verbose:
        print(final_summary.round(4).to_string(index=False))
        print(intervention_df.round(4).to_string(index=False))
        print(f"Saved outputs to: {out_dir}")
    return {
        "final_summary": final_summary,
        "lens": lens_df,
        "attention": attention_df,
        "intervention": intervention_df,
        "out_dir": out_dir,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    run(config, output_dir=args.output, config_path=args.config, verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
