"""Command-line entry point: runs the main baseline grid and K/d scaling curves."""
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
import numpy as np
import pandas as pd

from .config import load_config
from .train import train_single_run


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _run_grid(
    config: dict,
    models: list[str],
    seeds: list[int],
    n_keys: int,
    d: int,
    steps: int,
    p_conflict: float | None = None,
) -> pd.DataFrame:
    rows = []
    train_cfg = config["train"]
    conflict = float(config["task"]["p_conflict"]) if p_conflict is None else float(p_conflict)
    for model_name in models:
        for seed in seeds:
            row = train_single_run(
                model_name=model_name,
                seed=seed,
                n_keys=n_keys,
                n_values=int(config["n_values"]),
                p_conflict=conflict,
                d=d,
                steps=steps,
                batch_size=int(train_cfg["batch_size"]),
                lr=float(train_cfg["lr"]),
                train_samples=int(train_cfg["train_samples"]),
                eval_samples=int(train_cfg["eval_samples"]),
                n_heads=int(config["model"]["n_heads"]),
                n_layers=int(config["model"]["n_layers"]),
            )
            rows.append(row)
    return pd.DataFrame(rows)


def _aggregate(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    grouped = frame.groupby(keys, as_index=False).agg(
        exact_match_mean=("exact_match", "mean"),
        exact_match_std=("exact_match", "std"),
        stale_error_mean=("stale_error", "mean"),
        stale_error_std=("stale_error", "std"),
        n_seeds=("seed", "nunique"),
    )
    return grouped.fillna(0.0)


def _save_figures(main_summary: pd.DataFrame, scaling: pd.DataFrame, out_dir: Path) -> None:
    models = list(main_summary["model"])
    x = np.arange(len(models))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(x, main_summary["exact_match_mean"], yerr=main_summary["exact_match_std"], capsize=3, color="#4c72b0")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=15)
    axes[0].set_ylabel("Latest-Value Exact Match")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Latest-value recall (mean ± sd over seeds)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[1].bar(x, main_summary["stale_error_mean"], yerr=main_summary["stale_error_std"], capsize=3, color="#dd8452")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, rotation=15)
    axes[1].set_ylabel("Stale-Read Error")
    axes[1].set_title("Stale value readout on overwritten keys")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "main_metrics.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    if scaling.empty:
        return
    for axis_name, xlabel, filename in [("d", "state dimension d", "scaling_d.png"), ("n_keys", "number of keys K", "scaling_k.png")]:
        subset = scaling[scaling["sweep"] == axis_name]
        if subset.empty:
            continue
        grouped = subset.groupby(["model", "axis_value"], as_index=False).agg(
            mean=("exact_match", "mean"), std=("exact_match", "std")
        )
        fig, ax = plt.subplots(figsize=(7, 4))
        for model_name, group in grouped.groupby("model"):
            group = group.sort_values("axis_value")
            ax.plot(group["axis_value"], group["mean"], marker="o", label=model_name)
            ax.fill_between(group["axis_value"], group["mean"] - group["std"], group["mean"] + group["std"], alpha=0.15)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Latest-Value Exact Match")
        ax.set_ylim(0, 1)
        ax.set_title(f"Scaling with {xlabel}")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)


def _save_conflict_figure(conflict: pd.DataFrame, out_dir: Path) -> None:
    if conflict.empty:
        return
    grouped = conflict.groupby(["model", "p_conflict"], as_index=False).agg(
        exact=("exact_match", "mean"),
        stale=("stale_error", "mean"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for model_name, group in grouped.groupby("model"):
        group = group.sort_values("p_conflict")
        axes[0].plot(group["p_conflict"], group["exact"], marker="o", label=model_name)
        axes[1].plot(group["p_conflict"], group["stale"], marker="o", label=model_name)
    axes[0].set_xlabel("p_conflict")
    axes[0].set_ylabel("Latest-Value Exact Match")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_title("Recall vs overwrite rate")
    axes[1].set_xlabel("p_conflict")
    axes[1].set_ylabel("Stale-Read Error")
    axes[1].set_title("Stale reads vs overwrite rate")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "conflict_sweep.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run(config: dict, output_dir: str | None = None, config_path: str | None = None, verbose: bool = True) -> dict:
    out_dir = Path(output_dir or config["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    n_keys_main = int(config["task"]["n_keys"])
    d_main = int(config["model"]["d"])
    models = list(config["main"]["models"])
    steps_main = int(config["train"]["steps"])

    if verbose:
        print(f"Main grid: models={models}, seeds={config['main']['seeds']}, K={n_keys_main}, d={d_main}")
    main_df = _run_grid(config, models, list(config["main"]["seeds"]), n_keys_main, d_main, steps_main)
    main_df.to_csv(out_dir / "main_results.csv", index=False)
    main_summary = _aggregate(main_df, ["model"])
    main_summary.to_csv(out_dir / "main_summary.csv", index=False)

    scaling_frames = []
    scaling_cfg = config["scaling"]
    scaling_agg = pd.DataFrame()
    if scaling_cfg.get("enabled", True):
        scaling_steps = int(scaling_cfg["steps"])
        scaling_seeds = list(scaling_cfg["seeds"])
        d_frames = []
        for d_value in scaling_cfg["d_values"]:
            df = _run_grid(config, models, scaling_seeds, n_keys_main, int(d_value), scaling_steps)
            df["sweep"] = "d"
            df["axis_value"] = int(d_value)
            d_frames.append(df)
        k_frames = []
        for k_value in scaling_cfg["n_keys_values"]:
            df = _run_grid(config, models, scaling_seeds, int(k_value), d_main, scaling_steps)
            df["sweep"] = "n_keys"
            df["axis_value"] = int(k_value)
            k_frames.append(df)
        scaling_frames = d_frames + k_frames
        scaling = pd.concat(scaling_frames, ignore_index=True)
        scaling.to_csv(out_dir / "scaling_results.csv", index=False)
        scaling_agg = scaling.groupby(["sweep", "model", "axis_value"], as_index=False).agg(
            exact_match_mean=("exact_match", "mean"),
            exact_match_std=("exact_match", "std"),
            stale_error_mean=("stale_error", "mean"),
            stale_error_std=("stale_error", "std"),
        )
        scaling_agg.to_csv(out_dir / "scaling_summary.csv", index=False)

    conflict_frames = []
    conflict_cfg = config.get("conflict", {})
    conflict_agg = pd.DataFrame()
    if conflict_cfg.get("enabled", True):
        for p_value in conflict_cfg["values"]:
            df = _run_grid(
                config,
                models,
                list(conflict_cfg["seeds"]),
                n_keys_main,
                d_main,
                int(conflict_cfg["steps"]),
                p_conflict=float(p_value),
            )
            df["sweep"] = "conflict"
            df["axis_value"] = float(p_value)
            conflict_frames.append(df)
        conflict_df = pd.concat(conflict_frames, ignore_index=True)
        conflict_df.to_csv(out_dir / "conflict_results.csv", index=False)
        conflict_agg = conflict_df.groupby(["model", "p_conflict"], as_index=False).agg(
            exact_match_mean=("exact_match", "mean"),
            exact_match_std=("exact_match", "std"),
            stale_error_mean=("stale_error", "mean"),
            stale_error_std=("stale_error", "std"),
        )
        conflict_agg.to_csv(out_dir / "conflict_summary.csv", index=False)

    if config.get("save_figures", True):
        _save_figures(main_summary, pd.concat(scaling_frames, ignore_index=True) if scaling_frames else pd.DataFrame(), out_dir)
        _save_conflict_figure(pd.concat(conflict_frames, ignore_index=True) if conflict_frames else pd.DataFrame(), out_dir)

    summary = {
        "study": "controlled_memory_probes",
        "config": Path(config_path).name if config_path else "default",
        "n_keys": n_keys_main,
        "p_conflict": float(config["task"]["p_conflict"]),
        "d": d_main,
        "seeds": list(config["main"]["seeds"]),
        "main": main_summary.round(4).to_dict(orient="records"),
        "conflict": conflict_agg.round(4).to_dict(orient="records") if not conflict_agg.empty else [],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "study": "controlled_memory_probes",
        "config": Path(config_path).name if config_path else "default",
        "command": f"python -m controlled_memory_probes.cli --config {config_path or '<default>'}",
        "date_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _git_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch_version(),
        "seed": int(config["seed"]),
        "train": config["train"],
        "scaling": scaling_cfg,
        "conflict": conflict_cfg,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if verbose:
        print(main_summary.round(4).to_string(index=False))
        print(f"Saved outputs to: {out_dir}")
    return {"main": main_df, "main_summary": main_summary, "scaling": scaling_agg, "out_dir": out_dir}


def torch_version() -> str:
    import torch

    return torch.__version__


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
