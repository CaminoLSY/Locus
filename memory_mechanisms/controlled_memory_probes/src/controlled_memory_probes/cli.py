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


NAVY = "#1B365D"
TEAL = "#2A7B6F"
AMBER = "#D49A2A"
TERRA = "#C85A32"
SLATE = "#7A869A"
INK = "#0F172A"
MUTED = "#64748B"
SPINE = "#475569"
GRID = "#E2E8F0"

MODEL_STYLE = {
    "transformer": ("Causal Transformer", NAVY, "-", "o", 2.2),
    "linear_gated": ("Linear attn + gate", TEAL, "-", "s", 2.0),
    "linear_ungated": ("Linear attn", AMBER, "--", "^", 1.9),
    "gru": ("GRU", SLATE, "-.", "D", 1.8),
}


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.85,
        "xtick.color": SPINE,
        "ytick.color": SPINE,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })


def _style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def _save_figures(main_summary: pd.DataFrame, scaling: pd.DataFrame, out_dir: Path,
                  scaling_steps: int = 100) -> None:
    _apply_style()
    ordered = main_summary.sort_values("exact_match_mean", ascending=True).reset_index(drop=True)
    y = np.arange(len(ordered))
    labels = [MODEL_STYLE.get(m, (m, NAVY, "-", "o", 1.8))[0] for m in ordered["model"]]
    bar_colors = [MODEL_STYLE.get(m, (m, NAVY, "-", "o", 1.8))[1] for m in ordered["model"]]

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), sharey=True, facecolor="#FFFFFF")
    for ax in axes:
        _style_axis(ax, grid_axis="x")

    axes[0].axvline(0.125, color=SLATE, linestyle="--", linewidth=0.95, zorder=1)
    axes[0].text(0.145, -0.50, "chance (0.125)", fontsize=8.2, color=MUTED)
    axes[0].barh(
        y, ordered["exact_match_mean"], xerr=ordered["exact_match_std"],
        height=0.54, color=bar_colors, alpha=0.90,
        error_kw={"ecolor": INK, "elinewidth": 1.1, "capsize": 3}, zorder=3,
    )
    for yi, mean_v, std_v in zip(y, ordered["exact_match_mean"], ordered["exact_match_std"]):
        x_pos = min(float(mean_v) + float(std_v) + 0.02, 1.01)
        axes[0].text(x_pos, yi, f"{mean_v:.3f}", va="center", ha="left", fontsize=8.8, color=INK, fontweight="bold")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9.5)
    axes[0].set_ylim(-0.65, len(ordered) - 0.35)
    axes[0].set_xlim(0.0, 1.14)
    axes[0].set_xlabel("Latest-Value Exact Match (higher is better)", fontsize=9.5, labelpad=6)
    axes[0].set_title("Recall on queried keys", loc="left", fontsize=10.5, fontweight="bold", pad=8)

    stale_colors = [TERRA if m == "linear_ungated" else (AMBER if m == "gru" else (TEAL if m == "linear_gated" else NAVY)) for m in ordered["model"]]
    axes[1].barh(
        y, ordered["stale_error_mean"], xerr=ordered["stale_error_std"],
        height=0.54, color=stale_colors, alpha=0.90,
        error_kw={"ecolor": INK, "elinewidth": 1.1, "capsize": 3}, zorder=3,
    )
    max_stale = max(float((ordered["stale_error_mean"] + ordered["stale_error_std"]).max()), 0.1)
    for yi, mean_v, std_v in zip(y, ordered["stale_error_mean"], ordered["stale_error_std"]):
        axes[1].text(float(mean_v) + float(std_v) + max_stale * 0.025, yi, f"{mean_v:.3f}", va="center", ha="left", fontsize=8.8, color=INK)
    axes[1].set_xlim(0.0, max_stale * 1.22)
    axes[1].set_xlabel("Stale-Read Error on overwritten keys (lower is better)", fontsize=9.5, labelpad=6)
    axes[1].set_title("Stale-value error rate", loc="left", fontsize=10.5, fontweight="bold", pad=8)

    n_seeds = int(ordered["n_seeds"].max()) if not ordered.empty else 3
    fig.suptitle(
        "Key-value overwrite probes in fixed-state baselines",
        x=0.015, ha="left", y=1.03, fontsize=11.5, fontweight="bold", color=INK,
    )
    fig.text(
        0.015, 0.96,
        f"Ordered by latest-value exact match · mean +/- SD ({n_seeds} seeds)",
        ha="left", fontsize=9, color=MUTED,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_dir / "main_metrics.png", dpi=240, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.14)
    plt.close(fig)

    if scaling.empty:
        return
    for axis_name, xlabel, title_sub, filename in [
        ("d", "State dimension d", "state dimension d", "scaling_d.png"),
        ("n_keys", "Number of keys K", "number of keys K", "scaling_k.png"),
    ]:
        subset = scaling[scaling["sweep"] == axis_name]
        if subset.empty:
            continue
        grouped = subset.groupby(["model", "axis_value"], as_index=False).agg(
            mean=("exact_match", "mean"), std=("exact_match", "std")
        ).fillna(0.0)
        n_seeds_axis = int(subset["seed"].nunique()) if "seed" in subset else 1
        fig, ax = plt.subplots(figsize=(7.4, 4.0), facecolor="#FFFFFF")
        _style_axis(ax, grid_axis="y")
        for model_name in ("transformer", "linear_gated", "linear_ungated", "gru"):
            group = grouped[grouped["model"] == model_name].sort_values("axis_value")
            if group.empty:
                continue
            label, color, ls, marker, lw = MODEL_STYLE.get(model_name, (model_name, NAVY, "-", "o", 1.8))
            ax.plot(
                group["axis_value"], group["mean"],
                label=label, color=color, linestyle=ls, linewidth=lw,
                marker=marker, markersize=5.5, markeredgecolor="#FFFFFF", markeredgewidth=0.7, zorder=3,
            )
            if (group["std"] > 0).any():
                ax.fill_between(
                    group["axis_value"], group["mean"] - group["std"], group["mean"] + group["std"],
                    color=color, alpha=0.12, zorder=2,
                )
        ax.set_xticks(sorted(grouped["axis_value"].unique()))
        ax.set_xlabel(xlabel, fontsize=9.5, labelpad=6)
        ax.set_ylabel("Latest-Value Exact Match", fontsize=9.5, labelpad=6)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(f"Recall scaling with {title_sub} ({n_seeds_axis} seeds, {scaling_steps} steps)", loc="left", fontsize=11, fontweight="bold", pad=22)
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.09), ncol=4, frameon=False, fontsize=8.5, columnspacing=1.0)
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=240, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.14)
        plt.close(fig)


def _save_conflict_figure(conflict: pd.DataFrame, out_dir: Path, steps: int = 200) -> None:
    if conflict.empty:
        return
    _apply_style()
    grouped = conflict.groupby(["model", "p_conflict"], as_index=False).agg(
        exact=("exact_match", "mean"),
        exact_std=("exact_match", "std"),
        stale=("stale_error", "mean"),
        stale_std=("stale_error", "std"),
    ).fillna(0.0)
    n_seeds_conflict = int(conflict["seed"].nunique()) if "seed" in conflict else 1
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), facecolor="#FFFFFF")
    for ax in axes:
        _style_axis(ax, grid_axis="y")

    p_ticks = sorted(grouped["p_conflict"].unique())
    for model_name in ("transformer", "linear_gated", "linear_ungated", "gru"):
        group = grouped[grouped["model"] == model_name].sort_values("p_conflict")
        if group.empty:
            continue
        label, color, ls, marker, lw = MODEL_STYLE.get(model_name, (model_name, NAVY, "-", "o", 1.8))
        axes[0].plot(
            group["p_conflict"], group["exact"],
            label=label, color=color, linestyle=ls, linewidth=lw,
            marker=marker, markersize=5.5, markeredgecolor="#FFFFFF", markeredgewidth=0.7, zorder=3,
        )
        axes[1].plot(
            group["p_conflict"], group["stale"],
            label=label, color=color, linestyle=ls, linewidth=lw,
            marker=marker, markersize=5.5, markeredgecolor="#FFFFFF", markeredgewidth=0.7, zorder=3,
        )
        if (group["exact_std"] > 0).any():
            axes[0].fill_between(
                group["p_conflict"], group["exact"] - group["exact_std"], group["exact"] + group["exact_std"],
                color=color, alpha=0.12, linewidth=0, zorder=2,
            )
        if (group["stale_std"] > 0).any():
            axes[1].fill_between(
                group["p_conflict"], group["stale"] - group["stale_std"], group["stale"] + group["stale_std"],
                color=color, alpha=0.12, linewidth=0, zorder=2,
            )

    ungated = grouped[grouped["model"] == "linear_ungated"].sort_values("p_conflict")
    if len(ungated) >= 2 and float(ungated.iloc[-1]["p_conflict"]) >= 0.45:
        ex0 = float(ungated.iloc[0]["exact"])
        ex_last = float(ungated.iloc[-1]["exact"])
        if ex0 - ex_last > 0.08:
            axes[0].annotate(
                f"{ex0:.2f} -> {ex_last:.2f}\nwithout gate",
                xy=(float(ungated.iloc[-1]["p_conflict"]), ex_last),
                xytext=(float(ungated.iloc[-1]["p_conflict"]) - 0.16, max(0.45, ex_last - 0.22)),
                fontsize=8.5, color="#92620A", fontweight="medium",
                arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.0, "shrinkA": 2, "shrinkB": 5},
                zorder=4,
            )

    axes[0].set_xlabel("Overwrite rate (p_conflict)", fontsize=9.5, labelpad=6)
    axes[0].set_ylabel("Latest-Value Exact Match", fontsize=9.5, labelpad=6)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_title("Recall under key overwrites", loc="left", fontsize=10.5, fontweight="bold", pad=8)

    axes[1].set_xlabel("Overwrite rate (p_conflict)", fontsize=9.5, labelpad=6)
    axes[1].set_ylabel("Stale-Read Error", fontsize=9.5, labelpad=6)
    axes[1].set_ylim(-0.02, max(0.50, float(grouped["stale"].max()) * 1.12))
    axes[1].set_title("Stale-value error growth", loc="left", fontsize=10.5, fontweight="bold", pad=8)

    for ax in axes:
        ax.set_xticks(p_ticks)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=4, frameon=False, fontsize=9, columnspacing=1.2)
    fig.suptitle(
        f"Effect of overwrite rate on fixed-state memory ({n_seeds_conflict} seeds, {steps} steps)",
        x=0.015, ha="left", y=1.03, fontsize=11.5, fontweight="bold", color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(out_dir / "conflict_sweep.png", dpi=240, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.14)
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
        _save_figures(
            main_summary,
            pd.concat(scaling_frames, ignore_index=True) if scaling_frames else pd.DataFrame(),
            out_dir,
            scaling_steps=int(scaling_cfg.get("steps", 100)),
        )
        _save_conflict_figure(
            pd.concat(conflict_frames, ignore_index=True) if conflict_frames else pd.DataFrame(),
            out_dir,
            steps=int(conflict_cfg.get("steps", 200)),
        )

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
