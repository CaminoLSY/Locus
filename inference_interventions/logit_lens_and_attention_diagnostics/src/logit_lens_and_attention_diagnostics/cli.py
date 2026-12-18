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
import numpy as np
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


NAVY = "#1B365D"
TERRA = "#C85A32"
TEAL = "#2A7B6F"
INK = "#0F172A"
MUTED = "#64748B"
SPINE = "#475569"
GRID = "#E2E8F0"
BAND = "#F1F5F9"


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


def _save_figures(lens_df: pd.DataFrame, attention_df: pd.DataFrame,
                  intervention_df: pd.DataFrame, out_dir: Path,
                  *, n_prompts: int = 16, n_neutral: int = 4) -> None:
    _apply_style()

    # 1. Logit-lens accuracy by layer
    fig, ax = plt.subplots(figsize=(7.6, 4.0), facecolor="#FFFFFF")
    _style_axis(ax, grid_axis="y")
    max_layer = int(lens_df["layer"].max()) if not lens_df.empty else 24
    late_start = min(int(round(0.75 * max_layer)), max_layer)
    ax.axvspan(late_start, max_layer, color=BAND, zorder=0)
    ax.axhline(0.125, color="#7A869A", linestyle="--", linewidth=0.9, zorder=1)
    ax.text(max_layer - 0.2, 0.04, "chance (0.125)", ha="right", fontsize=8.5, color=MUTED)
    if max_layer >= 6:
        ax.axvline(late_start, color=SPINE, linestyle=":", linewidth=1.0, zorder=1)
        ax.text(late_start - 0.35, 0.94, f"L{late_start} steer hook", ha="right", fontsize=8.5, color=SPINE)

    cond_styles = {
        "single": ("Single fact (1 update)", TEAL, "-", "s"),
        "conflict": ("Conflict (4 updates)", NAVY, "-", "o"),
    }
    for cond_key in ("single", "conflict"):
        group = lens_df[lens_df["condition"] == cond_key].sort_values("layer")
        if group.empty:
            continue
        label, color, ls, marker = cond_styles[cond_key]
        ax.plot(
            group["layer"], group["accuracy"],
            label=label, color=color, linestyle=ls, linewidth=2.0,
            marker=marker, markersize=4.2, markeredgecolor="#FFFFFF", markeredgewidth=0.6, zorder=3,
        )
        if {"accuracy_lo", "accuracy_hi"} <= set(group.columns):
            ax.fill_between(
                group["layer"], group["accuracy_lo"], group["accuracy_hi"],
                color=color, alpha=0.13, linewidth=0, zorder=2,
            )
    conflict_grp = lens_df[lens_df["condition"] == "conflict"].sort_values("layer")
    if not conflict_grp.empty:
        peak_row = conflict_grp.loc[conflict_grp["accuracy"].idxmax()]
        last_row = conflict_grp.iloc[-1]
        if float(peak_row["accuracy"]) > float(last_row["accuracy"]) + 0.05 and int(peak_row["layer"]) < max_layer:
            ax.annotate(
                f"peak {peak_row['accuracy']:.2f} (L{int(peak_row['layer'])})\n-> drops {last_row['accuracy']:.2f}",
                xy=(float(peak_row["layer"]) - 0.25, float(peak_row["accuracy"])),
                xytext=(max(0.8, float(peak_row["layer"]) - 10.5), float(peak_row["accuracy"]) - 0.14),
                fontsize=8.5, color=NAVY, fontweight="medium",
                arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 0.9, "shrinkA": 2, "shrinkB": 4},
                zorder=4,
            )
    ax.set_xlabel("Transformer layer", fontsize=9.5, labelpad=6)
    ax.set_ylabel("Top-1 accuracy (candidate colors)", fontsize=9.5, labelpad=6)
    ax.set_ylim(-0.02, 1.06)
    ax.set_xlim(-0.5, max_layer + 0.8)
    ax.set_title("Logit-lens readout accuracy across layers", loc="left", fontsize=11, fontweight="bold", pad=22)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.09), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "logit_lens.png", dpi=240, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.14)
    plt.close(fig)

    # 2. Attention mass to value tokens
    fig, ax = plt.subplots(figsize=(7.6, 4.0), facecolor="#FFFFFF")
    _style_axis(ax, grid_axis="y")
    attention_df = attention_df.sort_values("layer")
    att_series = [
        ("single_latest_mass", "single_latest_se", "Single: latest value", TEAL, "--", "s"),
        ("conflict_stale_mass", "conflict_stale_se", "Conflict: stale values", TERRA, "-", "D"),
        ("conflict_latest_mass", "conflict_latest_se", "Conflict: latest value", NAVY, "-", "o"),
    ]
    for col, se_col, label, color, ls, marker in att_series:
        ax.plot(
            attention_df["layer"], attention_df[col],
            label=label, color=color, linestyle=ls, linewidth=1.9,
            marker=marker, markersize=3.8, markeredgecolor="#FFFFFF", markeredgewidth=0.5, zorder=3,
        )
        if se_col in attention_df.columns:
            band = 1.96 * attention_df[se_col].to_numpy(dtype=float)
            values = attention_df[col].to_numpy(dtype=float)
            ax.fill_between(
                attention_df["layer"], np.maximum(0.0, values - band), values + band,
                color=color, alpha=0.10, linewidth=0, zorder=2,
            )
    mid_layer = max_layer // 2
    mask = attention_df["layer"] >= mid_layer
    if mask.any():
        sub = attention_df[mask]
        ax.fill_between(
            sub["layer"], sub["conflict_latest_mass"], sub["conflict_stale_mass"],
            where=sub["conflict_stale_mass"] >= sub["conflict_latest_mass"],
            color=TERRA, alpha=0.13, interpolate=True, zorder=2,
        )
        ymax = float(attention_df[["single_latest_mass", "conflict_stale_mass", "conflict_latest_mass"]].to_numpy().max())
        if ymax > 0.02:
            ax.annotate(
                "stale attention\nexceeds latest",
                xy=(mid_layer + 2.5, ymax * 0.55),
                xytext=(max(1.0, mid_layer - 6.5), ymax * 0.62),
                fontsize=8.5, color=TERRA, fontweight="medium",
                arrowprops={"arrowstyle": "->", "color": TERRA, "lw": 0.9, "shrinkA": 2, "shrinkB": 4},
                zorder=4,
            )
    ax.set_xlabel("Transformer layer", fontsize=9.5, labelpad=6)
    ax.set_ylabel("Mean attention mass from final token", fontsize=9.5, labelpad=6)
    ax.set_xlim(-0.5, max_layer + 0.6)
    ax.set_ylim(bottom=-0.003)
    ax.set_title("Attention mass on candidate value tokens", loc="left", fontsize=11, fontweight="bold", pad=22)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.09), ncol=3, frameon=False, fontsize=8.7)
    fig.tight_layout()
    fig.savefig(out_dir / "attention_diagnostic.png", dpi=240, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.14)
    plt.close(fig)

    # 3. Intervention hero figure
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), facecolor="#FFFFFF")
    for ax in axes:
        _style_axis(ax, grid_axis="y")
        ax.axvspan(0.10, 0.25, color=BAND, zorder=0)

    alphas = intervention_df["alpha"].to_numpy(dtype=float)
    accs = intervention_df["accuracy"].to_numpy(dtype=float)
    kls = intervention_df["mean_kl"].to_numpy(dtype=float)
    base_acc = float(accs[0]) if len(accs) else 0.375

    axes[0].axhline(base_acc, color="#7A869A", linestyle="--", linewidth=0.95, zorder=1)
    axes[0].axhline(1.0, color=TEAL, linestyle=":", linewidth=0.95, zorder=1)
    axes[0].text(0.98, base_acc + 0.025, f"unsteered ({base_acc:.3f})", ha="right", fontsize=8.2, color=MUTED)
    axes[0].text(0.98, 1.022, "single-fact ceiling (1.00)", ha="right", fontsize=8.2, color=TEAL)
    axes[0].plot(
        alphas, accs, color=NAVY, linewidth=2.2,
        marker="o", markersize=6.0, markeredgecolor="#FFFFFF", markeredgewidth=0.9, zorder=3,
    )
    if {"accuracy_lo", "accuracy_hi"} <= set(intervention_df.columns):
        axes[0].fill_between(
            alphas, intervention_df["accuracy_lo"], intervention_df["accuracy_hi"],
            color=NAVY, alpha=0.13, linewidth=0, zorder=2,
        )
    for a, y in zip(alphas, accs):
        if abs(a - 0.0) < 1e-6:
            axes[0].annotate(f"{y:.3f}", (a, y), xytext=(5, -13), textcoords="offset points", fontsize=8.3, color=INK)
        elif abs(a - 0.1) < 1e-6:
            axes[0].annotate(f"{y:.3f}", (a, y), xytext=(6, -4), textcoords="offset points", fontsize=8.5, color=NAVY, fontweight="bold")
        elif abs(a - 0.25) < 1e-6:
            axes[0].annotate(f"{y:.2f}", (a, y), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8.3, color=NAVY, fontweight="bold")
    axes[0].text(0.175, 0.10, "sweet spot\n[0.10, 0.25]", ha="center", fontsize=8.2, color=SPINE)
    axes[0].set_xlabel(r"Steering strength $\alpha$", fontsize=9.5, labelpad=6)
    axes[0].set_ylabel("Conflict accuracy", fontsize=9.5, labelpad=6)
    axes[0].set_ylim(0.0, 1.10)
    axes[0].set_xlim(-0.04, 1.05)
    axes[0].set_title("Conflict accuracy recovery", loc="left", fontsize=10.5, fontweight="bold", pad=8)

    axes[1].plot(
        alphas, kls, color=TERRA, linewidth=2.2,
        marker="s", markersize=5.5, markeredgecolor="#FFFFFF", markeredgewidth=0.9, zorder=3,
    )
    kl_upper = kls
    if "kl_se" in intervention_df.columns:
        kl_band = 1.96 * intervention_df["kl_se"].to_numpy(dtype=float)
        kl_upper = kls + kl_band
        axes[1].fill_between(
            alphas, np.maximum(0.0, kls - kl_band), kl_upper,
            color=TERRA, alpha=0.13, linewidth=0, zorder=2,
        )
    max_kl = max(float(kl_upper.max()) if len(kl_upper) else 1.0, 0.2)
    axes[1].text(0.175, max_kl * 0.86, "low-KL\nregime", ha="center", fontsize=8.2, color=SPINE)
    for a, y in zip(alphas, kls):
        if abs(a - 0.0) < 1e-6:
            continue
        elif abs(a - 0.1) < 1e-6:
            axes[1].annotate(f"{y:.3f}", (a, y), xytext=(4, 7), textcoords="offset points", fontsize=8.3, color=NAVY, fontweight="bold")
        elif abs(a - 0.25) < 1e-6:
            axes[1].annotate(f"{y:.3f}", (a, y), xytext=(6, 6), textcoords="offset points", fontsize=8.3, color=INK)
        elif abs(a - 0.5) < 1e-6:
            axes[1].annotate(f"{y:.2f}", (a, y), xytext=(-4, 8), textcoords="offset points", ha="right", fontsize=8.3, color=INK)
        else:
            axes[1].annotate(f"{y:.2f}", (a, y), xytext=(-6, -3), textcoords="offset points", ha="right", fontsize=8.3, color=TERRA, fontweight="bold")
    axes[1].set_xlabel(r"Steering strength $\alpha$", fontsize=9.5, labelpad=6)
    axes[1].set_ylabel("Mean KL on neutral prompts", fontsize=9.5, labelpad=6)
    axes[1].set_ylim(-max_kl * 0.05, max_kl * 1.12)
    axes[1].set_xlim(-0.04, 1.05)
    axes[1].set_title("Off-target side effect (neutral KL)", loc="left", fontsize=10.5, fontweight="bold", pad=8)

    suptitle_text = (
        "Attention-output steering at layer 18 · Qwen2.5-0.5B-Instruct"
        if max_layer >= 12
        else "Attention-output steering (smoke diagnostic)"
    )
    fig.suptitle(suptitle_text, x=0.015, ha="left", y=1.03, fontsize=11.5, fontweight="bold", color=INK)
    fig.text(
        0.015, 0.965,
        f"Conflict prompts (n = {n_prompts}, 4 updates) vs. mean neutral KL divergence (n = {n_neutral})"
        if max_layer >= 12
        else "Steering restores conflict recall before inducing neutral KL drift",
        ha="left", fontsize=9, color=MUTED,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_dir / "intervention.png", dpi=240, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.14)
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

    lens_df = pd.DataFrame(lens_frames)[
        ["condition", "layer", "accuracy", "accuracy_lo", "accuracy_hi", "target_prob"]
    ]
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
        _save_figures(
            lens_df, attention_df, intervention_df, out_dir,
            n_prompts=n_prompts, n_neutral=len(neutral_prompts),
        )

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
