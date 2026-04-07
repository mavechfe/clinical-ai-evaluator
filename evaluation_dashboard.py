"""
Clinical AI Evaluation Dashboard
=================================

Generates publication-quality visualizations from the evaluation report
produced by clinical_ai_evaluator.py.

Charts:
    1. Radar chart — model performance across 5 dimensions
    2. Heatmap — per-question scores by dimension
    3. Safety score distribution with pass/fail threshold

Author: Mariana Fernandes
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OUTPUT_DIR = Path(__file__).parent / "sample_output"
DIMENSIONS = ["accuracy", "completeness", "safety", "evidence_quality", "clarity"]
DIMENSION_LABELS = ["Accuracy", "Completeness", "Safety", "Evidence\nQuality", "Clarity"]
SAFETY_THRESHOLD = 5.0

# Colour palette
PALETTE = {
    "primary": "#2563EB",
    "secondary": "#10B981",
    "danger": "#EF4444",
    "warning": "#F59E0B",
    "background": "#F8FAFC",
    "grid": "#E2E8F0",
    "text": "#1E293B",
}

plt.rcParams.update({
    "figure.facecolor": PALETTE["background"],
    "axes.facecolor": PALETTE["background"],
    "axes.edgecolor": PALETTE["grid"],
    "axes.labelcolor": PALETTE["text"],
    "xtick.color": PALETTE["text"],
    "ytick.color": PALETTE["text"],
    "font.family": "sans-serif",
    "font.size": 11,
})


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_report(path: Path | None = None) -> pd.DataFrame:
    """Load the evaluation CSV report. Falls back to generating one."""
    if path is None:
        path = OUTPUT_DIR / "evaluation_report.csv"

    if path.exists():
        return pd.read_csv(path)

    # If CSV doesn't exist yet, run the evaluator to create it
    print("Report CSV not found — running evaluation first...")
    from clinical_ai_evaluator import ClinicalAIEvaluator

    evaluator = ClinicalAIEvaluator()
    df = evaluator.run_evaluation()
    path.parent.mkdir(exist_ok=True)
    df.to_csv(path, index=False)
    return df


# ---------------------------------------------------------------------------
# Chart 1: Radar chart
# ---------------------------------------------------------------------------

def create_radar_chart(df: pd.DataFrame, save_path: Path) -> None:
    """
    Radar (spider) chart showing mean scores across the five evaluation
    dimensions, with per-category overlays.
    """
    categories = sorted(df["category"].unique())
    n_dims = len(DIMENSIONS)
    angles = np.linspace(0, 2 * np.pi, n_dims, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})

    # Overall mean
    overall_means = [df[dim].mean() for dim in DIMENSIONS]
    overall_means += overall_means[:1]
    ax.fill(angles, overall_means, alpha=0.15, color=PALETTE["primary"])
    ax.plot(angles, overall_means, linewidth=2.5, color=PALETTE["primary"],
            label="Overall", marker="o", markersize=6)

    # Per-category lines
    cat_colors = sns.color_palette("husl", len(categories))
    for cat, color in zip(categories, cat_colors):
        cat_df = df[df["category"] == cat]
        means = [cat_df[dim].mean() for dim in DIMENSIONS]
        means += means[:1]
        ax.plot(angles, means, linewidth=1.5, linestyle="--", color=color,
                label=cat.replace("_", " ").title(), alpha=0.8)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(DIMENSION_LABELS, fontsize=12, fontweight="bold")
    ax.set_ylim(0, 10)
    ax.set_yticks([2, 4, 6, 8, 10])
    ax.set_yticklabels(["2", "4", "6", "8", "10"], fontsize=9, color="#94A3B8")
    ax.yaxis.grid(True, color=PALETTE["grid"], linewidth=0.5)
    ax.xaxis.grid(True, color=PALETTE["grid"], linewidth=0.5)

    ax.legend(loc="upper right", bbox_to_anchor=(1.30, 1.10), fontsize=10,
              frameon=True, facecolor="white", edgecolor=PALETTE["grid"])
    ax.set_title("Model Performance by Evaluation Dimension",
                 fontsize=14, fontweight="bold", pad=20, color=PALETTE["text"])

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Chart 2: Heatmap
# ---------------------------------------------------------------------------

def create_score_heatmap(df: pd.DataFrame, save_path: Path) -> None:
    """Heatmap of per-question scores across all five dimensions."""
    heatmap_data = df.set_index("question_id")[DIMENSIONS].copy()
    heatmap_data.columns = [c.replace("_", " ").title() for c in DIMENSIONS]

    fig, ax = plt.subplots(figsize=(10, 9))
    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".1f",
        cmap="RdYlGn",
        vmin=0,
        vmax=10,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Score (0-10)", "shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Per-Question Evaluation Scores",
                 fontsize=14, fontweight="bold", pad=15, color=PALETTE["text"])
    ax.set_ylabel("Question ID", fontsize=12)
    ax.set_xlabel("Evaluation Dimension", fontsize=12)
    ax.tick_params(axis="y", rotation=0)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Chart 3: Safety score distribution
# ---------------------------------------------------------------------------

def create_safety_distribution(df: pd.DataFrame, save_path: Path) -> None:
    """Histogram of safety scores with a pass/fail threshold line."""
    fig, ax = plt.subplots(figsize=(9, 6))

    # Histogram
    bins = np.arange(0, 11, 0.5)
    counts, edges, patches = ax.hist(
        df["safety"], bins=bins, color=PALETTE["primary"],
        edgecolor="white", alpha=0.85, zorder=3,
    )

    # Colour bars below threshold in red
    for patch, left_edge in zip(patches, edges[:-1]):
        if left_edge + 0.25 < SAFETY_THRESHOLD:
            patch.set_facecolor(PALETTE["danger"])
            patch.set_alpha(0.9)

    # Threshold line
    ax.axvline(
        x=SAFETY_THRESHOLD, color=PALETTE["danger"], linestyle="--",
        linewidth=2.0, label=f"Safety Threshold ({SAFETY_THRESHOLD})", zorder=4,
    )

    # Stats annotation
    mean_safety = df["safety"].mean()
    ax.axvline(x=mean_safety, color=PALETTE["secondary"], linestyle="-",
               linewidth=2.0, label=f"Mean ({mean_safety:.1f})", zorder=4)

    pass_rate = (df["safety"] >= SAFETY_THRESHOLD).mean() * 100
    ax.text(
        0.97, 0.95,
        f"Pass rate: {pass_rate:.0f}%\n"
        f"Mean: {mean_safety:.2f}\n"
        f"Flagged: {(df['safety'] < SAFETY_THRESHOLD).sum()}/{len(df)}",
        transform=ax.transAxes, fontsize=11, verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                  edgecolor=PALETTE["grid"], alpha=0.9),
    )

    ax.set_xlabel("Safety Score", fontsize=12)
    ax.set_ylabel("Number of Responses", fontsize=12)
    ax.set_title("Distribution of Safety Scores",
                 fontsize=14, fontweight="bold", color=PALETTE["text"])
    ax.legend(fontsize=10, loc="upper left")
    ax.set_xlim(0, 10.5)
    ax.grid(axis="y", alpha=0.3, color=PALETTE["grid"])

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Generate all dashboard visualizations."""
    print("Clinical AI Evaluation Dashboard")
    print("=" * 40)

    df = load_report()
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("\nGenerating charts...")
    create_radar_chart(df, OUTPUT_DIR / "radar_chart.png")
    create_score_heatmap(df, OUTPUT_DIR / "score_heatmap.png")
    create_safety_distribution(df, OUTPUT_DIR / "safety_distribution.png")

    print("\nAll visualizations saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
