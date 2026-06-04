"""Visualization utilities for experiment outputs."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_risk_comparison(metrics_df: pd.DataFrame, output_path: str | Path) -> None:
    """Create a bar chart comparing mean risk scores."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ax = metrics_df.plot(kind="bar", x="method", y="mean_risk_score", legend=False)
    ax.set_title("Mean Composite Routing-Recovery Risk")
    ax.set_xlabel("Method")
    ax.set_ylabel("Mean risk score")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_policy_distribution(dist_df: pd.DataFrame, output_path: str | Path) -> None:
    """Create a bar chart of adaptive policy selection frequency."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ax = dist_df.plot(kind="bar", x="selected_policy", y="share", legend=False)
    ax.set_title("Adaptive Policy Selection Distribution")
    ax.set_xlabel("Selected policy")
    ax.set_ylabel("Share of test events")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
