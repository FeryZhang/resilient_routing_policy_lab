"""Evaluation metrics for routing recovery policies."""

from __future__ import annotations

import pandas as pd

METRIC_COLUMNS = ["risk_score", "convergence_time", "packet_loss", "instability", "control_overhead"]


def summarize(selected_df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Summarize selected policy outcomes."""

    summary = {"method": label, "n_events": selected_df["event_id"].nunique()}
    for col in METRIC_COLUMNS:
        summary[f"mean_{col}"] = float(selected_df[col].mean())
        summary[f"p90_{col}"] = float(selected_df[col].quantile(0.90))
    return pd.DataFrame([summary])


def compare_methods(baseline_df: pd.DataFrame, adaptive_df: pd.DataFrame) -> pd.DataFrame:
    """Compare baseline and adaptive selected outcomes."""

    base = summarize(baseline_df, "baseline")
    adap = summarize(adaptive_df, "adaptive")
    out = pd.concat([base, adap], ignore_index=True)
    base_risk = float(base["mean_risk_score"].iloc[0])
    adap_risk = float(adap["mean_risk_score"].iloc[0])
    reduction = (base_risk - adap_risk) / base_risk if base_risk else 0.0
    out["relative_mean_risk_reduction_vs_baseline"] = [0.0, reduction]
    return out


def policy_distribution(selected_df: pd.DataFrame) -> pd.DataFrame:
    """Return how often each policy is selected."""

    return (
        selected_df["selected_policy"]
        .value_counts(normalize=True)
        .rename_axis("selected_policy")
        .reset_index(name="share")
    )
