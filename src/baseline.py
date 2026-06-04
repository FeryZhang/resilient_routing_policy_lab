"""Baseline routing policy implementation."""

from __future__ import annotations

import pandas as pd

BASELINE_POLICY = "shortest_path_recompute"


def fixed_shortest_path_baseline(test_df: pd.DataFrame) -> pd.DataFrame:
    """Select the fixed shortest-path recomputation policy for every event."""

    selected = test_df[test_df["policy"] == BASELINE_POLICY].copy()
    selected["selected_policy"] = BASELINE_POLICY
    selected["method"] = "fixed_shortest_path_baseline"
    return selected.reset_index(drop=True)
