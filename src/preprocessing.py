"""Preprocessing utilities for routing event data."""

from __future__ import annotations

from typing import List, Tuple
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS: List[str] = [
    "network_size",
    "failure_ratio",
    "traffic_surge",
    "congestion_intensity",
    "topology_centralization",
    "link_diversity",
    "prior_instability",
]

TARGET_COLUMN = "risk_score"


def event_level_split(df: pd.DataFrame, test_size: float = 0.30, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split by event_id so policy rows for an event never leak across splits."""

    event_ids = df["event_id"].drop_duplicates()
    train_ids, test_ids = train_test_split(event_ids, test_size=test_size, random_state=random_state)
    train_df = df[df["event_id"].isin(train_ids)].reset_index(drop=True)
    test_df = df[df["event_id"].isin(test_ids)].reset_index(drop=True)
    return train_df, test_df


def policy_table(df: pd.DataFrame, policy: str) -> pd.DataFrame:
    """Return rows associated with a single routing policy."""

    return df[df["policy"] == policy].reset_index(drop=True)
