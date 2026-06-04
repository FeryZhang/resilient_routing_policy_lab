"""Synthetic network event generator for routing-convergence experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import pandas as pd

POLICIES = [
    "shortest_path_recompute",
    "stability_weighted_reroute",
    "load_balanced_reroute",
    "hybrid_risk_aware",
]


@dataclass(frozen=True)
class GeneratorConfig:
    """Configuration for synthetic event generation."""

    n_events: int = 2500
    random_state: int = 42


def _policy_outcomes(features: Dict[str, float], rng: np.random.Generator) -> Dict[str, Dict[str, float]]:
    """Return simulated outcomes for all candidate routing-recovery policies.

    The formulas encode plausible relationships rather than production network physics:
    failures, traffic surges, congestion, and topology centralization increase recovery
    risk, while redundancy and link diversity reduce it.
    """

    failure = features["failure_ratio"]
    surge = features["traffic_surge"]
    congestion = features["congestion_intensity"]
    central = features["topology_centralization"]
    diversity = features["link_diversity"]
    prior = features["prior_instability"]
    size = features["network_size"] / 500.0

    base_pressure = 0.40 * failure + 0.25 * surge + 0.25 * congestion + 0.10 * central + 0.08 * size + 0.12 * prior
    redundancy_relief = 0.22 * diversity
    noise = lambda scale: rng.normal(0.0, scale)

    outcomes = {}
    for policy in POLICIES:
        if policy == "shortest_path_recompute":
            convergence = 0.65 + 1.20 * base_pressure - 0.25 * diversity + 0.20 * surge + noise(0.05)
            loss = 0.05 + 0.85 * failure + 0.55 * congestion + 0.25 * central - 0.25 * diversity + noise(0.03)
            instability = 0.10 + 0.75 * prior + 0.35 * central + 0.15 * surge + noise(0.03)
            overhead = 0.18 + 0.25 * size + 0.15 * failure + noise(0.02)
        elif policy == "stability_weighted_reroute":
            convergence = 0.72 + 0.85 * base_pressure - 0.20 * prior - 0.18 * diversity + noise(0.05)
            loss = 0.06 + 0.65 * failure + 0.45 * congestion + 0.18 * central - 0.20 * diversity + noise(0.03)
            instability = 0.06 + 0.35 * prior + 0.20 * central + 0.08 * surge + noise(0.025)
            overhead = 0.25 + 0.30 * size + 0.20 * central + noise(0.02)
        elif policy == "load_balanced_reroute":
            convergence = 0.70 + 0.90 * base_pressure - 0.35 * congestion - 0.18 * diversity + noise(0.05)
            loss = 0.04 + 0.45 * failure + 0.25 * congestion + 0.18 * surge - 0.32 * diversity + noise(0.03)
            instability = 0.09 + 0.55 * prior + 0.28 * central + 0.12 * failure + noise(0.025)
            overhead = 0.30 + 0.35 * size + 0.30 * congestion + noise(0.025)
        else:  # hybrid_risk_aware
            convergence = 0.75 + 0.72 * base_pressure - 0.24 * diversity - 0.12 * prior + noise(0.045)
            loss = 0.045 + 0.42 * failure + 0.30 * congestion + 0.13 * surge - 0.25 * diversity + noise(0.025)
            instability = 0.055 + 0.32 * prior + 0.18 * central + 0.06 * surge + noise(0.02)
            overhead = 0.34 + 0.32 * size + 0.18 * failure + 0.18 * congestion + noise(0.025)

        convergence = float(np.clip(convergence - redundancy_relief * 0.2, 0.05, 2.5))
        loss = float(np.clip(loss, 0.0, 1.0))
        instability = float(np.clip(instability, 0.0, 1.0))
        overhead = float(np.clip(overhead, 0.0, 1.0))
        risk = 0.45 * convergence + 0.30 * loss + 0.15 * instability + 0.10 * overhead
        outcomes[policy] = {
            "convergence_time": convergence,
            "packet_loss": loss,
            "instability": instability,
            "control_overhead": overhead,
            "risk_score": risk,
        }
    return outcomes


def generate_events(config: GeneratorConfig | None = None) -> pd.DataFrame:
    """Generate a long-format dataset with one row per event-policy pair."""

    config = config or GeneratorConfig()
    rng = np.random.default_rng(config.random_state)
    rows: List[Dict[str, float]] = []

    for event_id in range(config.n_events):
        network_size = rng.integers(80, 501)
        features = {
            "event_id": event_id,
            "network_size": float(network_size),
            "failure_ratio": float(rng.beta(2.0, 9.0)),
            "traffic_surge": float(rng.beta(2.5, 3.5)),
            "congestion_intensity": float(rng.beta(2.2, 4.0)),
            "topology_centralization": float(rng.beta(2.0, 3.0)),
            "link_diversity": float(rng.beta(3.0, 2.0)),
            "prior_instability": float(rng.beta(1.5, 5.0)),
        }
        outcomes = _policy_outcomes(features, rng)
        for policy, metrics in outcomes.items():
            row = dict(features)
            row.update({"policy": policy})
            row.update(metrics)
            rows.append(row)

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate_events()
    print(df.head())
    print(df.shape)
