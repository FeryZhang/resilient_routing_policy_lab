# Methodology

## Objective

The objective is to evaluate whether a lightweight adaptive routing-recovery policy selector can reduce transient network-recovery risk after failures, congestion, and demand surges.

## Synthetic event design

Each synthetic event represents a network disruption or stress condition. The generator creates event-level features:

- `network_size`: approximate number of network nodes.
- `failure_ratio`: share of links or paths affected by disruption.
- `traffic_surge`: demand shock intensity.
- `congestion_intensity`: baseline congestion severity.
- `topology_centralization`: whether the topology depends on a few central links or nodes.
- `link_diversity`: availability of alternative paths.
- `prior_instability`: recent tendency toward route oscillation or unstable recovery.

The project uses synthetic data because it enables reproducible experiments without relying on proprietary network telemetry.

## Candidate policies

The simulator evaluates four candidate policies:

1. `shortest_path_recompute`: fixed shortest-path recomputation.
2. `stability_weighted_reroute`: favors routes expected to be less oscillatory.
3. `load_balanced_reroute`: favors reduced congestion and distributed load.
4. `hybrid_risk_aware`: balances convergence time, packet loss, instability, and overhead.

## Baseline method

The baseline applies `shortest_path_recompute` to every event. This represents a simple static response that does not adapt to event context.

## Improved method

The improved method uses a contextual policy-selection approach:

1. Train one risk-prediction model per candidate policy.
2. Predict each policy's risk under a new event context.
3. Select the policy with the lowest predicted risk.
4. Evaluate selected outcomes on held-out event IDs.

This design is inspired by reinforcement learning because the selected policy is an action and the negative composite risk score can be interpreted as reward. The implementation remains lightweight by using supervised reward modeling rather than a heavy neural RL stack.

## Evaluation metrics

The primary outcome is composite routing-recovery risk:

```text
risk_score = 0.45 * convergence_time
           + 0.30 * packet_loss
           + 0.15 * instability
           + 0.10 * control_overhead
```

Secondary metrics include mean and 90th percentile values for:

- convergence time
- packet loss
- instability
- control overhead

## Reproducibility

The experiment uses fixed random seeds and event-level train/test splitting. Event-level splitting prevents policy rows for the same event from appearing in both train and test sets.
