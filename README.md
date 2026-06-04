# Resilient Routing Policy Lab

A lightweight research prototype for evaluating adaptive routing recovery policies under failures, congestion, and traffic surges in large-scale communication networks.

## Project overview

Modern digital infrastructure depends on fast and stable routing convergence after link failures, congestion events, and demand spikes. Slow convergence can increase latency, create transient packet loss, and reduce service reliability for cloud platforms, public-sector digital services, transportation systems, emergency communications, and other critical networked systems.

This repository implements a reproducible Python prototype that simulates network events and compares:

1. **Baseline method:** a fixed shortest-path recomputation policy that mimics a conventional static routing response.
2. **Improved method:** a lightweight adaptive policy selector that learns which recovery strategy is most suitable for each network event context.

The project avoids heavy deep learning frameworks so it can run on a standard laptop within a few minutes.

## Research problem

Can a lightweight adaptive policy-selection model improve post-event routing recovery by reducing convergence time, packet-loss risk, and instability compared with a fixed shortest-path baseline under realistic synthetic network disruption scenarios?

## Why the topic matters

Large-scale networks must remain reliable during faults, congestion, and sudden traffic changes. Even when final routes are eventually correct, the transient convergence period can cause packet drops, oscillations, and service degradation. Improving routing recovery is relevant to resilient cloud infrastructure, government digital services, public safety communications, and national-scale cyber-physical systems.

## Repository structure

```text
resilient_routing_policy_lab/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    __init__.py
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the full experiment:

```bash
python experiments/run_experiment.py
```

Run tests:

```bash
python -m pytest tests -q
```

## Methodology summary

The prototype generates synthetic network events with features including topology size, link failure ratio, traffic surge level, congestion intensity, topology centralization, link diversity, and prior instability. Each event is evaluated under multiple candidate recovery policies:

- `shortest_path_recompute`
- `stability_weighted_reroute`
- `load_balanced_reroute`
- `hybrid_risk_aware`

The baseline always applies a fixed shortest-path recomputation strategy. The improved model uses a contextual reward-learning pipeline to select the recovery strategy expected to minimize a composite risk score:

```text
risk_score = 0.45 * convergence_time + 0.30 * packet_loss + 0.15 * instability + 0.10 * control_overhead
```

The model is intentionally lightweight: it trains separate regression models for candidate policies and selects the policy with the lowest predicted risk for each event.

## Example output

Typical console output includes:

```text
Baseline mean risk: 0.62
Adaptive mean risk: 0.48
Relative risk reduction: 22.5%
Baseline mean convergence time: 1.31
Adaptive mean convergence time: 1.04
Saved metrics to outputs/metrics_summary.csv
Saved figure to outputs/risk_comparison.png
```

Actual numbers may vary slightly depending on the random seed and local package versions.

## Limitations

This is a research prototype using synthetic data. It does not interact with live routers, SDN controllers, BGP feeds, or production telemetry. The policy model is designed for interpretability and reproducibility rather than maximum performance.

## Future work

Future extensions could connect the event generator to public network-topology datasets, add graph-based features, incorporate delayed feedback, evaluate safe exploration constraints, and compare against reinforcement learning or graph neural network methods.

## Disclaimer

This repository is a research prototype. It is intended to demonstrate a reproducible technical approach to adaptive routing-recovery analysis and should not be used as production network-control software.
