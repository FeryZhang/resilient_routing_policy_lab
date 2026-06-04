# Limitations

This repository is intentionally designed as a focused research prototype. Its main limitations are:

1. **Synthetic data:** The event generator approximates plausible relationships but does not reproduce the full complexity of real routing protocols.
2. **No live network control:** The code does not connect to routers, SDN controllers, BGP sessions, or production telemetry.
3. **Simplified policy space:** Candidate policies are represented through simulated outcome functions rather than actual packet-level routing implementations.
4. **No graph neural model:** The prototype uses tabular event features to keep the repository lightweight and reproducible.
5. **No adversarial traffic model:** The current generator does not explicitly simulate malicious traffic, coordinated attacks, or advanced cascading failures.

## Future work

Potential extensions include:

- Integrating public network topology datasets.
- Adding graph-derived features such as betweenness centrality and path redundancy.
- Comparing against contextual bandits, Q-learning, or graph neural networks.
- Evaluating safe exploration constraints for high-risk network states.
- Testing with Mininet, ns-3, or SDN-controller traces.
- Adding explainability reports for selected recovery policies.
