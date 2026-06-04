"""Run the reproducible routing policy experiment."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_generator import GeneratorConfig, generate_events
from src.preprocessing import event_level_split
from src.baseline import fixed_shortest_path_baseline
from src.model import AdaptivePolicySelector
from src.evaluation import compare_methods, policy_distribution
from src.visualization import plot_policy_distribution, plot_risk_comparison


def main() -> None:
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    df = generate_events(GeneratorConfig(n_events=3000, random_state=7))
    train_df, test_df = event_level_split(df, test_size=0.30, random_state=7)

    baseline_selected = fixed_shortest_path_baseline(test_df)

    selector = AdaptivePolicySelector(random_state=7, model_type="gradient_boosting")
    selector.fit(train_df)
    adaptive_selected = selector.select(test_df)

    metrics = compare_methods(baseline_selected, adaptive_selected)
    dist = policy_distribution(adaptive_selected)
    importances = selector.policy_importance()

    metrics.to_csv(output_dir / "metrics_summary.csv", index=False)
    dist.to_csv(output_dir / "adaptive_policy_distribution.csv", index=False)
    importances.to_csv(output_dir / "feature_importance.csv", index=False)

    plot_risk_comparison(metrics, output_dir / "risk_comparison.png")
    plot_policy_distribution(dist, output_dir / "policy_distribution.png")

    baseline_risk = metrics.loc[metrics["method"] == "baseline", "mean_risk_score"].iloc[0]
    adaptive_risk = metrics.loc[metrics["method"] == "adaptive", "mean_risk_score"].iloc[0]
    reduction = metrics.loc[metrics["method"] == "adaptive", "relative_mean_risk_reduction_vs_baseline"].iloc[0]

    print("Experiment complete")
    print(f"Baseline mean risk: {baseline_risk:.4f}")
    print(f"Adaptive mean risk: {adaptive_risk:.4f}")
    print(f"Relative risk reduction: {100 * reduction:.2f}%")
    print(f"Saved metrics to {output_dir / 'metrics_summary.csv'}")
    print(f"Saved figures to {output_dir}")


if __name__ == "__main__":
    main()
