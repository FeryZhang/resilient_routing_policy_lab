from src.data_generator import GeneratorConfig, generate_events, POLICIES
from src.preprocessing import event_level_split
from src.baseline import fixed_shortest_path_baseline
from src.model import AdaptivePolicySelector
from src.evaluation import compare_methods


def test_generator_shape_and_policies():
    df = generate_events(GeneratorConfig(n_events=20, random_state=1))
    assert df["event_id"].nunique() == 20
    assert set(df["policy"].unique()) == set(POLICIES)
    assert len(df) == 20 * len(POLICIES)
    assert df["risk_score"].between(0, 2.5).all()


def test_event_split_no_leakage():
    df = generate_events(GeneratorConfig(n_events=50, random_state=2))
    train_df, test_df = event_level_split(df, test_size=0.25, random_state=2)
    assert set(train_df["event_id"]).isdisjoint(set(test_df["event_id"]))


def test_adaptive_pipeline_runs():
    df = generate_events(GeneratorConfig(n_events=120, random_state=3))
    train_df, test_df = event_level_split(df, test_size=0.30, random_state=3)
    baseline = fixed_shortest_path_baseline(test_df)
    selector = AdaptivePolicySelector(random_state=3).fit(train_df)
    adaptive = selector.select(test_df)
    metrics = compare_methods(baseline, adaptive)
    assert metrics.shape[0] == 2
    assert adaptive["event_id"].nunique() == test_df["event_id"].nunique()
    assert adaptive["risk_score"].notna().all()
