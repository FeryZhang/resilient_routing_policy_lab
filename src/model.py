"""Adaptive routing recovery model.

The model is a contextual policy selector: it learns a separate risk predictor for each
candidate policy and chooses the policy with the lowest predicted risk for each event.
This is reinforcement-learning-inspired because actions are routing policies and the
negative risk score acts as the reward signal, but the implementation remains small,
interpretable, and laptop-friendly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from .data_generator import POLICIES
from .preprocessing import FEATURE_COLUMNS, TARGET_COLUMN, policy_table


@dataclass
class AdaptivePolicySelector:
    """Learn per-policy risk predictors and select the lowest-risk policy."""

    random_state: int = 42
    model_type: str = "gradient_boosting"
    models: Dict[str, object] = field(default_factory=dict)
    validation_mae_: Dict[str, float] = field(default_factory=dict)

    def _new_model(self):
        if self.model_type == "random_forest":
            return RandomForestRegressor(
                n_estimators=120,
                max_depth=8,
                min_samples_leaf=5,
                random_state=self.random_state,
            )
        return GradientBoostingRegressor(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=3,
            random_state=self.random_state,
        )

    def fit(self, train_df: pd.DataFrame) -> "AdaptivePolicySelector":
        """Fit one model per candidate policy."""

        self.models.clear()
        self.validation_mae_.clear()
        for policy in POLICIES:
            subset = policy_table(train_df, policy)
            X = subset[FEATURE_COLUMNS]
            y = subset[TARGET_COLUMN]
            model = self._new_model()
            model.fit(X, y)
            preds = model.predict(X)
            self.models[policy] = model
            self.validation_mae_[policy] = float(mean_absolute_error(y, preds))
        return self

    def predict_policy_risks(self, event_df: pd.DataFrame) -> pd.DataFrame:
        """Predict risk for every policy for each unique event."""

        if not self.models:
            raise RuntimeError("AdaptivePolicySelector must be fitted before prediction.")

        events = event_df.drop_duplicates("event_id")[ ["event_id"] + FEATURE_COLUMNS ].copy()
        records: List[dict] = []
        for policy, model in self.models.items():
            pred = model.predict(events[FEATURE_COLUMNS])
            temp = events[["event_id"]].copy()
            temp["policy"] = policy
            temp["predicted_risk"] = pred
            records.extend(temp.to_dict("records"))
        return pd.DataFrame(records)

    def select(self, event_df: pd.DataFrame) -> pd.DataFrame:
        """Select the predicted lowest-risk policy and attach observed outcomes."""

        pred_df = self.predict_policy_risks(event_df)
        idx = pred_df.groupby("event_id")["predicted_risk"].idxmin()
        choices = pred_df.loc[idx].rename(columns={"policy": "selected_policy"})
        merged = choices.merge(
            event_df,
            left_on=["event_id", "selected_policy"],
            right_on=["event_id", "policy"],
            how="left",
        )
        merged["method"] = "adaptive_contextual_policy_selector"
        return merged.reset_index(drop=True)

    def policy_importance(self) -> pd.DataFrame:
        """Return feature importances for policies where the estimator exposes them."""

        rows = []
        for policy, model in self.models.items():
            importances = getattr(model, "feature_importances_", None)
            if importances is None:
                continue
            for feature, value in zip(FEATURE_COLUMNS, importances):
                rows.append({"policy": policy, "feature": feature, "importance": float(value)})
        return pd.DataFrame(rows)
