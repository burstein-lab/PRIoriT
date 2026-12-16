"""
The configured estimator: `get_main_tuned_lgbm` is the model that ships.
"""

import lightgbm as lgb


def get_main_tuned_lgbm(jobs: int = 32) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.19416,
        num_leaves=265,
        max_depth=11,
        min_child_samples=50,
        colsample_bytree=0.564672,
        class_weight="balanced",
        is_unbalance=False,
        n_jobs=jobs,
    )
