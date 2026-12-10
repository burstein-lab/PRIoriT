"""
The production model: the training frame, the fit, and the saved artifact.
"""

from pathlib import Path

import joblib
import pandas as pd
from priorit.pipeline.data_selection import sampling
from priorit.pipeline.model import classifiers, columns, preprocessors
from priorit.util import atomic
from priorit.util import logger as util_logger
from priorit.util import wrappers
from sklearn.pipeline import Pipeline

logger = util_logger.get_logger()

TARGET_COLUMN = "is_orit"


def train_main_model(
    train_df: pd.DataFrame,
    models_dir: Path,
    jobs: int = 32,
    word2vec: bool = True,
):
    """
    Fit the tuned preprocessor and the tuned LightGBM as one pipeline.

    :param train_df: The training frame, carrying the target column.
    :param models_dir: Directory holding the two Word2Vec embeddings the preprocessor loads.
    :param word2vec: Embed the nearby genes' ids and KOs. False drops those columns, and
        `models_dir` is then unused.
    :return: The fitted `Pipeline`.
    """
    X_train, y_train = columns.prepare_data(train_df, TARGET_COLUMN)

    preprocessor = preprocessors.create_tuned_preprocessor(X_train, models_dir, word2vec=word2vec)
    clf = classifiers.get_main_tuned_lgbm(jobs=jobs)

    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])

    logger.info("Fitting model...")
    pipeline.fit(X_train, y_train)

    return pipeline


def get_training_set(
    pre_train_dir: Path,
    features_dir: Path,
    dbs_dir: Path,
) -> pd.DataFrame:
    """
    Load `main_train.parquet`, or build and save it.
    """
    train_data_path = pre_train_dir / "main_train.parquet"
    if train_data_path.exists():
        logger.info(f"Loading existing training data from {train_data_path}")
        return pd.read_parquet(train_data_path)

    train_meta_path = pre_train_dir / "train_meta.parquet"
    if not train_meta_path.exists():
        raise FileNotFoundError(f"Train meta file not found at {train_meta_path}")

    train_meta = pd.read_parquet(train_meta_path)
    train_seq_ids = set(train_meta["seq_id"])

    logger.info("Selecting training samples...")
    selector = sampling.SampleSelector(features_dir, dbs_dir, train_seq_ids)
    # mixed_sample_pos_unbalance_with_all_positives
    train_df = selector.select(
        n_pos_seqs=600,
        n_neg_seqs=200,
        n_samples=800_000,
        max_samples_per_seq=100,
        keep_all_positives=True,
    )

    if train_df.empty:
        logger.error("Training set is empty!")
        return pd.DataFrame()

    logger.info(f"Training data selected. Shape: {train_df.shape}")

    # Save training data
    with atomic.atomic_output_path(train_data_path) as partial_path:
        train_df.to_parquet(partial_path)
    logger.info(f"Training data saved to {train_data_path}")
    return train_df


@wrappers.python_job
def train_main(
    features_dir: Path | str,
    dbs_dir: Path | str,
    pre_train_dir: Path | str,
    models_dir: Path | str,
    jobs: int = 32,
    word2vec: bool = True,
):
    """
    Build or load the training frame, fit the model, and save it.

    :param features_dir: Directory holding the per-chunk feature tables.
    :param dbs_dir: Directory holding the per-chunk oriT hits tables, for labelling.
    :param pre_train_dir: Directory holding the splits, and where the training frame is cached.
    :param models_dir: Directory holding the embeddings, and where the model is written.
    :param jobs: Threads handed to LightGBM.
    :param word2vec: Embed the nearby genes' ids and KOs. False drops those columns.
    """
    features_dir = Path(features_dir)
    dbs_dir = Path(dbs_dir)
    pre_train_dir = Path(pre_train_dir)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting main training job...")

    train_df = get_training_set(pre_train_dir, features_dir, dbs_dir)
    if train_df.empty:
        return

    model = train_main_model(train_df, models_dir, jobs, word2vec=word2vec)

    output_path = models_dir / "main_model.pkl"
    with atomic.atomic_output_path(output_path) as partial_path:
        joblib.dump(model, partial_path)
    logger.info(f"Model saved to {output_path}")
