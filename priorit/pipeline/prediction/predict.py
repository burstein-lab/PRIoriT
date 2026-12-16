"""
Running the model: one fasta, or a whole directory of feature tables.
"""

from pathlib import Path
from typing import List, Optional

import joblib
import pandas as pd

from priorit.pipeline.annotation import annotate_fasta as annotation
from priorit.pipeline.features import extract_features as features
from priorit.pipeline.model import peaks
from priorit.util import logger as util_logger
from priorit.util.errors import PrioritError

logger = util_logger.get_logger()


def run_annotation(
    input_fasta: Path | str,
    artifacts_dir: Path | str,
    work_dir: Path | str,
    data_dir: Path | str,
    use_slurm: bool = True,
    prokka_conda_env: Optional[str] = None,
    hmmer_conda_env: Optional[str] = "hmmer_env",
    stock_prokka: bool = False,
    hmm_proteins_db_size: Optional[int] = None,
):
    """
    Annotate one fasta into `artifacts_dir/annotation`.

    :param use_slurm: Submit the annotation tools to the scheduler. The end-user tool passes
        False so a prediction runs on one machine.
    :param prokka_conda_env: Conda environment holding prokka. None takes it from PATH.
    :param hmmer_conda_env: Conda environment holding hmmsearch. None takes it from PATH;
    :param stock_prokka: Run bioconda's prokka rather than the lab's build through `qprokka`. The
        gene calls differ, because stock prodigal keeps the upstream gene-length constants.
    :param hmm_proteins_db_size: The hmmsearch -Z. None takes the number of prokka features in
        the fasta.
    """
    input_fasta = Path(input_fasta)
    artifacts_dir = Path(artifacts_dir)
    work_dir = Path(work_dir)
    data_dir = Path(data_dir)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    annotation_result_dir = artifacts_dir / "annotation"

    logger.info(f"Annotating {input_fasta.name}")
    annotation.annotate_fasta(
        input_fasta=input_fasta,
        work_dir=work_dir,
        data_dir=data_dir,
        result_dir=annotation_result_dir,
        use_blast_orit=False,
        use_slurm=use_slurm,
        prokka_conda_env=prokka_conda_env,
        hmmer_conda_env=hmmer_conda_env,
        stock_prokka=stock_prokka,
        hmm_proteins_db_size=hmm_proteins_db_size,
    )


def run_prediction(
    input_fasta: Path | str,
    artifacts_dir: Path | str,
    models_dir: Path | str,
    cross_strand_suppress: bool = False,
    threshold: float = 0.05,
    training_set_path: Path | str = None,
    jobs: int = 32,
    seq_ids_to_predict: List[str] = None,
    model_path: Optional[Path | str] = None,
    max_seq_len: Optional[int] = None,
) -> pd.DataFrame:
    """
    Score one fasta's features and return its peaks, extracting the features first if needed.

    :param training_set_path: Fit a model from this training set instead of loading
        `main_model.pkl`. Used by the external-validation evaluations.
    :param seq_ids_to_predict: Restrict prediction to these plasmids.
    :param model_path: The model to score with. None loads `main_model.pkl` from `models_dir`.
    :param max_seq_len: Sequences longer than this are not scored.
    :return: The surviving peaks, or an empty frame if the model could not be obtained.
    """
    input_fasta = Path(input_fasta)
    artifacts_dir = Path(artifacts_dir)
    models_dir = Path(models_dir)

    artifacts_dir.mkdir(parents=True, exist_ok=True)

    dataset_name = input_fasta.stem
    features_path = artifacts_dir / "features" / f"{dataset_name}_features.parquet"
    annotation_result_dir = artifacts_dir / "annotation"

    if not features_path.exists():
        # 2. Feature Extraction
        logger.info(f"Extracting features for {input_fasta.name}")
        dbs_dir = annotation_result_dir / "dbs"

        features.extract_features(
            dbs_dir=dbs_dir,
            result_dir=artifacts_dir,
            dataset_name=dataset_name,
            max_seq_len=max_seq_len,
        )
        if not features_path.exists():
            raise PrioritError(
                f"No sequence in {input_fasta.name} can be scored: each is either shorter than "
                f"one window, has no predicted genes, or was skipped for its length"
            )

    df = pd.read_parquet(features_path)

    if seq_ids_to_predict:
        logger.info(f"Filtering predictions for {len(seq_ids_to_predict)} seq_ids.")
        df = df[df["seq_id"].isin(seq_ids_to_predict)]

    # 4. Load Model and Predict
    if training_set_path:
        logger.info(f"Training model on {training_set_path}...")
        training_set_path = Path(training_set_path)
        if not training_set_path.exists():
            logger.error(f"Training set not found at {training_set_path}")
            return pd.DataFrame()
        train_df = pd.read_parquet(training_set_path)
        # Imported here rather than at module scope: it reaches xgboost and
        # imbalanced-learn through model.classifiers, which a prediction-only install does
        # not carry. Only the external-validation evaluations take this branch.
        from priorit.pipeline.training import main_model

        model = main_model.train_main_model(train_df, models_dir, jobs=jobs)
    else:
        logger.info("Scoring windows with the model")
        model_path = Path(model_path) if model_path is not None else models_dir / "main_model.pkl"
        if not model_path.exists():
            logger.error(f"Model not found at {model_path}")
            return pd.DataFrame()
        model = joblib.load(model_path)

    peaks_df = peaks.predict_peaks(
        model,
        df,
        score_threshold=threshold,
        cross_strand_suppress=cross_strand_suppress,
    )

    logger.info(
        f"Found {len(peaks_df)} oriT candidates in {input_fasta.name} at score threshold "
        f"{threshold}"
    )
    return peaks_df


def predict_fasta(
    input_fasta: Path | str,
    artifacts_dir: Path | str,
    models_dir: Path | str,
    data_dir: Path | str,
    work_dir: Path | str,
    cross_strand_suppress: bool = False,
    threshold: float = 0.05,
    training_set_path: Path | str = None,
    jobs: int = 32,
    seq_ids_to_predict: List[str] = None,
    use_slurm: bool = True,
    prokka_conda_env: Optional[str] = None,
    hmmer_conda_env: Optional[str] = "hmmer_env",
    stock_prokka: bool = False,
    hmm_proteins_db_size: Optional[int] = None,
    model_path: Optional[Path | str] = None,
    max_seq_len: Optional[int] = None,
) -> pd.DataFrame:
    """
    Annotate, extract features and predict for one fasta, skipping whatever already exists.

    Returns the peaks and writes no peaks file; a caller that wants them on disk saves them itself.

    :return: The surviving peaks.
    """
    input_fasta = Path(input_fasta)
    artifacts_dir = Path(artifacts_dir)

    dataset_name = input_fasta.stem
    features_path = artifacts_dir / "features" / f"{dataset_name}_features.parquet"

    if features_path.exists():
        logger.info(f"Reusing annotation and features of {input_fasta.name} from an earlier run")
    else:
        run_annotation(
            input_fasta,
            artifacts_dir,
            work_dir,
            data_dir,
            use_slurm=use_slurm,
            prokka_conda_env=prokka_conda_env,
            hmmer_conda_env=hmmer_conda_env,
            stock_prokka=stock_prokka,
            hmm_proteins_db_size=hmm_proteins_db_size,
        )
        seqs_db_path = artifacts_dir / "annotation" / "dbs" / f"{dataset_name}_seqs_db.parquet"
        if not seqs_db_path.exists():
            raise PrioritError(
                f"Annotation of {input_fasta.name} did not complete; the reason is logged above "
                f"and/or in the dependency tool logs in {Path(work_dir) / 'logs'}"
            )

    return run_prediction(
        input_fasta=input_fasta,
        artifacts_dir=artifacts_dir,
        models_dir=models_dir,
        cross_strand_suppress=cross_strand_suppress,
        threshold=threshold,
        training_set_path=training_set_path,
        jobs=jobs,
        seq_ids_to_predict=seq_ids_to_predict,
        model_path=model_path,
        max_seq_len=max_seq_len,
    )
