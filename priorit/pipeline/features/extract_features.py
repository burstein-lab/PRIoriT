from pathlib import Path
from typing import Optional

import pandas as pd

from priorit.pipeline.dataset import loci as dataset_loci
from priorit.pipeline.features import merge
from priorit.pipeline.features.extraction import dna_fold, gene_context, locus_dna
from priorit.pipeline.features.extraction import physicochemical, relaxase_context
from priorit.pipeline.features.extraction import sequence_features
from priorit.util import atomic, df_util, wrappers
from priorit.util import logger as util_logger

logger = util_logger.get_logger()

# The physicochemical and k-mer features are taken over three windows around the locus midpoint:
# the whole locus, and two asymmetric windows around the nic site.
PHYSICOCHEMICAL_WINDOWS = [
    {"before": None, "after": None, "name": None},
    {"before": 50, "after": 50, "name": "50_50"},
    {"before": 30, "after": 10, "name": "30_10"},
]


def _extract_physicochemical_attributes(dna_df: pd.DataFrame, dataset_name) -> list[pd.DataFrame]:
    physicochemical_dfs = []

    for attrs in PHYSICOCHEMICAL_WINDOWS:
        window_description = (
            f"{attrs['before']} bp before and {attrs['after']} bp after the window centre"
            if attrs["name"]
            else "whole window"
        )
        logger.info(f"{dataset_name}: Computing physicochemical attributes ({window_description})")

        phys_df = physicochemical.add_physicochemical_attr(
            dna_df,
            before=attrs["before"],
            after=attrs["after"],
            dna_field_name="locus_dna",
        )

        knc_df = physicochemical.add_knc_attr(
            dna_df,
            before=attrs["before"],
            after=attrs["after"],
            dna_field_name="locus_dna",
        )

        physicochemical_df = df_util.safe_join(
            phys_df, knc_df, left_df_name="phys_df", right_df_name="knc_df"
        )
        physicochemical_dfs.append(physicochemical_df)

    return physicochemical_dfs


def extract_samples_features(
    loci_df: pd.DataFrame, sequences_df: pd.DataFrame, genes_df: pd.DataFrame, dataset_name: str
) -> dict:
    logger.trace(f"Extracting samples features for dataset: {dataset_name}")

    logger.info(f"{dataset_name}: Extracting window DNA")
    loci_dna_df = locus_dna.enrich_sequences(loci_df, sequences_df)

    logger.info(f"{dataset_name}: Extracting gene context")
    gene_ctx_df, genes_features_df = gene_context.enrich_gene_context(loci_df, genes_df)

    logger.info(f"{dataset_name}: Extracting relaxase context")
    relaxase_annotations_df = relaxase_context.select_relaxase_machinery(genes_df)
    relaxase_ctx_df = relaxase_context.enrich_relaxase_context(loci_df, relaxase_annotations_df)

    physicochemical_dfs = _extract_physicochemical_attributes(loci_dna_df, dataset_name)

    logger.info(f"{dataset_name}: Folding window DNA")
    fold_df = dna_fold.add_dna_fold(loci_dna_df)

    logger.info(f"{dataset_name}: Extracting fold structure features")
    fold_features_df = dna_fold.add_dna_fold_features(loci_dna_df, fold_df)

    return {
        "dna": loci_dna_df,
        "physicochemical": physicochemical_dfs,
        "fold": fold_df,
        "fold_features": fold_features_df,
        "gene_ctx": gene_ctx_df,
        "gene_features": genes_features_df,
        "relaxase_ctx": relaxase_ctx_df,
    }


def extract_sequence_features(
    sequences_df: pd.DataFrame, genes_df: pd.DataFrame, dataset_name: str
) -> pd.DataFrame:
    logger.trace(f"Extracting sequences features for dataset: {dataset_name}")
    return sequence_features.add_sequence_features(sequences_df, genes_df)


def merge_features(
    features_dfs: dict,
    loci_df: pd.DataFrame,
    sequence_df: pd.DataFrame,
    genes_annotation_df: pd.DataFrame,
    sequence_features_df: pd.DataFrame,
    dataset_name: str,
) -> pd.DataFrame:
    # Add plasmids length
    logger.trace("Merging sequence information")
    sequence_df = sequence_df.rename(columns={"seq_len": "plasmid_len"})
    sequence_df = sequence_df.drop(columns=["seq_dna"])
    df = df_util.safe_join(
        loci_df, sequence_df, left_on="seq_id", left_df_name="loci_df", right_df_name="sequence_df"
    )

    # Prepare gene context
    gene_context_df = merge.merge_gene_context(
        features_dfs["gene_ctx"],
        genes_annotation_df,
        columns=30,
    )

    # Add physicochemical attributes
    logger.trace("Merging physicochemical features")
    for physicochemical_df in features_dfs["physicochemical"]:
        df = df_util.safe_join(
            df, physicochemical_df, left_df_name="loci_df", right_df_name="physicochemical_df"
        )

    # Merge features
    merges = [
        (features_dfs["fold"].drop(columns=["structure"]), "fold structure", None, "fold_df"),
        (features_dfs["fold_features"], "fold features", None, "fold_features_df"),
        (gene_context_df, "gene context", None, "gene_context_df"),
        (features_dfs["gene_features"], "genes features", None, "gene_features_df"),
        (features_dfs["relaxase_ctx"], "relaxase context", None, "relaxase_ctx_df"),
        (sequence_features_df, "plasmids wide features", "seq_id", "sequence_features_df"),
    ]

    for right_df, description, left_on, right_name in merges:
        logger.trace(f"Merging {description} for dataset {dataset_name}")
        df = df_util.safe_join(
            df, right_df, left_on=left_on, left_df_name="loci_df", right_df_name=right_name
        )

    return df


@wrappers.python_job
def extract_features(
    dbs_dir: Path | str,
    result_dir: Path | str,
    dataset_name: str,
    entry_size: int = 200,
    window_size: int = 40,
    max_seq_len: Optional[int] = None,
):
    """
    Build the feature table for one chunk of annotated plasmids.

    :param dbs_dir: Directory holding the chunk's seqs_db and genes_db parquet files.
    :param result_dir: Directory the feature table is written under, in a `features` subdirectory.
    :param dataset_name: Name of the chunk, used as the prefix of every file it owns.
    :param entry_size: Length of a locus.
    :param window_size: Step of the sliding window generating the loci.
    :param max_seq_len: Plasmids longer than this are excluded.
    """
    dbs_dir = Path(dbs_dir)
    result_dir = Path(result_dir)

    features_result_dir = result_dir / "features"
    features_result_dir.mkdir(parents=True, exist_ok=True)
    features_result_path = features_result_dir / f"{dataset_name}_features.parquet"
    if features_result_path.exists():
        logger.info(f"Reusing features of {dataset_name} from an earlier run")
        return

    sequences_df = pd.read_parquet(dbs_dir / f"{dataset_name}_seqs_db.parquet")
    genes_df = pd.read_parquet(dbs_dir / f"{dataset_name}_genes_db.parquet")

    logger.debug(f"Creating windows for dataset {dataset_name}")
    loci_df = dataset_loci.create_loci_set(sequences_df, entry_size, window_size, max_seq_len)
    logger.debug(f"Dataset {dataset_name} has {len(loci_df)} windows")

    if loci_df.empty:
        logger.warning(
            f"{dataset_name}: no windows, since sequences shorter than {entry_size} bp are "
            f"skipped; no features extracted"
        )
        return

    seq_ids_with_windows = set(loci_df["seq_id"])
    loci_df = loci_df[loci_df["seq_id"].isin(genes_df["seq_id"].unique())]
    seq_ids_without_genes = sorted(seq_ids_with_windows - set(loci_df["seq_id"]))
    if seq_ids_without_genes:
        shown_seq_ids = ", ".join(seq_ids_without_genes[:5])
        if len(seq_ids_without_genes) > 5:
            shown_seq_ids += ", ..."
        logger.warning(
            f"{dataset_name}: {len(seq_ids_without_genes)} sequence(s) have no predicted genes "
            f"and are not scored: {shown_seq_ids}"
        )
    genes_df = genes_df[genes_df["seq_id"].isin(loci_df["seq_id"].unique())]
    sequences_df = sequences_df[sequences_df.index.isin(loci_df["seq_id"].unique())]

    logger.info(
        f"Extracting features for {loci_df['seq_id'].nunique():,} sequences "
        f"({len(loci_df):,} windows)"
    )
    logger.info(f"{dataset_name}: Extracting sequence-wide features")
    sequence_features_df = extract_sequence_features(sequences_df, genes_df, dataset_name)
    features_dfs = extract_samples_features(loci_df, sequences_df, genes_df, dataset_name)
    logger.info(f"{dataset_name}: Merging features")
    dataset_features_df = merge_features(
        features_dfs, loci_df, sequences_df, genes_df, sequence_features_df, dataset_name
    )

    with atomic.atomic_output_path(features_result_path) as partial_path:
        dataset_features_df.to_parquet(partial_path)
