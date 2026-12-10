"""
The files `priorit predict` writes for the user: predictions.tsv, sequences.tsv and run_info.json.
"""

from pathlib import Path

import pandas as pd

from priorit.util.bio import fasta_check

PREDICTION_COLUMNS = [
    "seq_id",
    "start",
    "end",
    "strand",
    "score",
    "relaxase_mobility_group",
    "relaxase_distance",
]
SEQUENCE_COLUMNS = ["seq_id", "length", "scored", "candidates", "best_score"]
SCORE_DECIMALS = 3

SCORED = "yes"
NOT_SCORED_TOO_SHORT = f"no (shorter than {fasta_check.MIN_SEQUENCE_LENGTH} bp)"
NOT_SCORED_NO_GENES = "no (no predicted genes)"
NOT_SCORED_TOO_LONG = f"no (longer than {fasta_check.MAX_SEQUENCE_LENGTH:,} bp)"


def predictions_table(peaks_df: pd.DataFrame) -> pd.DataFrame:
    """One row per candidate oriT, ordered by sequence and position."""
    if peaks_df.empty:
        return pd.DataFrame(columns=PREDICTION_COLUMNS)
    predictions_df = peaks_df.reset_index(drop=True)[PREDICTION_COLUMNS].copy()
    predictions_df["score"] = predictions_df["score"].round(SCORE_DECIMALS)
    predictions_df["relaxase_distance"] = predictions_df["relaxase_distance"].astype("Int64")
    return predictions_df.sort_values(["seq_id", "start", "strand"], ignore_index=True)


def sequences_table(
    seq_lengths: dict[str, int],
    scored_seq_ids: set[str],
    predictions_df: pd.DataFrame,
    skip_long: bool = False,
) -> pd.DataFrame:
    """
    One row per input sequence, in input order: whether it was scored, and its candidates.

    :param skip_long: The run left out sequences longer than `fasta_check.MAX_SEQUENCE_LENGTH`.
    """
    candidates_by_seq_id = predictions_df.groupby("seq_id")["score"].agg(["size", "max"])
    rows = []
    for seq_id, length in seq_lengths.items():
        if seq_id in scored_seq_ids:
            scored = SCORED
        elif length < fasta_check.MIN_SEQUENCE_LENGTH:
            scored = NOT_SCORED_TOO_SHORT
        elif skip_long and length > fasta_check.MAX_SEQUENCE_LENGTH:
            scored = NOT_SCORED_TOO_LONG
        else:
            scored = NOT_SCORED_NO_GENES
        has_candidates = seq_id in candidates_by_seq_id.index
        rows.append(
            {
                "seq_id": seq_id,
                "length": length,
                "scored": scored,
                "candidates": candidates_by_seq_id.at[seq_id, "size"] if has_candidates else 0,
                "best_score": candidates_by_seq_id.at[seq_id, "max"] if has_candidates else None,
            }
        )
    return pd.DataFrame(rows, columns=SEQUENCE_COLUMNS).astype(
        {"candidates": "int64", "best_score": "float64"}
    )


def scored_seq_ids(artifacts_dir: Path | str, dataset_name: str) -> set[str]:
    """The sequences that have windows in the feature table, which are the ones the model scored."""
    features_path = Path(artifacts_dir) / "features" / f"{dataset_name}_features.parquet"
    return set(pd.read_parquet(features_path, columns=["seq_id"])["seq_id"])
