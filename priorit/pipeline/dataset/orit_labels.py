import pandas as pd


def add_orit_labels(loci_df: pd.DataFrame, orit_hits_df: pd.DataFrame) -> None:
    """
    Label loci that contain the nic site of an oriT hit.

    A locus is positive when a hit on the same sequence and strand has its nic site inside the
    locus span. The label is written in place, as an `is_orit` column of 0/1.

    :param loci_df: Loci indexed by locus id, with 'seq_id', 'strand', 'start' and 'end' columns.
    :param orit_hits_df: oriT hits with 'seq_id', 'strand' and 'orit_nic_index' columns.
    """
    index_name = loci_df.index.name or "index"

    candidates = pd.merge(
        loci_df[["seq_id", "strand", "start", "end"]].reset_index(),
        orit_hits_df[["seq_id", "strand", "orit_nic_index"]],
        on=["seq_id", "strand"],
        how="inner",
    )

    valid_matches = candidates[
        (candidates["orit_nic_index"] >= candidates["start"])
        & (candidates["orit_nic_index"] <= candidates["end"])
    ]
    valid_indices = valid_matches[index_name].unique()

    loci_df["is_orit"] = 0
    loci_df.loc[valid_indices, "is_orit"] = 1
