from typing import Optional

import numpy as np
import pandas as pd


def create_loci_set(
    seqs_df: pd.DataFrame, entry_size: int, window_size: int, max_seq_len: Optional[int] = None
) -> pd.DataFrame:
    """
    Generates a DataFrame of loci from sequence data using a sliding window.
    Optimized for performance using fully vectorized operations.

    Args:
        seqs_df (pd.DataFrame): DataFrame containing sequence data.
                                Assumes index is 'seq_id' and has 'seq_len' column.
        entry_size (int): The length of each locus entry.
        window_size (int): The step size for the sliding window.
        max_seq_len (int, optional): Maximum allowed sequence length. Sequences longer than this will be excluded.

    Returns:
        pd.DataFrame: A DataFrame with columns 'locus_id', 'seq_id', 'start', 'end', 'strand',
                      indexed by 'locus_id'.
    """
    # #1. Filter sequences that are long enough to contain at least one entry
    valid_mask = seqs_df["seq_len"] >= entry_size

    if max_seq_len is not None:
        valid_mask = valid_mask & (seqs_df["seq_len"] <= max_seq_len)

    if not valid_mask.any():
        df = pd.DataFrame(columns=["locus_id", "seq_id", "start", "end", "strand"])
        df.set_index("locus_id", drop=False, inplace=True)
        return df
    valid_seqs = seqs_df.loc[valid_mask]

    # 2. Create a DataFrame with the correct number of samples for each sequence
    max_starts = valid_seqs["seq_len"].values - entry_size + 1
    counts = (max_starts - 1) // window_size + 1
    counts = counts.astype(int)
    seq_ids = np.repeat(valid_seqs.index.values, counts)
    df = pd.DataFrame({"seq_id": seq_ids})

    # 3. Calculate the ranges for each sample
    step_indices = df.groupby("seq_id", sort=False).cumcount()
    df["start"] = 1 + step_indices * window_size
    df["end"] = df["start"] + entry_size - 1

    # 4. Duplicate rows for strands (interleaved + and -)
    df = df.loc[df.index.repeat(2)].reset_index(drop=True)
    df["strand"] = np.tile(["+", "-"], len(df) // 2)

    # 5. Create locus_id
    df["locus_id"] = (
        df["seq_id"].astype(str)
        + "_"
        + df["start"].astype(str)
        + "_"
        + df["end"].astype(str)
        + "_"
        + df["strand"]
    )

    df.set_index("locus_id", drop=True, inplace=True)

    return df
