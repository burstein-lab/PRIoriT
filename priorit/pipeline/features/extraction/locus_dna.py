import logging

import pandas as pd

from priorit.pipeline.features.schema import LocusDNA
from priorit.util import df_util
from priorit.util.bio import dna
from priorit.util.progress_tracker import ProgressTracker


def enrich_sequences(loci_df, sequence_df):
    """
    Add the DNA of the locus (locus_dna and locus_len columns will be added)
    :param loci_df: DataFrame containing locus-specific data ('seq_id', 'start','end', 'strand')
    :param sequence_df: DataFrame containing sequence-specific data ('seq_id', 'seq_dna')
    :return: A DataFrame with enriched locus DNA sequences, including the sequence, length, and index
    """
    merge_df = df_util.safe_left_merge(
        left_df=loci_df, right_df=sequence_df, left_on="seq_id", right_on="seq_id"
    )
    tracker = ProgressTracker(
        merge_df.itertuples(),
        total=len(merge_df),
        task_name="Extracting window DNA",
        log_level=logging.INFO,
    )

    entries = []
    for row in tracker:
        locus_dna = dna.get_subseq_dna(row.seq_dna, row.start, row.end, row.strand)
        locus_len = len(locus_dna)
        entries.append(LocusDNA(row.Index, locus_dna, locus_len))
    return pd.DataFrame(LocusDNA.to_dataframe(entries))
