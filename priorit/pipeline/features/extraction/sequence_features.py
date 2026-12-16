import logging
import math
from collections import Counter

import pandas as pd
from Bio.SeqUtils import gc_fraction

from priorit.pipeline.features.schema import SequenceFeatures
from priorit.util.progress_tracker import ProgressTracker


def calculate_shannon_entropy(dna_sequence):
    # Count the frequency of each nucleotide
    nucleotide_counts = Counter(dna_sequence)
    total_nucleotides = len(dna_sequence)

    # Calculate probabilities
    probabilities = [count / total_nucleotides for count in nucleotide_counts.values()]

    # Compute entropy
    entropy = -sum(p * math.log2(p) for p in probabilities if p > 0)
    return entropy


def add_sequence_features(sequence_df: pd.DataFrame, gene_df: pd.DataFrame) -> pd.DataFrame:
    tracker = ProgressTracker(
        sequence_df.itertuples(),
        total=len(sequence_df),
        task_name="sequence-wide features",
        log_level=logging.INFO,
    )
    dfs = {seq_id: df for seq_id, df in gene_df.groupby(gene_df["seq_id"])}
    entries = []
    for row in tracker:
        # Filter only the genes in the same sequence
        if not row.Index in dfs:
            continue
        df = dfs[row.Index].copy()
        num_gene = len(df)
        gc_content = gc_fraction(row.seq_dna)
        seq_entropy = calculate_shannon_entropy(row.seq_dna)

        seq_len = len(row.seq_dna)

        seq_mobilizable = (
            df["is_tram"].any()
            or df["is_t4cp"].any()
            or df["is_relaxase_auxiliary"].any()
            or df["mobility_group"].any()
        )
        seq_conjugative = seq_mobilizable and (df["is_t4ss"].any() or df["is_t6ss"].any())

        df_plus = df[df.strand == "+"]
        ranges_plus = df_plus.sort_values("start")[["start", "end"]].values
        total_coding_length_plus = sum(end - start for start, end in ranges_plus)
        coding_percentage_plus = (total_coding_length_plus / seq_len) * 100
        df_minus = df[df.strand == "-"]
        ranges_minus = df_minus.sort_values("start")[["start", "end"]].values
        total_coding_length_minus = sum(end - start for start, end in ranges_minus)
        coding_percentage_minus = (total_coding_length_minus / seq_len) * 100

        entries.append(
            SequenceFeatures(
                row.Index,
                num_gene,
                gc_content,
                seq_entropy,
                seq_conjugative,
                seq_mobilizable,
                coding_percentage_plus,
                coding_percentage_minus,
            )
        )
    return pd.DataFrame(SequenceFeatures.to_dataframe(entries))
