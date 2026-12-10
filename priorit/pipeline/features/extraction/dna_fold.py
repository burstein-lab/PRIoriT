import logging

import forgi.graph.bulge_graph as fgb
import pandas as pd

from priorit.pipeline.features.schema import LocusDNAFeatures, LocusDNAFold
from priorit.util import df_util
from priorit.util import logger as util_logger
from priorit.util.bio import structure as st
from priorit.util.progress_tracker import ProgressTracker

logger = util_logger.get_logger()


#####################
# DNA Fold Features #
#####################
# Receive a bulge graph (RNA Fold created with forgi), and return the biggest stem in the graph
def calculate_biggest_stem(bg):
    biggest_stem = (0, "x")
    for s in bg.stem_iterator():
        if bg.stem_length(s) > biggest_stem[0]:
            biggest_stem = (bg.stem_length(s), s)

    return biggest_stem[0]


# Receive a bulge graph (RNA Fold created with forgi), and return the number of loops in the graph
def calculate_number_of_loops(bg):
    num_loop = 0

    for iloop in bg.iloop_iterator():
        num_loop += 1
    for mloop in bg.mloop_iterator():
        num_loop += 1
    for hloop in bg.hloop_iterator():
        num_loop += 1

    return num_loop


# Receive a bulge graph (RNA Fold created with forgi), and return the total length of stems in the
# graph
def calculate_total_stem_length(bg):
    total_stem_length = 0
    for s in bg.stem_iterator():
        total_stem_length += bg.stem_length(s)

    return total_stem_length


# Receive a bulge graph (RNA Fold created with forgi), and return the average loop size in the graph
def calculate_avg_loop_size(bg):
    total_loop_size = 0
    number_of_loops = 0

    for iloop in bg.iloop_iterator():
        side1, side2 = bg.get_bulge_dimensions(iloop)
        total_loop_size += side1 + side2
        number_of_loops += 1

    # Multiloops are in segments, we need to count the full loop in the junctions list
    # (which also include the edges which we need to ignore)
    for mloop in bg.mloop_iterator():
        total_loop_size += bg.get_bulge_dimensions(mloop)[0]
    for mloop in bg.junctions:
        if mloop[0][0] == "m":
            number_of_loops += 1
    for hloop in bg.hloop_iterator():
        total_loop_size += bg.get_bulge_dimensions(hloop)[0]
        number_of_loops += 1

    if number_of_loops == 0:
        return 0

    average_loop_size = total_loop_size / number_of_loops
    return average_loop_size


# Receive a bulge graph (RNA Fold created with forgi), and return the hairpin related attributes in
# the graph:
#   Number of hairpin loops, the largest hairpin loop size, the total length of hairpin loops
#   sizes, the average hairpin loop size, the largest flanking stem size, and the closest hairpin
#   to the nic site.
def hairpin_stats(bg, nic_index=100):
    nic_to_hairpin_dist = None
    largest_flanking_stem_size = None
    num_loop = 0
    max_loop_size = 0
    total_loop_size = 0
    avg_loop_size = 0

    for hloop in bg.hloop_iterator():
        num_loop += 1
        loop_size = bg.get_bulge_dimensions(hloop)[0]
        if loop_size > max_loop_size:
            max_loop_size = loop_size
        total_loop_size += loop_size
        start_loop, end_loop, _, _ = bg.get_flanking_handles(hloop)
        start_flank, end_flank = bg.get_flanking_region(hloop)
        flanking_stem_size = ((end_flank - start_flank + 1) - (end_loop - start_loop - 1)) // 2
        if largest_flanking_stem_size is None or flanking_stem_size > largest_flanking_stem_size:
            largest_flanking_stem_size = flanking_stem_size
        loop_nic_dist = min(abs(nic_index - start_loop), abs(nic_index - end_loop))
        if nic_to_hairpin_dist is None or loop_nic_dist < nic_to_hairpin_dist:
            nic_to_hairpin_dist = loop_nic_dist
    if num_loop > 0:
        avg_loop_size = total_loop_size / num_loop

    return (
        num_loop,
        max_loop_size,
        total_loop_size,
        avg_loop_size,
        largest_flanking_stem_size,
        nic_to_hairpin_dist,
    )


# Add DNA Fold structure directly into the dataframe
def add_dna_fold(df):
    logger.debug(f"start DNA Fold, processing {len(df)} records")

    entries = []
    tracker = ProgressTracker(
        df.itertuples(), total=len(df), task_name="RNA folding", log_level=logging.INFO
    )

    for row in tracker:
        structure, minimum_free_energy = st.extract_dna_fold_structure(row.locus_dna)
        entries.append(LocusDNAFold(row.Index, structure, minimum_free_energy))

    logger.debug(f"done DNA Fold")
    return pd.DataFrame(LocusDNAFold.to_dataframe(entries))


def add_row_dna_features(seq_id, seq_dna, dna_structure):
    seq_dna = seq_dna.replace("T", "U")
    bg = fgb.BulgeGraph.from_fasta_text(f">{seq_id}\n{seq_dna}\n{dna_structure}")[0]
    biggest_stem = calculate_biggest_stem(bg)
    number_of_loops = calculate_number_of_loops(bg)
    total_stem_length = calculate_total_stem_length(bg)
    avg_loop_size = calculate_avg_loop_size(bg)
    (
        h_num_loop,
        h_max_loop_size,
        h_total_loop_size,
        h_avg_loop_size,
        h_max_flanking_stem_size,
        h_nic_to_hairpin_dist,
    ) = hairpin_stats(bg)

    if h_max_flanking_stem_size is None:
        h_max_flanking_stem_size = 0
    if h_nic_to_hairpin_dist is None:
        h_nic_to_hairpin_dist = -1

    return (
        biggest_stem,
        number_of_loops,
        total_stem_length,
        avg_loop_size,
        h_num_loop,
        h_max_loop_size,
        h_total_loop_size,
        h_avg_loop_size,
        h_max_flanking_stem_size,
        h_nic_to_hairpin_dist,
    )


def add_dna_fold_features(locus_dna_df, fold_df, index_id_name="locus_id"):
    df = df_util.safe_left_merge(
        locus_dna_df, fold_df, left_on=index_id_name, right_on=index_id_name
    )
    logger.debug(f"start adding DNA Fold features, processing {len(df)} records")

    entries = []
    tracker = ProgressTracker(
        df.itertuples(),
        total=len(df),
        task_name="fold structure",
        log_level=logging.INFO,
    )

    for row in tracker:
        entries.append(
            LocusDNAFeatures(
                row.Index,
                *add_row_dna_features(row.Index, row.locus_dna, row.structure),
            )
        )

    logger.debug(f"done adding DNA Fold features")
    return pd.DataFrame(LocusDNAFeatures.to_dataframe(entries))
