import numpy as np
import pandas as pd


class RELATIONS:
    SAME_STRAND = ["before", "after", "overlap"]
    OTHER_STRAND = ["before_complementary", "after_complementary", "overlap_complementary"]
    LEADING = ["after", "after_complementary"]
    LAGGING = ["before", "before_complementary"]


def calc_distance_and_relation_vectorized(merged_df):
    """
    merged_df: pd.DataFrame containing loci and genes columns,
               merged on seq_id, with suffixes '_locus' and '_gene'

    Returns:
        merged_df with two new columns: 'distance' and 'relation'
    """

    cond_overlap = (merged_df["end_locus"] >= merged_df["start_gene"]) & (
        merged_df["end_gene"] >= merged_df["start_locus"]
    )

    distance = np.where(
        cond_overlap,
        0,
        np.minimum(
            np.abs(merged_df["start_locus"] - merged_df["end_gene"]),
            np.abs(merged_df["start_gene"] - merged_df["end_locus"]),
        ),
    )
    merged_df["distance"] = distance

    # Relation calculation
    relation = np.full(len(merged_df), None, dtype=object)
    relation[distance == 0] = "overlap"

    strand_plus = merged_df["strand_locus"] == "+"
    strand_minus = ~strand_plus

    # For loci strand '+'
    cond_after_plus = (distance > 0) & (merged_df["start_locus"] > merged_df["end_gene"])
    cond_before_plus = (distance > 0) & (merged_df["start_gene"] > merged_df["end_locus"])

    relation[np.where(strand_plus & cond_after_plus)[0]] = "before"
    relation[np.where(strand_plus & cond_before_plus)[0]] = "after"

    # For loci strand '-'
    cond_after_minus = (distance > 0) & (merged_df["start_locus"] > merged_df["end_gene"])
    cond_before_minus = (distance > 0) & (merged_df["start_gene"] > merged_df["end_locus"])

    relation[np.where(strand_minus & cond_after_minus)[0]] = "after"
    relation[np.where(strand_minus & cond_before_minus)[0]] = "before"

    # Add complementary suffix if gene strand != locus strand
    complementary_mask = merged_df["strand_gene"] != merged_df["strand_locus"]
    relation[complementary_mask] = np.char.add(
        relation[complementary_mask].astype(str), "_complementary"
    )

    merged_df["relation"] = relation

    return merged_df


def vectorized_gene_context_features(merged_df, locus_col, close_genes_limit, relations):
    # Determine prefix based on relation group
    if set(relations) == set(RELATIONS.LEADING):
        relation_label = "leading"
    elif set(relations) == set(RELATIONS.LAGGING):
        relation_label = "lagging"
    else:
        relation_label = "custom"  # fallback for unexpected relation sets

    prefix = f"{relation_label}_{close_genes_limit}"

    # Define relation groups
    same_strand_relations = list(set(relations) & set(RELATIONS.SAME_STRAND))
    other_strand_relations = list(set(relations) & set(RELATIONS.OTHER_STRAND))

    # Filter to only relevant relations
    df_filtered = merged_df[merged_df["relation"].isin(relations)].copy()

    # Sort and rank per locus
    df_filtered = df_filtered.sort_values(by=[locus_col, "distance", "start_gene"])
    df_filtered["rank"] = df_filtered.groupby(locus_col).cumcount()

    # Masks for counts
    df_filtered["is_same_strand"] = df_filtered["relation"].isin(same_strand_relations)
    df_filtered["is_other_strand"] = ~df_filtered["is_same_strand"]

    # Filter only top hits
    df_top = df_filtered[df_filtered["rank"] < close_genes_limit]

    # Count per locus
    counts = (
        df_top.groupby(locus_col)
        .agg(
            same_strand_genes_count=("is_same_strand", "sum"),
            other_strand_genes_count=("is_other_strand", "sum"),
            enriched_genes_count=("is_leading_enriched", "sum"),
        )
        .reset_index()
    )

    # Longest "fuzzy" strike helper function (can be vectorized per locus group)
    def _max_fuzzy_strike_series(series, target, success_score=1, failure_score=2):
        max_score = 0
        current_score = 0
        for val in series:
            if val in target:
                current_score += success_score
            else:
                current_score -= failure_score
                current_score = max(current_score, 0)
            max_score = max(max_score, current_score)
        return max_score

    # Calculate longest strikes per locus (group apply)
    longest_strand = (
        df_top.groupby(locus_col)["relation"]
        .apply(lambda s: _max_fuzzy_strike_series(s, same_strand_relations))
        .rename("longest_direction_genes_count")
    )
    longest_other_strand = (
        df_top.groupby(locus_col)["relation"]
        .apply(lambda s: _max_fuzzy_strike_series(s, other_strand_relations))
        .rename("longest_anti_direction_genes_count")
    )

    # Merge longest strike counts
    counts = counts.merge(longest_strand, on=locus_col)
    counts = counts.merge(longest_other_strand, on=locus_col)

    # Rename columns with prefix
    rename_map = {
        "same_strand_genes_count": f"{prefix}_same_strand_genes_count",
        "other_strand_genes_count": f"{prefix}_other_strand_genes_count",
        "enriched_genes_count": f"{prefix}_enriched_genes_count",
        "longest_direction_genes_count": f"{prefix}_longest_direction_genes_count",
        "longest_anti_direction_genes_count": f"{prefix}_longest_anti_direction_genes_count",
    }
    counts = counts.rename(columns=rename_map)

    return counts


def enrich_gene_context(loci_df, gene_df, locus_id_col="locus_id", gene_id_col="locus_id"):
    loci_df = loci_df.reset_index()
    gene_df = gene_df.reset_index(drop=False)

    merged = loci_df.merge(gene_df, on="seq_id", suffixes=("_locus", "_gene"))

    # Calculate distances and relations on merged (your vectorized function)
    merged = calc_distance_and_relation_vectorized(merged)

    # Sort so closest gene per locus/relation is first
    merged = merged.sort_values(
        by=[locus_id_col + "_locus", "relation", "distance", "start_gene"],
        ascending=[True, True, True, True],
    )

    expected_relations = [
        "before",
        "before_complementary",
        "after",
        "after_complementary",
        "overlap",
        "overlap_complementary",
    ]
    closest_per_relation = (
        merged.drop_duplicates(subset=["relation", locus_id_col + "_locus"])
        .pivot(index=locus_id_col + "_locus", columns="relation", values=gene_id_col + "_gene")
        .reindex(columns=expected_relations)  # ensures all relations are present
        .reset_index()
        .rename(columns={locus_id_col + "_locus": "locus_id"})
    )

    # Rename relation columns to match expected output names
    closest_per_relation.columns = [
        col if col == "locus_id" else f"{col}_locus_id" for col in closest_per_relation.columns
    ]

    top_30_df = (
        merged.sort_values(by=[locus_id_col + "_locus", "distance", "start_gene"])
        .groupby(locus_id_col + "_locus")["locus_id_gene"]
        .apply(lambda s: list(map(str, s.head(30))))
        .reset_index()
        .rename(
            columns={
                locus_id_col + "_locus": "locus_id",
                "locus_id_gene": "close_by_genes_ids_list",
            }
        )
    )
    top_30_df["close_by_genes_ids_list"] = top_30_df["close_by_genes_ids_list"].apply(np.array)

    gene_ctx_df = pd.merge(closest_per_relation, top_30_df, on="locus_id", how="left")
    gene_ctx_df = gene_ctx_df.set_index("locus_id").loc[loci_df["locus_id"]]

    # Add strand match info to merged
    merged["strand_match"] = merged["strand_locus"] == merged["strand_gene"]

    # Add a rank column to identify top 30 genes
    merged_sorted = merged.sort_values(by=[locus_id_col + "_locus", "distance", "start_gene"])
    merged_sorted["rank"] = merged_sorted.groupby(locus_id_col + "_locus").cumcount()

    # Keep only top 30
    top_30 = merged_sorted[merged_sorted["rank"] < 30]

    # Aggregate strand counts
    top_30_strand_info = (
        top_30.groupby(locus_id_col + "_locus")["strand_match"]
        .agg(
            [
                ("same_strand_genes_count", "sum"),
                ("other_strand_genes_count", lambda x: (~x).sum()),
            ]
        )
        .reset_index()
        .rename(columns={locus_id_col + "_locus": "locus_id"})
    )

    features = [
        "is_anti_defense",
        "is_defense",
        "is_tram",
        "is_t4cp",
        "is_t4ss",
        "is_t4ss_auxiliary",
        "is_relaxase_auxiliary",
        "is_t6ss",
        "is_leading_enriched",
        "is_biofilm",
    ]

    # Boolean feature counts per locus
    feature_counts = (
        top_30.groupby(locus_id_col + "_locus")[features]
        .sum()
        .reset_index()
        .rename(columns={locus_id_col + "_locus": "locus_id"})
    )

    # Rename columns: strip "is_" prefix and add "_count" suffix
    feature_counts = feature_counts.rename(columns={col: col[3:] + "_count" for col in features})

    # Relaxase count (mobility_group notna) per locus
    relaxase_counts = (
        top_30.groupby(locus_id_col + "_locus")["mobility_group"]
        .apply(lambda x: x.notna().sum())
        .reset_index(name="relaxase_count")
        .rename(columns={locus_id_col + "_locus": "locus_id"})
    )

    close_genes_counts = (
        top_30.groupby(locus_id_col + "_locus")
        .size()
        .reset_index(name="close_genes_count")
        .rename(columns={locus_id_col + "_locus": "locus_id"})
    )

    leading_30_counts = (
        vectorized_gene_context_features(merged, "locus_id_locus", 30, RELATIONS.LEADING)
        .reset_index(drop=True)
        .rename(columns={locus_id_col + "_locus": "locus_id"})
    )
    leading_10_counts = (
        vectorized_gene_context_features(merged, "locus_id_locus", 10, RELATIONS.LEADING)
        .reset_index(drop=True)
        .rename(columns={locus_id_col + "_locus": "locus_id"})
    )
    lagging_30_counts = (
        vectorized_gene_context_features(merged, "locus_id_locus", 30, RELATIONS.LAGGING)
        .reset_index(drop=True)
        .rename(columns={locus_id_col + "_locus": "locus_id"})
    )
    lagging_10_counts = (
        vectorized_gene_context_features(merged, "locus_id_locus", 10, RELATIONS.LAGGING)
        .reset_index(drop=True)
        .rename(columns={locus_id_col + "_locus": "locus_id"})
    )

    # First merge feature + relaxase
    parsed_gene_ctx_df = pd.merge(feature_counts, relaxase_counts, on="locus_id", how="left")

    # Then merge with strand info
    parsed_gene_ctx_df = pd.merge(
        parsed_gene_ctx_df, top_30_strand_info, on="locus_id", how="left"
    )

    # Merge leading/lagging counts
    parsed_gene_ctx_df = pd.merge(parsed_gene_ctx_df, leading_30_counts, on="locus_id", how="left")
    parsed_gene_ctx_df = pd.merge(parsed_gene_ctx_df, leading_10_counts, on="locus_id", how="left")
    parsed_gene_ctx_df = pd.merge(parsed_gene_ctx_df, lagging_30_counts, on="locus_id", how="left")
    parsed_gene_ctx_df = pd.merge(parsed_gene_ctx_df, lagging_10_counts, on="locus_id", how="left")

    # Merge gene counts
    parsed_gene_ctx_df = pd.merge(
        parsed_gene_ctx_df, close_genes_counts, on="locus_id", how="left"
    )

    # List of all columns from your vectorized_gene_context_features outputs:
    vec_cols = []

    for prefix, limits in [
        ("leading_30", 30),
        ("leading_10", 10),
        ("lagging_30", 30),
        ("lagging_10", 10),
    ]:
        vec_cols.extend(
            [
                f"{prefix}_same_strand_genes_count",
                f"{prefix}_other_strand_genes_count",
                f"{prefix}_enriched_genes_count",
                f"{prefix}_longest_direction_genes_count",
                f"{prefix}_longest_anti_direction_genes_count",
            ]
        )

    # Fill NaNs with 0 and cast to int
    parsed_gene_ctx_df[vec_cols] = parsed_gene_ctx_df[vec_cols].fillna(0).astype(int)

    parsed_gene_ctx_df = parsed_gene_ctx_df.set_index("locus_id").loc[loci_df["locus_id"]]

    return gene_ctx_df, parsed_gene_ctx_df
