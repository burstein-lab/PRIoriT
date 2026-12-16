import numpy as np
import pandas as pd

from priorit.pipeline.features.extraction.gene_context import (
    calc_distance_and_relation_vectorized,
)


def select_relaxase_machinery(genes_df: pd.DataFrame) -> pd.DataFrame:
    """
    Narrow an annotated gene table to the relaxase machinery consumed by enrich_relaxase_context.
    """
    return genes_df[
        genes_df["is_tram"]
        | genes_df["is_t4cp"]
        | genes_df["is_relaxase_auxiliary"]
        | genes_df["mobility_group"].notna()
    ]


def enrich_relaxase_context(loci_df, relaxase_df, locus_id_col="locus_id"):
    relaxase_df = relaxase_df.reset_index(drop=False)
    # Step 1: Merge loci and relaxase on seq_id (cross join within seq_id)
    merged = loci_df.reset_index().merge(
        relaxase_df, on="seq_id", how="left", suffixes=("_locus", "_gene")
    )

    merged = merged.rename(columns={f"{locus_id_col}_locus": f"{locus_id_col}"})
    # Step 2: Calculate distance and relation vectorized
    merged = calc_distance_and_relation_vectorized(merged).set_index(locus_id_col)

    # Step 3: Filter each gene type
    def get_closest_gene_data(gene_filter):
        filtered = merged[gene_filter].copy()
        # Sort by locus Index and distance
        filtered = filtered.sort_values([locus_id_col, "distance"])
        # For each locus, get first row (min distance)
        closest = filtered.groupby(locus_id_col).first()
        return closest

    # Filters
    tram_filter = merged["is_tram"].eq(True)
    t4cp_filter = merged["is_t4cp"].eq(True)
    auxiliary_filter = merged["is_relaxase_auxiliary"].eq(True)
    relaxase_filter = merged["mobility_group"].notna()

    tram_closest = get_closest_gene_data(tram_filter)
    t4cp_closest = get_closest_gene_data(t4cp_filter)
    auxiliary_closest = get_closest_gene_data(auxiliary_filter)
    relaxase_closest = get_closest_gene_data(relaxase_filter)

    # Step 4: Merge closest info back to loci_df on Index
    result = loci_df.reset_index()

    def merge_closest(result, closest, prefix):
        cols = [f"{locus_id_col}_gene", "distance", "relation"]
        if prefix == "relaxase":
            cols.append("mobility_group")
        cols.append("gene_id") if "gene_id" in closest.columns else None

        # gene_id = relaxase index as str
        closest = closest.copy()
        closest["gene_id"] = closest[f"{locus_id_col}_gene"].astype(str)
        # Rename columns
        rename_map = {
            "distance": f"{prefix}_distance",
            "relation": f"{prefix}_relation",
            "gene_id": f"{prefix}_gene_id",
            "mobility_group": f"{prefix}_mobility_group",
        }
        closest = closest.rename(columns=rename_map)[list(rename_map.values())]

        return result.merge(closest, on=locus_id_col, how="left")

    result = merge_closest(result, tram_closest, "tram")
    result = merge_closest(result, t4cp_closest, "t4cp")
    result = merge_closest(result, auxiliary_closest, "auxiliary")
    result = merge_closest(result, relaxase_closest, "relaxase")

    # Step 5: Fill missing gene_ids with None and distances with np.nan if needed
    for prefix in ["tram", "t4cp", "auxiliary", "relaxase"]:
        for col in [f"{prefix}_gene_id", f"{prefix}_relation", f"{prefix}_mobility_group"]:
            if col in result.columns:
                result[col] = result[col].where(result[col].notna(), None)
        for col in [f"{prefix}_distance"]:
            if col in result.columns:
                result[col] = result[col].fillna(np.nan)

    # Step 6: Prepare final DataFrame directly without looping
    # Use original index as index in the result
    result.set_index(locus_id_col, inplace=True)

    # Define columns mapping to final output columns (adjust names as per your model)
    final_columns = {
        "tram_gene_id": "tram_gene_id",
        "tram_distance": "tram_distance",
        "tram_relation": "tram_relation",
        "t4cp_gene_id": "t4cp_gene_id",
        "t4cp_distance": "t4cp_distance",
        "t4cp_relation": "t4cp_relation",
        "auxiliary_gene_id": "relaxase_aux_gene_id",
        "auxiliary_distance": "relaxase_aux_distance",
        "auxiliary_relation": "relaxase_aux_relation",
        "relaxase_gene_id": "relaxase_gene_id",
        "relaxase_distance": "relaxase_distance",
        "relaxase_relation": "relaxase_relation",
        "relaxase_mobility_group": "relaxase_mobility_group",
    }

    # Fill missing columns with None/NaN as needed
    for col in final_columns:
        if col not in result.columns:
            if "distance" in col:
                result[col] = np.nan
            else:
                result[col] = None

    # Select and order columns
    final_df = result[list(final_columns.keys())].copy()

    # Rename columns if you want different output column names, or keep as is
    final_df.rename(columns=final_columns, inplace=True)

    return final_df
