"""
The contract between the feature table and the model.

Fourteen groups name the columns a model is allowed to see, six as literal lists and eight as
regular expressions. `verify_and_drop_columns` asserts every group is present and then removes the
identity and context columns a model must not train on.

Any column that no group matches never reaches an estimator, because the `ColumnTransformer`
recipes in `preprocessors.py` default to `remainder="drop"`.
"""

from typing import List, Optional

import pandas as pd

# Feature definitions
FLOAT_FEATURES_LIST = [
    "avg_loop_size",
    "h_avg_loop_size",
    "coding_percentage_minus",
    "coding_percentage_plus",
    "gc_content",
    "minimum_free_energy",
    "seq_entropy",
]
SMALL_INT_FEATURES_LIST = ["h_nic_to_hairpin_dist", "h_total_loop_size", "total_stem_length"]
LARGE_INT_FEATURES_LIST = ["plasmid_len"]
BOOLEAN_FEATURES_LIST = ["seq_conjugative", "seq_mobilizable"]
COUNT_FEATURES_LIST = [
    "biggest_stem",
    "h_max_flanking_stem_size",
    "h_max_loop_size",
    "h_num_loop",
    "num_gene",
    "number_of_loops",
]
MOBILITY_FEATURES_LIST = ["relaxase_mobility_group"]

KNC_REGEX = [".*physicochemical_knc.*"]
PHYSICO_REGEX = [".*physicochemical_att.*"]
DISTANCE_REGEX = [".*_distance.*"]
GENE_ID_REGEX = [".*gene_id_gene_close.*"]
GENE_KO_REGEX = [".*gene_ko_gene_close.*"]
RELATION_REGEX = [".*_relation"]
GENES_CATEGORIES_REGEX = [
    "is_(anti_defense|defense|biofilm|leading_enriched|relaxase_auxiliary|t4cp|t4ss|tram|t6ss).*"
]
COUNT_ZERO_INFLATED_REGEX = [".*count.*"]

DROP_FEATURES = ["seq_id", "start", "end", "strand", "seq_len", "orit_cluster_number"]

CONTEXT_COLUMNS = [
    "seq_id",
    "orit_cluster_number",
    "relaxase_mobility_ctx",
    "domain",
    "phylum",
    "class",
]


def find_columns(df: pd.DataFrame, patterns: List[str], is_regex: bool = True) -> List[str]:
    """
    Resolve a feature group against a dataframe's columns.

    :param df: The frame to search.
    :param patterns: Regular expressions, or literal column names when `is_regex` is False.
    :param is_regex: Whether the patterns are regular expressions.
    :return: The matching column names, deduplicated, in pattern order.
    """
    found = []
    if is_regex:
        for pat in patterns:
            found.extend(df.filter(regex=pat).columns.tolist())
    else:
        found = [c for c in patterns if c in df.columns]
    return list(dict.fromkeys(found))


def drop_columns(df: pd.DataFrame, inplace: bool = False) -> Optional[pd.DataFrame]:
    """
    Remove the identity and context columns a model must not train on.

    Only columns actually present are dropped, so the same call is safe on frames that never
    carried all of them.
    """
    # Columns to drop
    cols_to_drop = []
    cols_to_drop.extend(DROP_FEATURES)
    cols_to_drop.extend(CONTEXT_COLUMNS)

    # Drop if present
    existing_cols_to_drop = [c for c in cols_to_drop if c in df.columns]
    return df.drop(columns=existing_cols_to_drop, inplace=inplace)  # type: ignore


def verify_and_drop_columns(df: pd.DataFrame, inplace: bool = False) -> Optional[pd.DataFrame]:
    """
    Assert every feature group is present, then drop the non-feature columns.

    :raises ValueError: If a literal feature is missing, or if a regex group matches nothing.
    """
    # Verify required explicit features
    required_explicit_lists = [
        FLOAT_FEATURES_LIST,
        SMALL_INT_FEATURES_LIST,
        LARGE_INT_FEATURES_LIST,
        BOOLEAN_FEATURES_LIST,
        COUNT_FEATURES_LIST,
        MOBILITY_FEATURES_LIST,
    ]

    missing = []
    for lst in required_explicit_lists:
        for col in lst:
            if col not in df.columns:
                missing.append(col)

    if missing:
        raise ValueError(f"Missing required explicit features: {missing}")

    # Verify required regex features (must match at least one column)
    required_regex_lists = {
        "KNC": KNC_REGEX,
        "PHYSICO": PHYSICO_REGEX,
        "DISTANCE": DISTANCE_REGEX,
        "GENE_ID": GENE_ID_REGEX,
        "GENE_KO": GENE_KO_REGEX,
        "RELATION": RELATION_REGEX,
        "GENES_CATEGORIES": GENES_CATEGORIES_REGEX,
        "COUNT_ZERO_INFLATED": COUNT_ZERO_INFLATED_REGEX,
    }

    empty_regex_groups = []
    for name, patterns in required_regex_lists.items():
        found = find_columns(df, patterns, is_regex=True)
        if not found:
            empty_regex_groups.append(name)

    if empty_regex_groups:
        raise ValueError(f"No columns found for regex groups: {empty_regex_groups}")

    return drop_columns(df, inplace=inplace)


def prepare_data(df: pd.DataFrame, target_col: str):
    """
    Split the target off a frame and return the feature matrix beside it.

    The argument is left untouched. Use `prepare_data_inplace` where holding a second copy of the
    frame would not fit in memory.

    :return: A tuple of the feature frame and the target series.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")

    y = df[target_col]
    X = df.drop(columns=[target_col])
    X = verify_and_drop_columns(X)
    return X, y
