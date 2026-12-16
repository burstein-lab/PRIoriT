"""
Our model decompose the data into smaller tables, which we can merge through foreign keys.
Here we create a group of helpers to merge dataframes created following the model back together.
"""

import numpy as np
import pandas as pd

from priorit.util import df_util


def merge_gene_relation(loci_gene_df, gene_annotation_df, relation_name, index_name="locus_id"):
    temp_df = df_util.safe_join(
        loci_gene_df[[f"{relation_name}_{index_name}"]],
        gene_annotation_df,
        left_on=f"{relation_name}_{index_name}",
        left_df_name="loci_gene_df",
        right_df_name="gene_annotation_df",
    )
    temp_df = temp_df.drop(
        columns=[
            f"{relation_name}_{index_name}",
            "seq_id",
            "start",
            "end",
            "strand",
            "mobility_group",
        ]
    )
    temp_df = temp_df.add_suffix(f"_gene_{relation_name}")
    return temp_df


def merge_close_by_genes(
    loci_gene_df,
    gene_annotation_df,
    columns=30,
    ids_col_name="close_by_genes_ids_list",
):
    # Create a new DataFrame by applying pd.Series to split the list into columns
    split_df = pd.DataFrame(
        loci_gene_df[ids_col_name].apply(lambda x: pd.Series(x)).values,
        index=loci_gene_df.index,
    )
    # Rename the columns for clarity
    split_df.columns = [f"gene_close_{i + 1}" for i in range(split_df.shape[1])]

    # If the number of columns in split_df is less than the desired columns, add empty columns
    if split_df.shape[1] < columns:
        additional_columns = pd.DataFrame(
            np.nan,
            index=split_df.index,
            columns=[f"gene_close_{i + 1}" for i in range(split_df.shape[1], columns)],
        )
        additional_columns = additional_columns.astype("object")
        split_df = pd.concat([split_df, additional_columns], axis=1)

    split_df = split_df.iloc[:, :columns]
    # Merge all the context of the genes
    dfs = []
    for col_name in split_df.columns:
        temp_df = df_util.safe_join(
            split_df[[col_name]],
            gene_annotation_df,
            left_on=col_name,
            left_df_name="loci_gene_df",
            right_df_name="gene_annotation_df",
        )
        temp_df = temp_df.drop(
            columns=[col_name, "seq_id", "start", "end", "strand", "mobility_group"]
        )
        temp_df = temp_df.add_suffix(f"_{col_name}")
        dfs.append(temp_df)
    return pd.concat(dfs, axis=1)


def merge_gene_context(loci_gene_df, gene_annotation_df, columns=30):
    result_df = loci_gene_df[[]]
    relations = [
        "after",
        "after_complementary",
        "before",
        "before_complementary",
        "overlap",
        "overlap_complementary",
    ]

    for relation in relations:
        relation_df = merge_gene_relation(loci_gene_df, gene_annotation_df, relation)
        result_df = df_util.safe_join(
            result_df, relation_df, left_df_name="loci_gene_df", right_df_name="relation_df"
        )

    close_genes_df = merge_close_by_genes(loci_gene_df, gene_annotation_df, columns=columns)
    return df_util.safe_join(
        result_df, close_genes_df, left_df_name="relations_df", right_df_name="close_genes_df"
    )
