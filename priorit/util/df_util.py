from dataclasses import dataclass, asdict
from typing import ClassVar, List, Optional, Type

import pandas as pd

from priorit.util import logger as util_logger

logger = util_logger.get_logger()


def safe_left_merge(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    left_on: str,
    right_on: str,
    left_df_name: str = "left",
    right_df_name: str = "right",
    force_error: bool = False,
) -> pd.DataFrame:
    """
    Doing a left merge while checking all rows in the left dataframe has a match.

    :param left_df: The left DataFrame to merge.
    :param right_df: The right DataFrame to merge.
    :param left_on: Column name(s) in left_df to join on.
    :param right_on: Column name(s) in right_df to join on.
    :param left_df_name: Name for the left dataframe (for logging purposes).
    :param right_df_name: Name for the right dataframe (for logging purposes).
    :param force_error: Whether to raise error or not on missing rows
    :return: The merged DataFrame with a left join, maintaining the index of the left DataFrame.
    """
    # Step 1: Reset the index in order to keep it after the merge
    left_df = left_df.reset_index()
    left_df_index_col_name = left_df.columns[0]
    # Step 2: Do the merge
    merged_df = left_df.merge(right_df, left_on=left_on, right_on=right_on, how="left")
    # step 3: Restore the index after merge
    merged_df.set_index(left_df_index_col_name, inplace=True)
    # Step 4: Check for missing values (by right columns being N/A)
    right_only_columns = right_df.columns.difference(left_df.columns)
    if right_only_columns.empty:
        return merged_df
    unmatched_rows = merged_df[merged_df[right_only_columns].isna().any(axis=1)]
    if not unmatched_rows.empty:
        error_message = (
            f"Warning: {len(unmatched_rows)} rows from the {left_df_name} DataFrame "
            f"did not have a match in the {right_df_name} DataFrame."
        )
        logger.warning(error_message)
        if force_error:
            raise ValueError(error_message)

    return merged_df


def safe_join(
    left_df,
    right_df,
    left_on: Optional[str] = None,
    left_df_name: str = "left",
    right_df_name: Optional[str] = "right",
    force_error: bool = True,
) -> pd.DataFrame:
    left_on_col_message = f"{left_on} column" if left_on is not None else "index"
    if left_on is not None:
        unique_left_values = left_df[left_df[left_on].notna()][left_on].unique()
    else:
        unique_left_values = left_df.index.unique()

    right_df = right_df[right_df.index.isin(unique_left_values)]
    right_values = right_df.index

    if len(right_values) != len(right_values.unique()):
        error_message = f"Warning: {right_df_name} DataFrame has non-unique index values"
        logger.warning(error_message)
        if force_error:
            raise ValueError(error_message)
    if len(right_values) != len(unique_left_values):
        error_message = f"Warning: {left_df_name} DataFrame has values in {left_on_col_message} not found in {right_df_name} DataFrame index"
        logger.warning(error_message)
        if force_error:
            raise ValueError(error_message)

    return left_df.join(right_df, on=left_on, how="left")


@dataclass
class DataFrameConvertible:
    index_field: ClassVar[Optional[str]] = None

    def to_dict(self) -> dict:
        """Method to convert the object to a dictionary."""
        return asdict(self)

    @classmethod
    def to_dataframe(
        cls: Type["DataFrameConvertible"], instances: List["DataFrameConvertible"]
    ) -> pd.DataFrame:
        """Converts a list of instances to a Pandas DataFrame, with optional index setting."""
        df = pd.DataFrame([instance.to_dict() for instance in instances])
        if df.empty:
            logger.warning(
                "No entries generated for DataFrame. An empty DataFrame without and index will be generated"
            )
            return df
        if cls.index_field:
            df.set_index(cls.index_field, inplace=True)
        return df
