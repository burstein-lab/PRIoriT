from pathlib import Path

import pandas as pd


def truncate_file_by_condition(
    original_file: Path, truncated_file: Path, condition_fn, force: bool = False
):
    if force or not truncated_file.is_file():
        with open(original_file, "r") as ofile, open(truncated_file, "w") as tfile:
            for line in ofile:
                if condition_fn(line):
                    break
                tfile.write(line)


def split_gff_attributes_to_columns(attributes):
    new = []
    other_values = []
    for item in attributes:
        key, value = item.split("=")
        if key in (
            "ID",
            "Name",
            "db_xref",
            "eC_number",
            "gene",
            "inference",
            "locus_tag",
            "note",
            "product",
        ):
            new.append((key, value))
        else:
            other_values.append(key + "=" + value)
    if other_values:
        new.append(("other_attributes", ";".join(other_values)))
    return dict(new)


def parse_gff_attributes(dataframe):
    # Split the attributes into multiple columns (convert to dictionary, and then use json_normalize for the split)
    dataframe["split_attributes"] = dataframe["attributes"].str.split(";")
    dataframe.loc[:, "split_attributes"] = dataframe["split_attributes"].apply(
        split_gff_attributes_to_columns
    )
    new_cols = pd.json_normalize(dataframe["split_attributes"]).set_index(dataframe.index)
    dataframe = pd.merge(dataframe, new_cols, left_index=True, right_index=True)
    dataframe = dataframe.drop("split_attributes", axis=1)

    for col in [
        "ID",
        "Name",
        "db_xref",
        "eC_number",
        "gene",
        "inference",
        "locus_tag",
        "note",
        "product",
    ]:
        if col not in dataframe.columns:
            dataframe[col] = None

    # Fix HTML encoding
    # dataframe.ID = dataframe.ID.str.replace("%7C", "|")
    dataframe["product"] = dataframe["product"].str.replace("%28", "(")
    dataframe["product"] = dataframe["product"].str.replace("%29", ")")
    dataframe["product"] = dataframe["product"].str.replace("%2B", "+")
    dataframe["product"] = dataframe["product"].str.replace("%5B", "[")
    dataframe["product"] = dataframe["product"].str.replace("%5D", "]")
    dataframe["product"] = dataframe["product"].str.replace("%22", '"')
    dataframe["product"] = dataframe["product"].str.replace("%27", "'")
    dataframe["product"] = dataframe["product"].str.replace("%2C", ",")
    dataframe["product"] = dataframe["product"].str.replace("%3E", ">")
    return dataframe
