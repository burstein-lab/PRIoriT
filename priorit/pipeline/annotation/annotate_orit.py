from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd

from priorit.pipeline.annotation import job_config
from priorit.util import atomic, env, wrappers
from priorit.util import logger as util_logger

logger = util_logger.get_logger()

BLAST_FMT = [
    "qseqid",
    "sseqid",
    "pident",
    "length",
    "mismatch",
    "gapopen",
    "qstart",
    "qend",
    "sstart",
    "send",
    "evalue",
    "bitscore",
]

OritDefinition = Literal["priorit", "oritfinder"]

# oriTfinder (Li et al. 2018): BLASTn hits with E < 0.01 and H >= 0.49, e.g. 70% identity over
# 70% of the reference oriT.
ORITFINDER_MAX_EVALUE = 0.01
ORITFINDER_MIN_H_VALUE = 0.49


def _filter_overlapping_ranges(df, definition: OritDefinition = "priorit"):
    # Filter overlapping oriT hits by the following criteria (in order):
    # - Verified (True > False)
    # - Coverage (Higher is better)
    # - Identity (Higher is better)
    # - E-value (Lower is better)
    if df.empty:
        return []

    df = df.copy()
    df = df.sort_values(["seq_id", "strand", "start", "end"])

    # As we sort by start and end, an overlap happens when the end of a row is lower
    # than the end of the previous row. With cummax we monitor all these rows with descending
    # end, and assign them to the same cluster, where we will eventually choose only the best hit.
    # We use shift() so a new cluster starts where 'start' > prev_max_end
    df["_max_end"] = df.groupby(["seq_id", "strand"])["end"].cummax().shift(fill_value=-1)
    df["_cluster_start"] = df["start"] > df["_max_end"]
    df["_cluster_id"] = df.groupby(["seq_id", "strand"])["_cluster_start"].cumsum()

    logger.debug(f"Found {df['_cluster_id'].nunique()} clusters in {len(df)} rows.")

    sort_cols = [
        "orit_verified_experimentally",  # Descending ("True" > "False")
        "nic_verified_experimentally",  # Descending
        "plen_hit",  # Descending
        "pident",  # Descending
        "evalue",  # Ascending
    ]
    sort_orders = [False, False, False, False, True]
    if definition == "oritfinder":
        # oriTfinder reports the region with the highest bit score.
        sort_cols = ["bitscore", "h_value", "evalue"]
        sort_orders = [False, False, True]
    df_ranked = df.sort_values(by=sort_cols, ascending=sort_orders)

    best_hits = df_ranked.groupby(["seq_id", "strand", "_cluster_id"]).head(1)
    logger.debug(f"Reduced to {len(best_hits)} best hits.")
    df.drop(columns=["_max_end", "_cluster_start", "_cluster_id"], inplace=True)
    return best_hits.index.tolist()


def _mark_complementary_hits(df):
    if df.empty:
        return []

    complementary_indices = set()

    df_sorted = df.sort_values(["seq_id", "start", "end"])
    df_sorted["_max_end"] = df_sorted.groupby("seq_id")["end"].cummax().shift(fill_value=-1)
    df_sorted["_cluster_start"] = df_sorted["start"] > df_sorted["_max_end"]
    df_sorted["_cluster_id"] = df_sorted.groupby("seq_id")["_cluster_start"].cumsum()

    # Since same-strand overlaps are removed, any cluster with > 1 hit implies overlap.
    for _, group in df_sorted.groupby(["seq_id", "_cluster_id"]):
        if len(group) > 1:
            complementary_indices.update(group.index)

    logger.debug(f"Found {len(complementary_indices)} complementary hits.")
    return list(complementary_indices)


def _process_blast_results(
    orit_queries_db_path: Path,
    raw_blast_result_path: Path,
    definition: OritDefinition = "priorit",
):
    orit_queries_db = pd.read_parquet(orit_queries_db_path)
    orit_hits_df = pd.read_csv(raw_blast_result_path, sep="\t", header=None, names=BLAST_FMT)

    if definition == "priorit":
        orit_queries_db = orit_queries_db[orit_queries_db["nic_start"].notna()]
    orit_hits_df = orit_hits_df.merge(orit_queries_db, left_on="qseqid", right_on="orit_name")
    if definition == "priorit":
        # Remove hits without the nic site
        orit_hits_df = orit_hits_df[
            (orit_hits_df.nic_start >= orit_hits_df.qstart)
            & (orit_hits_df.nic_end <= orit_hits_df.qend)
        ]
        logger.debug(f"Hits remaining after filtering by nic site presence: {len(orit_hits_df)}")
    if definition == "oritfinder":
        # No nic-site requirement; NaN nic coordinates compare False, so it is recorded instead.
        orit_hits_df["contains_nic"] = (orit_hits_df.nic_start >= orit_hits_df.qstart) & (
            orit_hits_df.nic_end <= orit_hits_df.qend
        )
        orit_hits_df["h_value"] = (
            orit_hits_df.pident / 100 * orit_hits_df.length / orit_hits_df.query_length
        )
        orit_hits_df = orit_hits_df[
            (orit_hits_df.evalue < ORITFINDER_MAX_EVALUE)
            & (orit_hits_df.h_value >= ORITFINDER_MIN_H_VALUE)
        ]
        logger.debug(f"Hits remaining after filtering by H-value: {len(orit_hits_df)}")

    # Add strand information & match start/end of result,
    # sstart < send means (+), sstart > send means (-)
    is_plus = orit_hits_df["sstart"] < orit_hits_df["send"]
    orit_hits_df["strand"] = np.where(is_plus, "+", "-")
    orit_hits_df["start"] = np.where(is_plus, orit_hits_df["sstart"], orit_hits_df["send"])
    orit_hits_df["end"] = np.where(is_plus, orit_hits_df["send"], orit_hits_df["sstart"])
    orit_hits_df = orit_hits_df.drop(columns=["sstart", "send"])
    orit_hits_df = orit_hits_df.rename(
        columns={
            "sseqid": "seq_id",
            "source": "blast_source",
        }
    )
    # Estimate the nic site location
    orit_hits_df["orit_nic_index"] = (
        orit_hits_df["start"] + orit_hits_df["nic_start"] - orit_hits_df["qstart"]
    )

    if "blast_source" not in orit_hits_df.columns:
        orit_hits_df["blast_source"] = "external"

    logger.debug(
        f"Total number of hits found: {len(orit_hits_df)}, "
        f"oriTDB Verified Hits: {len(orit_hits_df[orit_hits_df['blast_source'] == 'oritdb_experimental'])}, "
        f"oriTDB Insilico Hits: {len(orit_hits_df[orit_hits_df['blast_source'] == 'oritdb_insilico'])}, "
        f"StrataDB Hits: {len(orit_hits_df[orit_hits_df['blast_source'] == 'strast'])},"
        f"ManuelDB Hits: {len(orit_hits_df[orit_hits_df['blast_source'] == 'manuel_db'])}"
    )

    orit_hits_df["plen_hit"] = (
        orit_hits_df.qend - orit_hits_df.qstart + 1
    ) / orit_hits_df.query_length

    if definition == "priorit":
        logger.debug(
            f"Dropping hits with less than 20% of the oriT query found in the hit result. "
            f"Number of hits dropped:{len(orit_hits_df[orit_hits_df['plen_hit'] <= 0.2])}"
        )
        orit_hits_df = orit_hits_df[orit_hits_df["plen_hit"] > 0.2].reset_index(drop=True)

    orit_hits_df = orit_hits_df.loc[_filter_overlapping_ranges(orit_hits_df, definition)]
    orit_hits_df["has_complementary_hit"] = orit_hits_df.index.isin(
        _mark_complementary_hits(orit_hits_df)
    )
    logger.debug(f"Total number of hits after cleaning: {len(orit_hits_df)}")
    return orit_hits_df


def _run_blast(
    input_fasta_path: Path,
    orit_queries_fasta_path: Path,
    db_path: Path,
    blast_result_path: Path,
    settings: env.UtilSettings,
    pipeline_config: job_config.PipelineConfig,
    db_title: Optional[str] = None,
    env_var_dict: Optional[dict] = None,
    definition: OritDefinition = "priorit",
):
    logger.debug(f"Running blast on {db_path} with {orit_queries_fasta_path}")
    db_built_marker_path = db_path.with_name(db_path.name + ".built")
    if not db_built_marker_path.exists():
        job_params = pipeline_config.get_job_params("makeblastdb", settings)

        kwargs = {}
        if db_title is not None:
            kwargs["title"] = db_title

        logger.debug(f"Running makeblastdb with job_params: {job_params}")
        wrappers.makeblastdb(
            input_fasta_path,
            db_out=db_path,
            dbtype="nucl",
            job_params=job_params,
            env_var_dict=env_var_dict,
            wait_kwargs=pipeline_config.get_wait_params("makeblastdb"),
            **kwargs,
        )
        db_built_marker_path.touch()

    job_params = pipeline_config.get_job_params("blastn", settings)

    logger.debug(f"Running blastn with job_params: {job_params}")
    task, evalue, dust = "blastn-short", 1e-4, "no"
    if definition == "oritfinder":
        # None leaves dust at BLAST's default, as oriTfinder runs it.
        task, evalue, dust = "blastn", ORITFINDER_MAX_EVALUE, None
    with atomic.atomic_output_path(blast_result_path) as partial_path:
        wrappers.blastn(
            query=orit_queries_fasta_path,
            db=db_path,
            out=partial_path,
            task=task,
            evalue=evalue,
            job_params=job_params,
            env_var_dict=env_var_dict,
            wait_kwargs=pipeline_config.get_wait_params("blastn"),
            dust=dust,
        )


def annotate_orit(
    input_fasta_path: Path,
    orit_queries_fasta_path: Path,
    orit_queries_db_path: Path,
    result_dir_path: Path,
    settings: env.UtilSettings,
    db_title: Optional[str] = None,
    env_var_dict: Optional[dict] = None,
    pipeline_config: job_config.PipelineConfig = job_config.CONFIG,
    work_name: Optional[str] = None,
    definition: OritDefinition = "priorit",
):
    """
    Annotates oriT sites in the subject database using BLAST against a query database.

    :param input_fasta_path: Path to the input FASTA file (e.g. plasmids DBs).
    :param orit_queries_fasta_path: Path to the query FASTA file (oriT sequences).
    :param orit_queries_db_path: Path to the parquet file containing metadata about oriT queries.
    :param result_dir_path: Path where the results will be saved (including intermediate results).
    :param settings: Environment settings.
    :param db_title: Optional title for the BLAST database.
    :param env_var_dict: Optional environment variables for the jobs.
    :param pipeline_config: Configuration for the pipeline jobs.
    :param work_name: A name for the work which will be used to annotate output files
    :param definition: Which rule makes a BLAST hit a known oriT: `priorit` (blastn-short, nic site
        inside the alignment, >20% query coverage) or `oritfinder` (blastn, E < 0.01, H >= 0.49).
        Give each definition its own `work_name`, or the two would share output paths.
    """
    extra_name = f"_{work_name}" if work_name is not None else ""
    blast_result_dir = result_dir_path / "blast"
    db_path = blast_result_dir / f"{input_fasta_path.stem}{extra_name}"
    dbs_result_dir = result_dir_path / "dbs"
    blast_result_path = blast_result_dir / f"{input_fasta_path.stem}{extra_name}_orit_hits.blast"
    orit_hits_path = dbs_result_dir / f"{input_fasta_path.stem}{extra_name}_orit_hits.parquet"

    blast_result_dir.mkdir(parents=True, exist_ok=True)
    dbs_result_dir.mkdir(parents=True, exist_ok=True)

    if orit_hits_path.exists():
        logger.info(
            f"Skipping oriTs annotation for {input_fasta_path} as {orit_hits_path} already exists"
        )
        return

    logger.info(f"Annotating oriTs for {input_fasta_path}")
    _run_blast(
        input_fasta_path,
        orit_queries_fasta_path,
        db_path,
        blast_result_path,
        settings,
        pipeline_config,
        db_title,
        env_var_dict,
        definition,
    )

    orit_hits_df = _process_blast_results(orit_queries_db_path, blast_result_path, definition)
    with atomic.atomic_output_path(orit_hits_path) as partial_path:
        orit_hits_df.to_parquet(partial_path)
