from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from priorit.pipeline.annotation import job_config
from priorit.util import atomic
from priorit.util import configuration as conf
from priorit.util import env
from priorit.util import logger as util_logger
from priorit.util import wrappers
from priorit.util.bio import gff_util

logger = util_logger.get_logger()


from priorit.util.wrappers.hmmer import HMM_FMT, is_hmmsearch_complete

_GFF_COL_NAMES = [
    "seqid",
    "source",
    "type",
    "start",
    "end",
    "score",
    "strand",
    "phase",
    "attributes",
]

_GENES_GROUPS = [
    "anti_defense",
    "biofilm",
    "conjugation",
    "leading_enriched",
    "kegg_subclusters",
]


def _parse_prokka_gff(
    fasta_file: Path,
    prokka_result_dir: Path,
    prokka_df_file: Path,
) -> pd.DataFrame:
    # 1. Truncate Fasta Segment From the GFF
    prokka_out_file = prokka_result_dir / f"{fasta_file.stem}.gff"
    trunc_file = prokka_out_file.with_suffix(".trunc")
    logger.debug(f"Truncating file {prokka_out_file} into {trunc_file}")
    fasta_condition_fn = lambda line: "##FASTA" in line
    gff_util.truncate_file_by_condition(
        prokka_out_file, trunc_file, fasta_condition_fn, force=True
    )

    # 2. Read The truncated GFF into a Dataframe and save it
    logger.debug(f"Reading file {trunc_file} to a dataframe")
    gff_df = pd.read_csv(trunc_file, sep="\t", comment="#", header=None, names=_GFF_COL_NAMES)
    final_df = gff_util.parse_gff_attributes(gff_df)
    logger.debug(f"Parsed {len(final_df)} genes from GFF file.")
    with atomic.atomic_output_path(prokka_df_file) as partial_path:
        final_df.to_parquet(partial_path)

    logger.debug(f"Saved annotation dataframe to {prokka_df_file}")

    return final_df


def _run_prokka_pipeline(
    fasta_file: Path,
    prokka_result_dir: Path,
    prokka_df_file: Path,
    settings: env.UtilSettings,
    pipeline_config: job_config.PipelineConfig,
    env_var_dict: Optional[dict] = None,
) -> pd.DataFrame:
    if prokka_df_file.exists():
        logger.info("Reusing prokka gene calls from an earlier run")
        return pd.read_parquet(prokka_df_file)
    logger.info("Calling genes with prokka")

    job_params = pipeline_config.get_job_params("prokka", settings)
    logger.trace(f"Running prokka with job params: {job_params} on {fasta_file}")
    wrappers.prokka(
        fasta_file,
        prokka_result_dir,
        job_params=job_params,
        env_var_dict=env_var_dict,
        wait_kwargs=pipeline_config.get_wait_params("prokka"),
        conda_env=pipeline_config.prokka_conda_env,
        qprokka=pipeline_config.qprokka,
    )

    proteins_df = _parse_prokka_gff(fasta_file, prokka_result_dir, prokka_df_file)
    logger.info(f"Prokka called {len(proteins_df):,} genes")
    if proteins_df.empty:
        logger.warning(f"Prokka called no genes in {fasta_file.name}; it cannot be scored")
    return proteins_df


def _run_hmm_searches(
    name: str,
    prokka_orf_file: Path,
    hmm_profiles_dir: Path,
    hmm_result_dir: Path,
    settings: env.UtilSettings,
    pipeline_config: job_config.PipelineConfig,
    proteins_db_size: Optional[int] = None,
    light_logs: bool = False,
):
    job_params = pipeline_config.get_job_params("hmmsearch", settings)

    if light_logs:
        # hmmsearch have very verbose loggings, if the pipeline works well, it is safe to disable them
        job_params.job_logs_dir = None

    for group_number, group_name in enumerate(_GENES_GROUPS, start=1):
        search_label = f"HMM profile search {group_number}/{len(_GENES_GROUPS)} ({group_name})"
        profiles_db_file_path = Path(hmm_profiles_dir, f"{group_name}.hmm.db")
        result_file_path = Path(hmm_result_dir, f"{name}_{group_name}_genes.tbl")
        if is_hmmsearch_complete(result_file_path):
            logger.info(f"Reusing {search_label} from an earlier run")
            continue
        logger.info(search_label)

        logger.trace(
            f"Running hmmsearch with job params: {job_params} on {prokka_orf_file} with {profiles_db_file_path}"
        )
        wrappers.hmmsearch(
            proteins_file=prokka_orf_file,
            profiles_db=profiles_db_file_path,
            out_file=result_file_path,
            proteins_db_size=proteins_db_size,
            job_params=job_params,
            wait_kwargs=pipeline_config.get_wait_params("hmmsearch"),
            conda_env=pipeline_config.hmmer_conda_env,
        )


def _parse_hmmer_result(
    profile_name: str, hmmer_result_path: Path, name: str, e_value_cutoff: float = 1.0e-08
) -> pd.DataFrame:
    target_col_idx = HMM_FMT.index("target_name")
    query_col_idx = HMM_FMT.index("query_name")
    evalue_col_idx = HMM_FMT.index("seq_e_value")

    df = (
        pd.read_csv(
            hmmer_result_path / f"{name}_{profile_name}_genes.tbl",
            sep=r"\s+",
            skiprows=3,
            comment="#",
            header=None,
            names=["target_name", "query_name", "seq_e_value"],
            usecols=[target_col_idx, query_col_idx, evalue_col_idx],
        )
        .rename(
            columns={
                "target_name": "protein_name",
                "query_name": "profile_name",
                "seq_e_value": "e_value",
            }
        )
        .loc[lambda d: d["e_value"] <= e_value_cutoff]
        .sort_values(["protein_name", "e_value"])
        .drop_duplicates("protein_name")
        .set_index("protein_name")
    )
    logger.debug(f"Parsed {len(df)} hits for profile {profile_name} (cutoff={e_value_cutoff})")
    return df


def _merge_gene_groups(df: pd.DataFrame, hmm_groups: dict[str, pd.DataFrame]) -> pd.DataFrame:
    logger.debug("Merging gene groups")
    for group_name, group_df in hmm_groups.items():
        logger.trace(f"Merge genes from group {group_name}")
        if group_name == "leading_enriched":
            group_df["profile_name"] = "cluster_" + group_df["profile_name"].astype(str)
        group_df = group_df.rename(
            columns={
                "profile_name": f"{group_name}_gene_id",
                "e_value": f"{group_name}_e_value",
            }
        )
        df = df.merge(group_df, left_on="ID", right_index=True, how="left")
    logger.debug(f"Merged dataframe shape: {df.shape}")
    return df


def _pick_best_profile(df: pd.DataFrame) -> pd.DataFrame:
    df["e_value"] = np.nan

    for group in _GENES_GROUPS:
        gene_id_col = f"{group}_gene_id"
        e_value_col = f"{group}_e_value"
        condition = (df[gene_id_col].notna()) & (
            df["e_value"].isna() | (df[e_value_col] < df["e_value"])
        )
        df.loc[condition, "gene_id"] = df[gene_id_col]
        df.loc[condition, "e_value"] = df[e_value_col]

    return df


def _apply_functional_groupings(
    df: pd.DataFrame, grouping_cfg: conf.ProfileGroupsConfig
) -> pd.DataFrame:
    # General KEGG Annotation
    pattern = r"^K[0-9]{5}\.[0-9]+"
    mask_gene = df["gene_id"].str.match(pattern, na=False)
    mask_note = df["note"].str.match(pattern, na=False)
    df["gene_ko"] = df["gene_id"].where(mask_gene, df["note"].where(mask_note, pd.NA))

    # Anti Defense/ Defense Group
    df["is_anti_defense"] = df["anti_defense_gene_id"].isin(grouping_cfg.anti_defense)
    df["is_defense"] = df["anti_defense_gene_id"].notna() & ~df["is_anti_defense"]

    # Conjugation Group
    cols = {
        "is_tram": grouping_cfg.tram,
        "is_t4cp": grouping_cfg.t4cp,
        "is_t4ss": grouping_cfg.t4ss,
        "is_t4ss_auxiliary": grouping_cfg.t4ss_aux,
        "is_relaxase_auxiliary": grouping_cfg.relaxase_aux,
        "is_t6ss": grouping_cfg.t6ss,
    }
    for col_name, group in cols.items():
        df[col_name] = df["gene_id"].isin(group) | df["conjugation_gene_id"].isin(group)
    df["mobility_group"] = df["gene_id"].map(grouping_cfg.relaxase_to_mobility)
    df["mobility_group"] = df["mobility_group"].fillna(
        df["conjugation_gene_id"].map(grouping_cfg.relaxase_to_mobility)
    )

    # Genes enriched in leading region Group
    df["is_leading_enriched"] = df["leading_enriched_gene_id"].notna()

    # Biofilm Group
    df["is_biofilm"] = df["biofilm_gene_id"].notna()

    df["locus_id"] = (
        df["seq_id"].astype(str)
        + "_"
        + df["start"].astype(str)
        + "_"
        + df["end"].astype(str)
        + "_"
        + df["strand"].astype(str)
    )

    df = df[
        [
            "locus_id",
            "seq_id",
            "start",
            "end",
            "strand",
            "gene_id",
            "e_value",
            "gene_ko",
            "mobility_group",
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
    ]

    return df.set_index("locus_id")


def _aggregate_annotations(
    gene_db_path: Path, hmm_result_dir: Path, genes_df: pd.DataFrame, name: str
):
    if gene_db_path.exists():
        logger.debug(f"Skipping gene annotation aggregation, as {gene_db_path} already exists")
        return

    grouping_cfg = conf.ProfileGroupsConfig()
    hmm_groups = {
        group: _parse_hmmer_result(group, hmm_result_dir, name) for group in _GENES_GROUPS
    }
    logger.debug(f"Collecting gene annotations to {gene_db_path}")
    logger.trace(f"Gene grouping configuration is {grouping_cfg}")
    # Replace the "product" column with the "note" column (overcome prokka fix when
    # product column is not formated as they want)
    genes_df["product"] = (
        genes_df["product"].replace("hypothetical protein", pd.NA).fillna(genes_df["note"])
    )
    gene_df = genes_df.rename(columns={"product": "gene_id", "seqid": "seq_id"})

    gene_df = _merge_gene_groups(gene_df, hmm_groups)
    gene_df = _pick_best_profile(gene_df)
    gene_df = _apply_functional_groupings(gene_df, grouping_cfg)
    logger.debug(f"Final gene dataframe shape: {gene_df.shape}, columns are f{gene_df.columns}")
    with atomic.atomic_output_path(gene_db_path) as partial_path:
        gene_df.to_parquet(partial_path)
    logger.debug(f"Finished collecting gene annotations to {gene_db_path}")


def annotate_genes(
    input_fasta_path: Path,
    hmm_profiles_dir: Path,
    result_dir_path: Path,
    settings: env.UtilSettings,
    env_var_dict: Optional[dict] = None,
    pipeline_config: job_config.PipelineConfig = job_config.CONFIG,
    light_logs: bool = False,
    proteins_db_size: Optional[int] = None,
):
    """
    Annotate genes in a FASTA file using Prokka and HMMER.

    This function runs Prokka to identify ORFs and then runs HMMER against several
    profile databases to annotate the genes. The results are aggregated into a
    single Parquet file.

    Args:
        :param input_fasta_path: Path to the input FASTA file.
        :param hmm_profiles_dir: Directory containing HMM profile databases.
        :param result_dir_path: Path where the results will be saved (including intermediate results).
        :param settings: Utility settings for job execution.
        :param env_var_dict: Optional dictionary of environment variables for the jobs.
        :param pipeline_config: Configuration for the pipeline jobs.
        :param proteins_db_size: The hmmsearch -Z, which scales every E-value. None takes the
            number of prokka features in this fasta.
    """
    logger.debug(f"Annotating genes for {input_fasta_path}")

    name = input_fasta_path.stem
    prokka_result_dir = result_dir_path / "prokka"
    dbs_result_dir = result_dir_path / "dbs"
    hmm_result_dir = result_dir_path / "hmm"
    prokka_orf_file = prokka_result_dir / f"{input_fasta_path.stem}.faa"
    prokka_df_file = prokka_result_dir / f"{input_fasta_path.stem}.parquet"
    gene_db_path = dbs_result_dir / f"{input_fasta_path.stem}_genes_db.parquet"

    prokka_result_dir.mkdir(parents=True, exist_ok=True)
    hmm_result_dir.mkdir(parents=True, exist_ok=True)
    dbs_result_dir.mkdir(parents=True, exist_ok=True)

    proteins_df = _run_prokka_pipeline(
        input_fasta_path,
        prokka_result_dir,
        prokka_df_file,
        settings,
        pipeline_config,
        env_var_dict=env_var_dict,
    )

    _run_hmm_searches(
        name,
        prokka_orf_file,
        hmm_profiles_dir,
        hmm_result_dir,
        settings,
        pipeline_config,
        len(proteins_df) if proteins_db_size is None else proteins_db_size,
        light_logs,
    )

    _aggregate_annotations(gene_db_path, hmm_result_dir, proteins_df, name)
