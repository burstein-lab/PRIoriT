from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
from pyfaidx import Fasta

from priorit.pipeline.annotation import annotate_orit, annotate_genes, job_config
from priorit.util import atomic, env, wrappers
from priorit.util import logger as util_logger
from priorit.util.bio import dna

logger = util_logger.get_logger()


def create_seqs_db(result_dir_path: Path, fasta_path: Path):
    dbs_result_dir = result_dir_path / "dbs"
    seqs_db_path = dbs_result_dir / f"{fasta_path.stem}_seqs_db.parquet"
    dbs_result_dir.mkdir(parents=True, exist_ok=True)

    logger.debug(f"Parsing sequences information from {fasta_path} to {seqs_db_path}")

    if seqs_db_path.exists():
        logger.debug(f"{seqs_db_path} already exists, skipping")
        return

    seqs_fasta = Fasta(fasta_path)
    entries = []

    for seq_id in seqs_fasta.keys():
        seq_dna = seqs_fasta[seq_id][:].seq
        seq_len = len(seq_dna)
        entries.append([seq_id, seq_dna, seq_len])

    result_df = pd.DataFrame(entries, columns=["seq_id", "seq_dna", "seq_len"]).set_index("seq_id")
    logger.trace(f"Read {len(result_df)} sequences")
    result_df = dna.simplify(result_df)
    logger.debug(f"Saving parsed sequences to {seqs_db_path}")
    with atomic.atomic_output_path(seqs_db_path) as partial_path:
        result_df.to_parquet(partial_path)


@dataclass
class DataPaths:
    input_fasta_path: Path
    orit_query_fasta_path: Path
    orit_queries_db_path: Path
    hmm_profiles_dir: Path


def get_data_paths(input_fasta: Path | str, data_dir: Path | str) -> DataPaths:
    input_fasta = Path(input_fasta)
    return DataPaths(
        input_fasta_path=input_fasta,
        orit_query_fasta_path=Path(data_dir, "orit_queries_new.fa"),
        orit_queries_db_path=Path(data_dir, "orit_queries_db_new.parquet"),
        hmm_profiles_dir=Path(data_dir, "hmm_profiles"),
    )


@wrappers.python_job
def annotate_fasta(
    input_fasta: Path | str,
    work_dir: Path | str,
    data_dir: Path | str,
    result_dir: Path | str,
    use_blast_orit: bool = True,
    use_slurm: bool = True,
    max_cpus: int = 64,  # Used only when use_slurm is True
    max_mem_gb: int = 250,  # Used only when use_slurm is True
    light_logs: bool = False,
    prokka_conda_env: Optional[str] = None,
    hmmer_conda_env: Optional[str] = "hmmer_env",
    stock_prokka: bool = False,
    hmm_proteins_db_size: Optional[int] = None,
):
    pipeline_config = job_config.PipelineConfig(
        use_slurm=use_slurm,
        max_cpus=max_cpus,
        max_mem_gb=max_mem_gb,
        prokka_conda_env=prokka_conda_env,
        hmmer_conda_env=hmmer_conda_env,
    )
    if stock_prokka:
        pipeline_config.qprokka = False
    try:
        work_dir = Path(work_dir)
        data_dir = Path(data_dir)
        result_dir = Path(result_dir)

        settings = env.UtilSettings(
            work_dir=Path(work_dir),
        )
        env_var_dict = {"WORK_DIR": work_dir}
        data_path = get_data_paths(input_fasta, data_dir)

        logger.debug(f"Annotating sequences from fasta file: {input_fasta}")
        logger.debug(
            f"Annotating sequences with configuration: "
            f"work_dir = {work_dir}, "
            f"data_dir = {data_dir}, "
            f"result_dir = {result_dir}, "
            f"use_blast_orit = {use_blast_orit}, "
            f"settings = {settings}"
        )

        if use_blast_orit:
            annotate_orit.annotate_orit(
                data_path.input_fasta_path,
                data_path.orit_query_fasta_path,
                data_path.orit_queries_db_path,
                result_dir,
                settings,
                db_title=f"{data_path.input_fasta_path.stem}_fasta_db",
                env_var_dict=env_var_dict,
                pipeline_config=pipeline_config,
            )

        annotate_genes.annotate_genes(
            data_path.input_fasta_path,
            data_path.hmm_profiles_dir,
            result_dir,
            settings,
            env_var_dict,
            pipeline_config=pipeline_config,
            light_logs=light_logs,
            proteins_db_size=hmm_proteins_db_size,
        )

        create_seqs_db(result_dir, data_path.input_fasta_path)
        logger.info(f"Annotation of {Path(input_fasta).name} done")
    except Exception as e:
        logger.error(f"Annotation of {Path(input_fasta).name} failed: {e}")
