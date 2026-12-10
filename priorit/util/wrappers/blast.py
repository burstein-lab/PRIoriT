from pathlib import Path
from typing import Optional, Union

from priorit.util import jobs


from priorit.util.wrappers.utils import dict_to_flags


def makeblastdb(
    fasta_in: Path | str,
    db_out: Path | str,
    dbtype: str,
    wait: bool = True,
    job_params: Optional[Union[jobs.SlurmJobParams, jobs.PBSJobParams, jobs.JobParams]] = None,
    env_var_dict: Optional[dict] = None,
    wait_kwargs: Optional[dict] = None,
    **kwargs,
) -> jobs.Job:
    """
    Creates a BLAST database using makeblastdb.

    Args:
        fasta_in: Input FASTA file.
        db_out: Path for the output database, (will create multiple files, each with different extension).
        dbtype: Type of database (nucl or prot).
        wait: Whether to wait for the job to complete.
        job_params: A JobParams object for job configuration. If None, a simple bash job is created.
        env_var_dict: a dictionary of environment variable to be passed to job.submit
        wait_kwargs: a dictionary of arguments to be passed to job.wait
        **kwargs: Additional makeblastdb parameters.
    """
    env_script_path = kwargs.pop("env_script_path", None)
    kwargs["in"] = fasta_in
    kwargs["out"] = db_out
    kwargs["dbtype"] = dbtype
    flags = dict_to_flags(kwargs)
    cmd = f"makeblastdb {flags}"

    if job_params:
        job = jobs.Job.from_job_params(job_params, job_script_content=cmd)
    else:
        job = jobs.Job.from_bash_command(cmd, "makeblastdb", env_script_path=env_script_path)

    job.submit(env_var_dict=env_var_dict)
    if wait:
        if not job.wait(**(wait_kwargs or {})):
            raise RuntimeError(job.describe_failure("timed out"))
        job.raise_for_status()
    return job


def blastn(
    query: Path | str,
    db: Path | str,
    out: Path | str,
    task: str = "blastn",
    outfmt: int = 6,
    evalue: float = 1e-4,
    max_target_seqs: int = 1000000,
    wait: bool = True,
    job_params: Optional[Union[jobs.SlurmJobParams, jobs.PBSJobParams, jobs.JobParams]] = None,
    env_var_dict: Optional[dict] = None,
    wait_kwargs: Optional[dict] = None,
    **kwargs,
) -> jobs.Job:
    """
    Runs a blastn search.

    Args:
        query: Specifies the input file containing the nucleotide sequence(s) you want to search with.
        db: Specifies the nucleotide database you want to search against. (Output of makeblastdb)
        out: Output file for the results.
        task: Selects a pre-configured BLAST search task. (e.g. blastn, blastn-short)
        outfmt: The format of the output
        evalue: Number of expected hits of similar quality that could be found just by chance in the DB.
        max_target_seqs: Maximum number of hits (aligned sequences) to return.
        wait: Whether to wait for the job to complete.
        job_params: A JobParams object for job configuration. If None, a simple bash job is created.
        env_var_dict: a dictionary of environment variable to be passed to job.submit
        wait_kwargs: a dictionary of arguments to be passed to job.wait
        **kwargs: Additional blastn parameters.
    """
    env_script_path = kwargs.pop("env_script_path", None)
    kwargs["query"] = query
    kwargs["db"] = db
    kwargs["out"] = out
    kwargs["task"] = task
    kwargs["outfmt"] = outfmt
    kwargs["evalue"] = evalue
    kwargs["max_target_seqs"] = max_target_seqs

    flags = dict_to_flags(kwargs)
    cmd = f"blastn {flags}"

    if job_params:
        job = jobs.Job.from_job_params(job_params, job_script_content=cmd)
    else:
        job = jobs.Job.from_bash_command(cmd, "blastn", env_script_path=env_script_path)

    job.submit(env_var_dict=env_var_dict)
    if wait:
        if not job.wait(**(wait_kwargs or {})):
            raise RuntimeError(job.describe_failure("timed out"))
        job.raise_for_status()
    return job
