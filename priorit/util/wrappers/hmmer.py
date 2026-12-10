import os
from pathlib import Path
from typing import Union, Optional

from priorit.util import jobs
from priorit.util import logger as util_logger
from priorit.util.wrappers.utils import dict_to_flags

logger = util_logger.get_logger()


HMM_FMT = [
    "target_name",
    "target_accession",
    "query_name",
    "query_accession",
    "seq_e_value",
    "seq_score",
    "seq_bias",
    "domain_e_value",
    "domain_score",
    "domain_bias",
    "exp",
    "reg",
    "clu",
    "ov",
    "env",
    "dom",
    "rep",
    "inc",
    "target_description",
]


def is_hmmsearch_complete(tblout_path: Path) -> bool:
    if not tblout_path.exists() or tblout_path.stat().st_size == 0:
        return False
    # Open in binary mode because text mode doesn't support seeking from the end
    with open(tblout_path, "rb") as f:
        # Read last 100 bytes, it should be enough to find the marker and save in disk operations.
        f.seek(0, os.SEEK_END)  # Move to end of file
        file_size = f.tell()  # Calculate its position
        seek_offset = min(100, file_size)  # Get the last 100 bytes from the end
        f.seek(-seek_offset, os.SEEK_END)
        last_lines = f.read().decode("utf-8", errors="ignore").splitlines()
        non_empty_lines = [l.strip() for l in last_lines if l.strip()]
        return bool(non_empty_lines) and non_empty_lines[-1] == "# [ok]"


def hmmsearch(
    proteins_file: Path | str,
    profiles_db: Path | str,
    out_file: Path | str,
    proteins_db_size: Optional[int] = None,
    wait: bool = True,
    job_params: Optional[Union[jobs.SlurmJobParams, jobs.PBSJobParams, jobs.JobParams]] = None,
    env_var_dict: Optional[dict] = None,
    wait_kwargs: Optional[dict] = None,
    conda_env: Optional[str] = "hmmer_env",
    **kwargs,
) -> jobs.Job:
    """
    Runs hmmsearch to search profile(s) against a sequence database.

    Args:
        proteins_file: The input file with proteins to search on.
        profiles_db: The HMM profiles database file.
        out_file: The output of the hmmsearch result
        proteins_db_size: Estimated size of the proteins database, can be used to calibrate the e-value across runs.
        wait: Whether to wait for the job to complete.
        job_params: A JobParams object for job configuration. If None, a simple bash job is created.
        env_var_dict: a dictionary of environment variable to be passed to job.submit
        wait_kwargs: a dictionary of arguments to be passed to job.wait
        conda_env: The conda environment to use (defaults to 'hmmer_env').
        **kwargs: Additional blastn parameters.
    """
    env_script_path = kwargs.pop("env_script_path", None)
    kwargs["tblout"] = out_file
    if proteins_db_size is not None:
        kwargs["Z"] = proteins_db_size

    flags = dict_to_flags(kwargs, auto_prefix=True)
    base_cmd = f"hmmsearch {flags} {str(profiles_db)} {str(proteins_file)}"
    if conda_env:
        cmd = f"conda run --no-capture-output -n {conda_env} {base_cmd}"
    else:
        cmd = base_cmd

    if job_params:
        job = jobs.Job.from_job_params(job_params, job_script_content=cmd)
    else:
        job = jobs.Job.from_bash_command(cmd, "hmmsearch", env_script_path=env_script_path)

    job.submit(env_var_dict=env_var_dict)
    if wait:
        success = job.wait(**(wait_kwargs or {}))
        profiles_name = Path(profiles_db).name
        if not success:
            raise RuntimeError(job.describe_failure(f"with {profiles_name} timed out"))
        if isinstance(job, jobs.BashJob) and job.process and job.process.returncode != 0:
            raise RuntimeError(
                job.describe_failure(
                    f"with {profiles_name} failed with exit code {job.process.returncode}"
                )
            )
        if not is_hmmsearch_complete(Path(out_file)):
            raise RuntimeError(
                f"hmmsearch with {profiles_name} finished, but its result {Path(out_file).name} "
                f"is incomplete"
            )
    return job
