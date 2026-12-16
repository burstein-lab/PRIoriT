from pathlib import Path
from typing import Optional

from pydantic import BaseModel


class UtilSettings(BaseModel):
    """
    Settings of the job runner. Values come only from the arguments given at initialization,
    such as UtilSettings(work_dir="./dir", scheduler_type="slurm"), and otherwise from the
    defaults below. Nothing is read from environment variables or configuration files.

    Fields:
    -------

    The following fields are related to the interface with the workload manager (Slurm or HPC)
        username: The username submitting the jobs
        scheduler_type: The type of scheduler to use (slurm, pbs, bash).
        job_name_prefix: A prefix for job names.
        job_extra_lines: Extra lines to add to the job header, can be used to add unsupported Slurm/PBS options.
        job_env_script: Shell script prepended to every job. None runs jobs without one.
        prokka_job_env_script: Replaces job_env_script for prokka jobs.

    Slurm Settings:
        tau_slurm_account: The Slurm account to use.
        tau_slurm_partition: The Slurm partition to use.
        tau_slurm_timeout: The timeout for Slurm jobs.
        tau_slurm_num_tasks: The number of tasks for Slurm jobs.
        tau_slurm_cpus_per_task: The number of CPUs per task for Slurm jobs.
        tau_slurm_mem_per_cpu: The memory per CPU for Slurm jobs.
        tau_slurm_gres: Specifying resources for Slurm Jobs (Specifically GPU).
        tau_slurm_gpus_per_task: The number of GPUs per task for Slurm jobs.
        tau_slurm_qos: The Quality of Service group for the Slurm jobs.

    PBS Settings:
        pbs_queue: The PBS queue to use.
        pbs_cpus: The number of CPUs for PBS jobs.
        pbs_mem: The memory for PBS jobs.
        pbs_join_output_and_error: Whether to join output and error files for PBS jobs.
        pbs_export_env: Whether to export environment variables for PBS jobs.
    """

    username: Optional[str] = None
    scheduler_type: str = "bash"

    # Common job settings
    job_name_prefix: Optional[str] = None
    job_extra_lines: Optional[str] = None
    job_venv_dir: Optional[str] = None
    project_root: Optional[Path] = None
    work_dir: Optional[Path] = None
    job_env_script: Optional[Path] = None
    prokka_job_env_script: Optional[Path] = None

    # Slurm settings
    tau_slurm_account: Optional[str] = None
    tau_slurm_partition: Optional[str] = None
    tau_slurm_timeout: Optional[str] = None
    tau_slurm_num_tasks: Optional[int] = None
    tau_slurm_cpus_per_task: Optional[int] = None
    tau_slurm_mem_per_cpu: Optional[str] = None
    tau_slurm_gres: Optional[str] = None
    tau_slurm_gpus_per_task: Optional[int] = None
    tau_slurm_qos: Optional[str] = None
    tau_slurm_nodes: Optional[int] = None
    tau_slurm_nodelist: Optional[str] = None

    # PBS settings
    pbs_queue: Optional[str] = None
    pbs_cpus: Optional[int] = None
    pbs_mem: Optional[str] = None
    pbs_join_output_and_error: bool = False
    pbs_export_env: bool = False
