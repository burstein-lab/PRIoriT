from dataclasses import dataclass, field
from typing import Optional

from priorit.util import env, jobs


@dataclass
class JobResource:
    cpus: int
    mem_gb: int
    max_wait_time_seconds: int
    sleep_interval: int


@dataclass
class PipelineConfig:
    use_slurm: bool = True

    prokka_conda_env: Optional[str] = None
    hmmer_conda_env: Optional[str] = "hmmer_env"

    qprokka: bool = True

    # Global Constraints
    max_cpus: int = 64
    max_mem_gb: int = 250

    # Job Definitions
    resources: dict[str, JobResource] = field(
        default_factory=lambda: {
            "prokka": JobResource(4, 4, 60 * 60 * 24, 10),
            "hmmsearch": JobResource(2, 8, 60 * 60 * 24, 10),
            "makeblastdb": JobResource(1, 4, 60 * 60, 10),
            "blastn": JobResource(16, 64, 60 * 60 * 4, 10),
            "mmseqs_easy_cluster": JobResource(64, 250, 60 * 60 * 24, 10),
            "cd_hit": JobResource(64, 250, 60 * 60 * 24, 10),
        }
    )

    def get_job_params(self, job_name: str, settings: env.UtilSettings):
        if self.use_slurm and (res := self.resources.get(job_name)):
            settings.tau_slurm_cpus_per_task = min(self.max_cpus, res.cpus)
            settings.tau_slurm_mem_per_cpu = f"{min(self.max_mem_gb, res.mem_gb)}G"
        scheduler_type = jobs.SchedulerType.SLURM if self.use_slurm else jobs.SchedulerType.BASH
        params = jobs.JobParams.from_settings(
            job_name,
            settings,
            scheduler_type=scheduler_type,
        )
        if job_name == "prokka" and settings.prokka_job_env_script:
            params.job_env_script_path = settings.prokka_job_env_script
        return params

    def get_wait_params(self, job_name: str) -> dict:
        res = self.resources.get(job_name)
        return {
            "max_wait_time_seconds": res.max_wait_time_seconds,
            "sleep_interval": res.sleep_interval,
        }


CONFIG = PipelineConfig()
