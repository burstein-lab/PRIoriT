import os
import subprocess
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, IO
from typing import Optional, List

from pydantic import BaseModel

from priorit.util import env
from priorit.util import logger as util_logger

logger = util_logger.get_logger()

HEARTBEAT_INTERVAL_SECONDS = 300


class SchedulerType(str, Enum):
    SLURM = "slurm"
    PBS = "pbs"
    # Note: Bash overrides most of the behaviors with a special logic,
    #       hence it doesn't implement the cmds below.
    BASH = "bash"

    def __str__(self) -> str:
        return self.value

    def submit_cmd(self) -> str:
        match self:
            case SchedulerType.SLURM:
                return "sbatch"
            case SchedulerType.PBS:
                return "qsub"
            case _:
                raise ValueError(f"Submit command not defined for scheduler type: {str(self)}")

    def stat_cmd(self) -> str:
        match self:
            case SchedulerType.SLURM:
                return "squeue --job"
            case SchedulerType.PBS:
                return "qstat"
            case _:
                raise ValueError(f"Stat command not defined for scheduler type: {str(self)}")

    def user_stat_cmd(self, username: str) -> str:
        match self:
            case SchedulerType.SLURM:
                return f"squeue -u {username}"
            case SchedulerType.PBS:
                return f"qstat -wu {username}"
            case _:
                raise ValueError(f"Stat command not defined for scheduler type: {str(self)}")

    def unknown_job_error(self, job_id: str) -> str:
        match self:
            case SchedulerType.SLURM:
                return "slurm_load_jobs error: Invalid job id specified"
            case SchedulerType.PBS:
                return f"qstat: Unknown Job Id {job_id}"
            case _:
                raise ValueError(f"Stat command not defined for scheduler type: {str(self)}")


def _create_env_var_str(env_var_dict: Optional[dict]) -> str:
    if not env_var_dict:
        return ""
    return " ".join(f"{key}={value}" for key, value in env_var_dict.items())


class JobParams(BaseModel):
    job_name: str
    job_logs_dir: Optional[Path] = None
    job_env_script_path: Optional[Path] = None
    job_extra_lines: Optional[str] = None
    job_venv_dir: Optional[str] = None
    project_root: Optional[Path] = None

    @staticmethod
    def from_settings(
        job_name: str,
        settings: env.UtilSettings,
        scheduler_type: Optional[SchedulerType] = None,
        **kwargs: Any,
    ) -> "JobParams":
        effective_scheduler_type = scheduler_type or settings.scheduler_type

        if settings.job_name_prefix:
            job_name = f"{settings.job_name_prefix}_{job_name}"

        job_logs_dir = settings.work_dir / "logs" if settings.work_dir else None

        params: dict[str, Any] = {
            "job_name": job_name,
            "job_logs_dir": job_logs_dir,
            "job_env_script_path": settings.job_env_script,
            "job_extra_lines": settings.job_extra_lines,
            "job_venv_dir": settings.job_venv_dir,
            "project_root": settings.project_root,
        }

        if effective_scheduler_type == SchedulerType.SLURM:
            slurm_params: dict[str, Any] = {
                "account": settings.tau_slurm_account,
                "partition": settings.tau_slurm_partition,
                "timeout": settings.tau_slurm_timeout,
                "num_tasks": settings.tau_slurm_num_tasks,
                "cpus_per_task": settings.tau_slurm_cpus_per_task,
                "mem_per_cpu": settings.tau_slurm_mem_per_cpu,
                "gres": settings.tau_slurm_gres,
                "gpus_per_task": settings.tau_slurm_gpus_per_task,
                "qos": settings.tau_slurm_qos,
                "nodes": settings.tau_slurm_nodes,
                "nodelist": settings.tau_slurm_nodelist,
            }
            params.update(slurm_params)
            params.update(kwargs)

            if (
                "output_file" not in kwargs
                and params.get("job_name")
                and params.get("job_logs_dir")
            ):
                params["output_file"] = params["job_logs_dir"] / f'{params["job_name"]}_%j.out'
            if (
                "error_file" not in kwargs
                and params.get("job_name")
                and params.get("job_logs_dir")
            ):
                params["error_file"] = params["job_logs_dir"] / f'{params["job_name"]}_%j.err'
            return SlurmJobParams(**params)
        elif effective_scheduler_type == SchedulerType.PBS:
            pbs_params: dict[str, Any] = {
                "queue": settings.pbs_queue,
                "cpus": settings.pbs_cpus,
                "mem": settings.pbs_mem,
                "join_output_and_error": settings.pbs_join_output_and_error,
                "export_env": settings.pbs_export_env,
            }
            params.update(pbs_params)
            params.update(kwargs)

            if (
                "output_file" not in kwargs
                and params.get("job_name")
                and params.get("job_logs_dir")
            ):
                params["output_file"] = params["job_logs_dir"] / f'{params["job_name"]}.pbs.out'
            return PBSJobParams(**params)
        elif effective_scheduler_type == SchedulerType.BASH:
            params.update(kwargs)
            return JobParams(**params)
        else:
            raise ValueError(f"Unsupported scheduler type: {effective_scheduler_type}")


class SlurmJobParams(JobParams):
    account: Optional[str] = None
    partition: Optional[str] = None
    timeout: Optional[str] = None
    num_tasks: Optional[int] = None
    cpus_per_task: Optional[int] = None
    mem_per_cpu: Optional[str] = None
    gres: Optional[str] = None
    gpus_per_task: Optional[int] = None
    qos: Optional[str] = None
    nodes: Optional[int] = None
    nodelist: Optional[str] = None
    output_file: Optional[Path] = None
    error_file: Optional[Path] = None


class PBSJobParams(JobParams):
    queue: Optional[str] = None
    cpus: Optional[int] = None
    mem: Optional[str] = None
    output_file: Optional[Path] = None
    join_output_and_error: bool = False
    export_env: bool = False


class Job(ABC):
    def __init__(
        self,
        params: JobParams,
        job_script_path: Optional[Path | str] = None,
        job_script_content: Optional[str] = None,
    ):
        super().__init__()
        if not job_script_path and not job_script_content:
            raise ValueError("Either job_script_path or job_script_content must be provided.")
        if job_script_path and job_script_content:
            raise ValueError("Only one of job_script_path or job_script_content can be provided.")

        self.job_id: Optional[str] = None
        self.params = params
        self.stderr_path: Optional[Path] = None
        self._job_script_path = Path(job_script_path) if job_script_path else None
        self._job_script_content = job_script_content

    @classmethod
    def from_job_params(
        cls,
        params: JobParams,
        job_script_path: Optional[Path | str] = None,
        job_script_content: Optional[str] = None,
    ) -> "Job":
        """Creates a Job instance based on the type of JobParams."""
        if isinstance(params, SlurmJobParams):
            return SlurmJob(params, job_script_path, job_script_content)
        elif isinstance(params, PBSJobParams):
            return PBSJob(params, job_script_path, job_script_content)
        elif isinstance(params, JobParams):
            return BashJob(params, job_script_path, job_script_content)
        else:
            raise TypeError(f"Unsupported JobParams type: {type(params)}")

    @classmethod
    def from_bash_command(
        cls, command: str, job_name: str, env_script_path: Optional[Path] = None
    ) -> "Job":
        """Creates a simple BashJob from a command string."""
        params = JobParams(job_name=job_name, job_env_script_path=env_script_path)
        return BashJob(
            params=params,
            job_script_content=command,
        )

    @property
    @abstractmethod
    def scheduler_type(self) -> SchedulerType:
        """The type of scheduler this job is for."""

    @abstractmethod
    def _get_header(self) -> str:
        """Generates the scheduler-specific header for the script."""

    def to_script(self) -> str:
        """Generates the full script content for the job."""
        header = self._get_header()
        setup_content = (
            self.params.job_env_script_path.read_text() if self.params.job_env_script_path else ""
        )
        main_content = self._job_script_content or (
            self._job_script_path.read_text() if self._job_script_path else ""
        )

        shebang = "#!/bin/bash"
        if main_content.startswith("#!"):
            shebang, main_content = main_content.split("\n", 1)
        elif setup_content.startswith("#!"):
            shebang, setup_content = setup_content.split("\n", 1)

        injected_vars = []
        if self.params.project_root:
            injected_vars.append(f'export PROJECT_ROOT="{self.params.project_root}"')
        if self.params.job_venv_dir:
            injected_vars.append(f'export JOB_VENV_DIR="{self.params.job_venv_dir}"')

        injected_vars_str = "\n".join(injected_vars)
        if injected_vars_str and setup_content:
            setup_content = f"{injected_vars_str}\n\n{setup_content}"

        return "\n\n".join(filter(None, [shebang, header, setup_content, main_content.lstrip()]))

    def submit(self, env_var_dict: Optional[dict] = None) -> Optional[str]:
        """Submits the job to the scheduler and sets the job_id."""
        scheduler = self.scheduler_type
        try:
            script_content = self.to_script()

            # Create the environment variable string
            env_var_str = _create_env_var_str(env_var_dict)

            # Submit the scheduler job using a subprocess
            cmd = f"{env_var_str} {scheduler.submit_cmd()}"

            logger.trace(f"Submitting job script:\n{script_content}")
            logger.trace(f"Submitting job with command: {cmd}")

            result = subprocess.run(
                cmd,
                shell=True,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                input=script_content,
            )

            # Retrieve job ID from the output of scheduler
            job_id = result.stdout.strip()
            if not job_id:
                logger.info(f"Job submission failed. Error: {result.stderr}")
                return None

            if scheduler == SchedulerType.SLURM:
                job_id = job_id.split()[-1]

            self.job_id = job_id
            logger.info(f"Job submitted successfully with Job ID: {self.job_id}")
            return self.job_id

        except subprocess.CalledProcessError as e:
            logger.error(f"Error submitting {scheduler} job: {e.stderr}")
            raise
        except Exception as e:
            logger.error(f"An unexpected error occurred submitting {scheduler} job: {e}")
            raise

    def wait(self, max_wait_time_seconds: int = 600, sleep_interval: int = 30) -> bool:
        """Waits for the job to complete."""
        if not self.job_id:
            raise ValueError("Job has not been submitted. Cannot wait.")
        return Job.wait_for_job(
            self.job_id,
            self.scheduler_type,
            max_wait_time_seconds,
            sleep_interval,
        )

    def exit_status(self) -> Optional[int]:
        """
        The job's exit code, or None when the scheduler cannot report one.
        """
        return None

    def describe_failure(self, problem: str) -> str:
        message = f"{self.params.job_name} {problem} (job {self.job_id})"
        if self.stderr_path is not None:
            message += f"; its error output is in {self.stderr_path}"
        return message

    def raise_for_status(self) -> None:
        """Raise if the job reported a non-zero exit code."""
        status = self.exit_status()
        if status not in (None, 0):
            raise RuntimeError(self.describe_failure(f"failed with exit code {status}"))

    @classmethod
    def count(cls, env_conf: env.UtilSettings, jobs: List["Job"]) -> int:
        """Counts the number of running jobs from a list of Job objects."""
        if not jobs:
            return 0

        bash_job_count = 0
        jobs_by_scheduler = defaultdict(list)
        for job in jobs:
            if not job.job_id:
                continue

            if isinstance(job, BashJob):
                if job.is_running():
                    bash_job_count += 1
            else:
                jobs_by_scheduler[job.scheduler_type].append(job.job_id)

        total_count = bash_job_count
        for scheduler, job_ids in jobs_by_scheduler.items():
            total_count += cls.count_jobs(env_conf, job_ids, scheduler)

        return total_count

    @staticmethod
    def count_jobs(
        env_conf: env.UtilSettings,
        job_ids: List[str],
        scheduler: SchedulerType,
    ) -> int:
        """Counts the number of running jobs from a list of raw job IDs."""
        if not job_ids:
            return 0

        if scheduler == SchedulerType.BASH:
            count = 0
            for job_id in job_ids:
                try:
                    os.kill(int(job_id), 0)
                    count += 1
                except OSError:
                    # This is ok, this is the os.kill behavior when a job is done running
                    continue
            return count
        else:
            job_ids_str = "|".join(job_ids)
            cmd = f"{scheduler.user_stat_cmd(env_conf.username)} | grep -E ' (Q|R|PD) ' | grep -E '({job_ids_str})' | wc -l"
            try:
                result = subprocess.run(
                    cmd,
                    shell=True,
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                job_count = int(result.stdout.strip())
                logger.trace(f"Counted {job_count} running jobs, locally")
                return job_count
            except Exception as e:
                logger.error(f"Error counting jobs for {scheduler}: {e}")
                raise

    @staticmethod
    def wait_for_job(
        job_id: str,
        scheduler: SchedulerType,
        max_wait_time_seconds: int = 600,
        sleep_interval: int = 30,
    ) -> bool:
        """Waits for a job to complete."""
        start_time = time.time()
        while True:
            try:
                result = subprocess.run(
                    f"{scheduler.stat_cmd()} {job_id}",
                    shell=True,
                    check=False,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                if result.stderr.strip() == scheduler.unknown_job_error(job_id):
                    logger.info(f"Job {job_id} finished running.")
                    return True
                elif scheduler == SchedulerType.SLURM and job_id not in result.stdout.strip():
                    logger.info(f"Job {job_id} finished running.")
                    return True
            except subprocess.CalledProcessError:
                logger.info(f"Job {job_id} finished running.")
                return True
            except Exception as e:
                logger.error(f"An unexpected error occurred while waiting for job {job_id}: {e}")
                raise

            if time.time() - start_time >= max_wait_time_seconds:
                logger.warning(f"Timeout waiting for job {job_id}.")
                return False

            logger.trace(f"Job {job_id} is still running. Waiting...")
            time.sleep(sleep_interval)


class SlurmJob(Job):
    def __init__(
        self,
        params: SlurmJobParams,
        job_script_path: Optional[Path | str] = None,
        job_script_content: Optional[str] = None,
    ):
        super().__init__(params, job_script_path, job_script_content)
        self.params: SlurmJobParams = params

    @property
    def scheduler_type(self) -> SchedulerType:
        return SchedulerType.SLURM

    def exit_status(self) -> Optional[int]:
        if not self.job_id:
            return None
        result = subprocess.run(
            f"sacct -j {self.job_id} --format=ExitCode --noheader --parsable2",
            shell=True,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        # One line per step; the first is the job itself, formatted "<exit>:<signal>".
        for line in result.stdout.splitlines():
            code = line.strip().split(":")[0]
            if code.isdigit():
                return int(code)
        logger.debug(f"sacct reported no exit code for job {self.job_id}")
        return None

    def _get_header(self) -> str:
        sbatch_options = {
            "job-name": self.params.job_name,
            "account": self.params.account,
            "partition": self.params.partition,
            "time": self.params.timeout,
            "ntasks": self.params.num_tasks,
            "cpus-per-task": self.params.cpus_per_task,
            "mem": self.params.mem_per_cpu,
            "gres": self.params.gres,
            "gpus-per-task": self.params.gpus_per_task,
            "qos": self.params.qos,
            "nodes": self.params.nodes,
            "nodelist": self.params.nodelist,
            "output": self.params.output_file,
            "error": self.params.error_file,
        }
        script_parts = [
            f"#SBATCH --{key}={value}"
            for key, value in sbatch_options.items()
            if value is not None
        ]
        if self.params.job_extra_lines:
            script_parts.append(self.params.job_extra_lines)
        return "\n".join(script_parts)


class PBSJob(Job):
    def __init__(
        self,
        params: PBSJobParams,
        job_script_path: Optional[Path | str] = None,
        job_script_content: Optional[str] = None,
    ):
        super().__init__(params, job_script_path, job_script_content)
        self.params: PBSJobParams = params

    @property
    def scheduler_type(self) -> SchedulerType:
        return SchedulerType.PBS

    def _get_header(self) -> str:
        script_parts = []
        if self.params.job_name:
            script_parts.append(f"#PBS -N {self.params.job_name}")
        if self.params.queue:
            script_parts.append(f"#PBS -q {self.params.queue}")

        resource_list = []
        if self.params.cpus:
            resource_list.append(f"ncpus={self.params.cpus}")
        if self.params.mem:
            resource_list.append(f"mem={self.params.mem}")
        if resource_list:
            script_parts.append(f"#PBS -l select=1:{':'.join(resource_list)}")

        if self.params.export_env:
            script_parts.append("#PBS -V")
        if self.params.join_output_and_error:
            script_parts.append("#PBS -j oe")
        if self.params.output_file:
            script_parts.append(f"#PBS -o {self.params.output_file}")
        if self.params.job_extra_lines:
            script_parts.append(self.params.job_extra_lines)

        return "\n".join(script_parts)


class BashJob(Job):
    def __init__(
        self,
        params: JobParams,
        job_script_path: Optional[Path | str] = None,
        job_script_content: Optional[str] = None,
    ):
        super().__init__(params, job_script_path, job_script_content)
        self.process: Optional[subprocess.Popen] = None
        self._stdout_file: Optional[IO] = None
        self._stderr_file: Optional[IO] = None

    def __del__(self):
        if self.process and self.process.poll() is None:
            logger.warning(f"Stopping {self.params.job_name} (job {self.job_id})")
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self._close_files()

    def _close_files(self):
        if self._stdout_file and self._stdout_file != subprocess.DEVNULL:
            self._stdout_file.close()
        self._stdout_file = None
        if self._stderr_file and self._stderr_file != subprocess.DEVNULL:
            self._stderr_file.close()
        self._stderr_file = None

    @property
    def scheduler_type(self) -> SchedulerType:
        return SchedulerType.BASH

    def _get_header(self) -> str:
        return ""

    def submit(self, env_var_dict: Optional[dict] = None) -> str:
        """Submits the job to run locally in a bash shell."""
        script_content = self.to_script()
        logger.trace(f"Executing job script locally:\n{script_content}")

        env_vars = os.environ.copy()
        if env_var_dict:
            env_vars.update({k: str(v) for k, v in env_var_dict.items()})

        if self.params.job_logs_dir:
            self.params.job_logs_dir.mkdir(parents=True, exist_ok=True)
            out_path = (
                self.params.job_logs_dir
                / f"{self.params.job_name}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.out"
            )
            self._stdout_file = open(out_path, "w")
            logger.trace(f"Redirecting stdout to: {out_path}")

            err_path = (
                self.params.job_logs_dir
                / f"{self.params.job_name}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.err"
            )
            self._stderr_file = open(err_path, "w")
            self.stderr_path = err_path
            logger.trace(f"Redirecting stderr to: {err_path}")
            logger.info(
                f"Running {self.params.job_name}, its output goes to {out_path.name} and "
                f"{err_path.name}"
            )
        else:
            self._stdout_file = subprocess.DEVNULL
            self._stderr_file = subprocess.DEVNULL

        self.process = subprocess.Popen(
            ["bash"],
            env=env_vars,
            stdin=subprocess.PIPE,
            stdout=self._stdout_file,
            stderr=self._stderr_file,
            text=True,
        )
        if self.process.stdin:
            self.process.stdin.write(script_content)
            self.process.stdin.close()

        self.job_id = str(self.process.pid)
        logger.debug(f"Job submitted locally with PID: {self.job_id}")
        return self.job_id

    def wait(self, max_wait_time_seconds: int = 600, sleep_interval: int = 30) -> bool:
        """Waits for the job to complete."""
        if not self.process:
            raise ValueError("Job has not been submitted. Cannot wait.")

        start_time = time.time()
        last_heartbeat_time = start_time
        while True:
            if self.process.poll() is not None:
                # Process finished
                self._close_files()
                return True

            if time.time() - start_time >= max_wait_time_seconds:
                logger.warning(
                    f"{self.params.job_name} did not finish within "
                    f"{max_wait_time_seconds // 60} min (job {self.job_id})"
                )
                return False

            if time.time() - last_heartbeat_time >= HEARTBEAT_INTERVAL_SECONDS:
                last_heartbeat_time = time.time()
                elapsed_minutes = int((last_heartbeat_time - start_time) // 60)
                logger.info(f"{self.params.job_name} still running ({elapsed_minutes} min)")

            time.sleep(sleep_interval)

    def exit_status(self) -> Optional[int]:
        return self.process.returncode if self.process else None

    def is_running(self) -> bool:
        """Checks if the job is still running."""
        if not self.process:
            return False

        is_running = self.process.poll() is None
        if not is_running:
            self._close_files()
        return is_running

    def terminate(self):
        logger.warning(f"Stopping {self.params.job_name} (job {self.job_id})")
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
        self._close_files()
