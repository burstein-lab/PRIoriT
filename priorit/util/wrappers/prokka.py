from pathlib import Path
from typing import Union, Optional

from priorit.util import jobs
from priorit.util import logger as util_logger

logger = util_logger.get_logger()


from priorit.util.wrappers.utils import dict_to_flags

PROKKA_SUCCESS_MARKER = "Annotation finished successfully."


def _verify_output(out_dir: Path, prefix: str) -> None:
    """
    Raise unless prokka ran to completion.

    Prokka writes its outputs progressively, so a crash partway through leaves files that exist
    and are non-empty but are truncated. The completion marker in prokka's own log is the only
    signal that distinguishes the two.
    """
    log_file = out_dir / f"{prefix}.log"
    if not log_file.exists():
        raise RuntimeError(f"Prokka wrote no log at {log_file}; the run did not start")

    if PROKKA_SUCCESS_MARKER not in log_file.read_text(errors="replace"):
        tail = "\n".join(log_file.read_text(errors="replace").splitlines()[-10:])
        raise RuntimeError(
            f"Prokka did not finish successfully. Last lines of {log_file}:\n{tail}"
        )

    for suffix in ("gff", "faa"):
        path = out_dir / f"{prefix}.{suffix}"
        if not path.exists() or path.stat().st_size == 0:
            raise RuntimeError(f"Prokka reported success but {path} is missing or empty")


def prokka(
    in_fasta: Path | str,
    out_dir: Path | str,
    threads: int = 4,
    prefix: Optional[str] = None,
    metagenome: bool = True,
    force: bool = True,
    hmm_file: Path | str | None = None,
    wait: bool = True,
    job_params: Optional[Union[jobs.SlurmJobParams, jobs.PBSJobParams, jobs.JobParams]] = None,
    env_var_dict: Optional[dict] = None,
    wait_kwargs: Optional[dict] = None,
    conda_env: Optional[str] = None,
    qprokka: bool = True,
    **kwargs,
) -> jobs.Job:
    """
    Runs prokka.

    By default it runs the lab's prokka build through the lab's `qprokka` script, because the
    model was trained on its output. Otherwise it runs a stock `prokka`.

    Args:
        in_fasta: The nucleotide fasta file to run prokka on.
        out_dir: Output folder for prokka results.
        threads: Number of CPUs to use.
        prefix: Basename for the result files. Defaults to the input fasta's stem.
        metagenome: Run prodigal in anonymous mode, which suits short plasmid contigs. qprokka
            always does.
        force: Overwrite an existing output directory. qprokka always does.
        hmm_file: Additional optional HMM file for gene annotation.
        wait: Whether to wait for the job to complete.
        job_params: A JobParams object for job configuration. If None, a simple bash job is created.
        env_var_dict: a dictionary of environment variable to be passed to job.submit
        wait_kwargs: a dictionary of arguments to be passed to job.wait
        conda_env: Conda environment to run inside. None takes prokka from PATH.
        qprokka: Run the lab's build through qprokka rather than a stock prokka.
        **kwargs: Additional prokka parameters.

    Raises:
        RuntimeError: If prokka did not run to completion.
    """
    env_script_path = kwargs.pop("env_script_path", None)
    in_fasta = Path(in_fasta)
    out_dir = Path(out_dir)
    if prefix is None:
        prefix = in_fasta.stem

    kwargs["outdir"] = str(out_dir)
    kwargs["prefix"] = prefix
    if not qprokka:
        kwargs["cpus"] = threads
    if hmm_file is not None:
        kwargs["hmms"] = hmm_file
    if metagenome and not qprokka:
        kwargs["metagenome"] = True
    if force and not qprokka:
        kwargs["force"] = True

    flags = dict_to_flags(kwargs, double_dash=True)
    if qprokka:
        base_cmd = f"qprokka {in_fasta} {threads} {flags}"
    else:
        base_cmd = f"prokka {flags} {in_fasta}"
    cmd = f"conda run --no-capture-output -n {conda_env} {base_cmd}" if conda_env else base_cmd

    if job_params:
        job = jobs.Job.from_job_params(job_params, job_script_content=cmd)
    else:
        job = jobs.Job.from_bash_command(cmd, "prokka", env_script_path=env_script_path)

    job.submit(env_var_dict=env_var_dict)
    if wait:
        job.wait(**(wait_kwargs or {}))
        # qprokka exits 1 whenever --outdir is passed, even after prokka succeeded
        if not qprokka:
            job.raise_for_status()
        _verify_output(out_dir, prefix)
        if qprokka:
            Path(f"{in_fasta}.qprokka.log").unlink(missing_ok=True)
            Path(f"{in_fasta.with_suffix('')}.qprokka.success").unlink(missing_ok=True)
            Path(f"{in_fasta.with_suffix('')}.qprokka.fail").unlink(missing_ok=True)
        logger.debug(f"Prokka finished successfully for {in_fasta}")
    return job
