import inspect
from functools import wraps
from pathlib import Path
from typing import Callable, Optional, ParamSpec, Protocol, TypeVar, Union

from priorit.util import jobs


def run_python_job(
    script_path: Optional[str] = None,
    module_name: Optional[str] = None,
    subcommand: Optional[str] = None,
    wait: bool = True,
    job_params: Optional[Union[jobs.SlurmJobParams, jobs.PBSJobParams, jobs.JobParams]] = None,
    env_var_dict: Optional[dict] = None,
    wait_kwargs: Optional[dict] = None,
    log_level: Optional[str] = None,
    **kwargs,
) -> jobs.Job:
    """
    Runs a Python script or module with dynamic command-line flag formatting.

    Args:
        script_path: Path to the python script to run.
        module_name: Python module name to run via -m.
        subcommand: Optional subcommand to run (e.g. function name).
        wait: Whether to wait for the job to complete.
        job_params: A JobParams object for job configuration. If None, a simple bash job is created.
        env_var_dict: A dictionary of environment variables to be passed to job.submit.
        wait_kwargs: A dictionary of arguments to be passed to job.wait.
        **kwargs: Additional parameters representing function arguments to map directly to flags.
    """
    env_script_path = kwargs.pop("env_script_path", None)

    cmd_parts = ["python", "-m", "priorit.util.wrappers.runner"]
    if script_path:
        cmd_parts.append(script_path)
    elif module_name:
        cmd_parts.append(module_name)
    else:
        raise ValueError("Either script_path or module_name must be specified.")

    if subcommand:
        cmd_parts.append(subcommand)

    if log_level:
        cmd_parts.extend(["--log-level", log_level])

    for param_name, val in kwargs.items():
        if val is not None:
            cmd_parts.append(f"--{param_name}")
            cmd_parts.append(str(val))

    cmd = " ".join(cmd_parts)

    if job_params:
        job = jobs.Job.from_job_params(job_params, job_script_content=cmd)
    else:
        job_name = (
            subcommand or module_name or (Path(script_path).stem if script_path else "python_job")
        )
        job = jobs.Job.from_bash_command(cmd, job_name, env_script_path=env_script_path)

    job.submit(env_var_dict=env_var_dict)
    if wait:
        job.wait(**(wait_kwargs or {}))
    return job


# ==============================================================================
# Type Hinting Stubs and Protocols
# ==============================================================================
# The definitions below are solely used to provide PEP 612 ParamSpec based type
# hints and autocompletion in IDEs (such as VS Code/Pylance and PyCharm) for the
# dynamically injected job control arguments.
# ==============================================================================

P = ParamSpec("P")
R = TypeVar("R")


class PythonJobProtocol(Protocol[P, R]):
    def __call__(
        self,
        *args: P.args,
        job_params: Optional[jobs.JobParams] = None,
        wait: bool = True,
        env_var_dict: Optional[dict] = None,
        wait_kwargs: Optional[dict] = None,
        log_level: Optional[str] = None,
        **kwargs: P.kwargs,
    ) -> Union[R, jobs.Job]: ...


def python_job(func: Callable[P, R]) -> PythonJobProtocol[P, R]:
    """
    Decorator that allows a Python function to be executed as a scheduler job (Slurm/PBS/Bash).

    If `job_params` is provided as a keyword argument when calling the decorated function,
    the decorator binds the arguments and delegates execution to `run_python_job` using the
    function's name as the subcommand.

    If `job_params` is not provided, the function runs directly in the current process.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        sig = inspect.signature(func)
        decorator_kwargs = {}
        for key in ["job_params", "wait", "env_var_dict", "wait_kwargs", "log_level"]:
            if key in kwargs and key not in sig.parameters:
                decorator_kwargs[key] = kwargs.pop(key)

        job_params = decorator_kwargs.get("job_params", None)
        wait = decorator_kwargs.get("wait", True)
        env_var_dict = decorator_kwargs.get("env_var_dict", None)
        wait_kwargs = decorator_kwargs.get("wait_kwargs", None)
        log_level = decorator_kwargs.get("log_level", None)

        if job_params is None:
            return func(*args, **kwargs)

        # Bind arguments to function signature to obtain keyword mapping
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()

        # Safely get module name and function name dynamically to avoid type-checker warnings on Callables
        module_name = getattr(func, "__module__", None) or ""
        subcommand = getattr(func, "__name__", "")

        script_path = None
        if module_name == "__main__":
            try:
                script_path = str(Path(inspect.getfile(func)).resolve())
                module_name = None
            except TypeError:
                pass

        return run_python_job(
            script_path=script_path,
            module_name=module_name,
            subcommand=subcommand,
            wait=wait,
            job_params=job_params,
            env_var_dict=env_var_dict,
            wait_kwargs=wait_kwargs,
            log_level=log_level,
            **bound.arguments,
        )

    return wrapper
