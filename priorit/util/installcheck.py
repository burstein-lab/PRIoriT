"""
Verifies that an installation can actually run a prediction.

A prediction reaches a long way outside Python — prokka, its own tool chain, its annotation
databases, a gene caller, and about 17.8 GB of data files.
When any of that is absent the failure surfaces deep inside a run, often after prokka has been
working for an hour. This reports the whole chain up front instead.
"""

import importlib
import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from priorit.util import artifacts

OK, WARN, FAIL = "ok", "warn", "FAIL"

#: Prokka refuses to start without these. `prodigal` is checked separately, for its version.
PROKKA_REQUIRED_TOOLS = (
    "aragorn",
    "blastp",
    "hmmscan",
    "hmmpress",
    "parallel",
    "prokka-genbank_to_fasta_db",
)

#: Present in prokka's table but not fatal; their absence only drops annotation features.
PROKKA_OPTIONAL_TOOLS = ("barrnap", "minced", "makeblastdb", "cmscan")

#: The four databases a bacterial prokka run actually searches. The rest of prokka's db directory
#: is never reached, because it runs without --usegenus and without --rfam.
PROKKA_DATABASES = (
    "kingdom/Bacteria/IS",
    "kingdom/Bacteria/AMR",
    "kingdom/Bacteria/sprot",
    "hmm/HAMAP.hmm",
)

#: Third-party packages the prediction path imports. The vendored repDNA is checked with them,
#: since a broken vendoring looks exactly like a missing dependency.
PYTHON_IMPORTS = (
    "Bio",
    "ViennaRNA",
    "forgi",
    "gensim",
    "joblib",
    "lightgbm",
    "numpy",
    "pandas",
    "pyarrow",
    "pyfaidx",
    "sklearn",
    "priorit._vendor.repdna.ac",
)


@dataclass
class Result:
    name: str
    status: str
    detail: str = ""


@dataclass
class Section:
    title: str
    results: list[Result] = field(default_factory=list)

    def add(self, name: str, status: str, detail: str = "") -> None:
        self.results.append(Result(name, status, detail))

    @property
    def failed(self) -> bool:
        return any(r.status == FAIL for r in self.results)


#: Shared libraries a wheel expects from the system rather than installing itself, and the package
#: that supplies each. pip cannot provide these, so a missing one looks like an import error.
SYSTEM_LIBRARIES = {
    "libgomp": "the OpenMP runtime — libgomp1 on Debian/Ubuntu, libgomp on RHEL/Fedora, "
    "`brew install libomp` on macOS, or `conda install -c conda-forge libgomp`",
}


def _import_hint(exc: Exception) -> str:
    """Name the system package behind a missing shared object, which the raw error does not."""
    message = str(exc)
    if "cannot open shared object file" not in message:
        return ""
    for library, advice in SYSTEM_LIBRARIES.items():
        if library in message:
            return f" — install {advice}"
    return " — a system shared library is missing; pip cannot supply it"


def check_python() -> Section:
    section = Section("python packages")
    for module in PYTHON_IMPORTS:
        try:
            importlib.import_module(module)
            section.add(module, OK)
        except Exception as exc:
            section.add(module, FAIL, f"{type(exc).__name__}: {exc}{_import_hint(exc)}")
    return section


def conda_env_prefix(name: str) -> Optional[Path]:
    """The prefix of a named conda environment, or None when conda or the environment is absent."""
    if shutil.which("conda") is None:
        return None
    listed = subprocess.run(
        ["conda", "env", "list", "--json"], capture_output=True, text=True, check=False
    )
    if listed.returncode != 0:
        return None
    try:
        envs = json.loads(listed.stdout).get("envs", [])
    except json.JSONDecodeError:
        return None
    return next((Path(p) for p in envs if Path(p).name == name), None)


def _env_version(env_name: str, binary: str) -> Optional[str]:
    """First line a tool prints for a version flag, run inside the named environment."""
    for flag in ("-v", "--version"):
        done = subprocess.run(
            ["conda", "run", "--no-capture-output", "-n", env_name, binary, flag],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        for line in (done.stdout or "").splitlines() + (done.stderr or "").splitlines():
            if line.strip():
                return line.strip()
    return None


def env_package_versions(env_name: str, package_names: list[str]) -> dict[str, Optional[str]]:
    """Installed versions of the named conda packages; None for a package that is not there."""
    done = subprocess.run(
        ["conda", "list", "-n", env_name, "--json"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    try:
        installed_packages = json.loads(done.stdout) if done.returncode == 0 else []
    except json.JSONDecodeError:
        installed_packages = []
    version_by_name = {package["name"]: package["version"] for package in installed_packages}
    return {name: version_by_name.get(name) for name in package_names}


def check_prokka_env(env_name: str, include_versions: bool = True) -> Section:
    """
    The separate environment prokka runs in.

    Prokka's dependency chain holds libzlib below 1.3, so it cannot share an environment with a
    modern Python stack. `priorit setup` creates this one with stock bioconda prokka and prodigal.
    """
    section = Section(f"annotation environment ({env_name})")

    if shutil.which("conda") is None:
        section.add("conda", FAIL, "not on PATH; the annotation step cannot reach the environment")
        return section

    prefix = conda_env_prefix(env_name)
    if prefix is None:
        section.add(env_name, FAIL, "does not exist; run 'priorit setup'")
        return section
    section.add("prefix", OK, str(prefix))

    binaries = prefix / "bin"
    for tool in ("prokka", "prodigal", "hmmsearch", *PROKKA_REQUIRED_TOOLS):
        present = (binaries / tool).exists()
        section.add(tool, OK if present else FAIL, "" if present else "missing")
    for tool in PROKKA_OPTIONAL_TOOLS:
        present = (binaries / tool).exists()
        section.add(tool, OK if present else WARN, "" if present else "missing")

    # Reported rather than asserted: this install path runs the stock builds, and the versions are
    # what a user needs when comparing a result against the published one.
    for tool in ("prokka", "prodigal") if include_versions else ():
        if (binaries / tool).exists():
            section.add(f"{tool} version", OK, _env_version(env_name, tool) or "unknown")

    section.add(
        "configuration",
        WARN,
        "stock prokka and prodigal; the published model was built with the lab's builds, which "
        "call a different gene set, so predictions will not match it exactly",
    )

    for name in PROKKA_DATABASES:
        path = prefix / "db" / name
        if name.endswith(".hmm"):
            present = path.is_file()
        else:
            # A BLAST database is a set of files sharing a stem, with no extension in the path.
            present = bool(list(path.parent.glob(f"{path.name}.p*")))
        section.add(f"db/{name}", OK if present else FAIL, "" if present else "missing")
    return section


def check_artifacts(data_dir: Optional[Path | str] = None) -> Section:
    try:
        root = artifacts.data_dir(data_dir)
    except artifacts.DataDirNotSet as exc:
        section = Section("priorit artifacts")
        section.add("data directory", FAIL, str(exc))
        return section

    section = Section(f"priorit artifacts ({root})")
    if not root.is_dir():
        section.add(
            "data directory",
            FAIL,
            "does not exist; run 'priorit download' to create and populate it",
        )
        return section

    for name, ok in artifacts.check(root=root).items():
        section.add(name, OK if ok else FAIL, "" if ok else "missing")
    return section


def check_model(data_dir: Optional[Path | str] = None) -> Section:
    section = Section("model")
    try:
        model = artifacts.data_dir(data_dir) / "main_model.pkl"
    except artifacts.DataDirNotSet as exc:
        section.add("main_model.pkl", FAIL, str(exc))
        return section
    if not model.exists():
        section.add("main_model.pkl", FAIL, "missing from the data directory")
        return section
    try:
        import joblib

        pipeline = joblib.load(model)
        steps = getattr(pipeline, "named_steps", {})
        section.add("main_model.pkl", OK, f"loaded, steps: {', '.join(steps) or 'unknown'}")
    except Exception as exc:
        section.add("main_model.pkl", FAIL, f"{type(exc).__name__}: {exc}")
    return section


def run(
    data_dir: Optional[Path | str] = None, prokka_env: str = "priorit-prokka"
) -> tuple[list[Section], bool]:
    """Run every check. Returns the sections and whether anything failed."""
    sections = [
        check_python(),
        check_prokka_env(prokka_env),
        check_artifacts(data_dir),
        check_model(data_dir),
    ]
    return sections, any(s.failed for s in sections)


def report(sections: list[Section]) -> str:
    lines = []
    for section in sections:
        lines.append(f"\n{section.title}")
        for result in section.results:
            detail = f"  {result.detail}" if result.detail else ""
            lines.append(f"  {result.status:>4}  {result.name:<28}{detail}")
    return "\n".join(lines)
