"""
The data files a prediction needs, and where to get them.
"""

import gzip
import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from platformdirs import user_config_dir
from pypdl import Pypdl

from priorit.util import logger as util_logger

logger = util_logger.get_logger()

DEFAULT_BASE_URL = "https://zenodo.org/records/25012891/files"

_CHUNK = 1024 * 1024
RETRIES = 3
_PARTIAL = ".part"


@dataclass(frozen=True)
class Artifact:
    name: str
    sha256: str
    compressed: bool = True

    @property
    def remote_name(self) -> str:
        """The file name in the deposit, which holds every file at its top level."""
        file_name = Path(self.name).name
        return f"{file_name}.gz" if self.compressed else file_name


REGISTRY: dict[str, Artifact] = {
    a.name: a
    for a in (
        Artifact(
            "main_model.pkl",
            sha256="379f9573887deb259a88dd160636ac2773afa77191165f119308a96a8508792b",
            compressed=False,
        ),
        Artifact(
            "hmm_profiles/anti_defense.hmm.db",
            sha256="a9b2456b9ca9b9f085d9483337c4029462571edb8c02af62d87f855070e16ec0",
        ),
        Artifact(
            "hmm_profiles/biofilm.hmm.db",
            sha256="e3ad8c474b0403a28ffeebeb6bea89e3b29b60a418d016dd72839cbd9851afd2",
        ),
        Artifact(
            "hmm_profiles/conjugation.hmm.db",
            sha256="b6069efee4714842486d932ec3d6f553e00465148e3fbf78cb8c223281a55e8b",
        ),
        Artifact(
            "hmm_profiles/kegg_subclusters.hmm.db",
            sha256="7236ebfb695eec42ac30a354413b38fbcbff65073384e85718e4a4320e8308f2",
        ),
        Artifact(
            "hmm_profiles/leading_enriched.hmm.db",
            sha256="d8fde1fe9cf9d22fe05816852603e2594d11d16a8264648628c458fd6f073189",
        ),
    )
}


class DataDirNotSet(RuntimeError):
    """Nothing says where the artifacts are: no explicit path, no environment, no record."""


def base_url() -> str:
    return os.environ.get("PRIORIT_ARTIFACT_BASE_URL", DEFAULT_BASE_URL).rstrip("/")


def config_path() -> Path:
    return Path(user_config_dir("priorit", appauthor=False)) / "config.json"


def read_config() -> dict:
    path = config_path()
    if not path.exists():
        return {}
    try:
        with path.open(encoding="utf-8") as handle:
            loaded = json.load(handle)
    except (OSError, ValueError) as exc:
        logger.warning(f"Ignoring unreadable configuration at {path}: {exc}")
        return {}
    return loaded if isinstance(loaded, dict) else {}


def write_config(data_dir_path: Path | str) -> None:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    settings = read_config()
    settings["data_dir"] = str(Path(data_dir_path).resolve())
    with path.open("w", encoding="utf-8") as handle:
        json.dump(settings, handle, indent=4)
    logger.info(f"Recorded the data directory in {path}")


def data_dir(explicit_path: Optional[Path | str] = None) -> Path:
    """An explicit path, `PRIORIT_DATA_DIR`, then the recorded directory. No default."""
    if explicit_path:
        return Path(explicit_path).expanduser().resolve()
    if env_dir := os.environ.get("PRIORIT_DATA_DIR"):
        return Path(env_dir).expanduser().resolve()
    if recorded := read_config().get("data_dir"):
        return Path(recorded)
    raise DataDirNotSet(
        "No data directory. Run 'priorit download --data-dir DIR', pass --data-dir, or set "
        "PRIORIT_DATA_DIR to the directory holding main_model.pkl and hmm_profiles/."
    )


def _calc_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(artifact: Artifact, root: Path) -> bool:
    """True when the artifact is present and matches its checksum."""
    path = root / artifact.name
    if not path.exists():
        return False
    if not artifact.sha256:
        logger.warning(f"No checksum recorded for {artifact.name}; accepting it as installed")
        return True
    return _calc_sha256(path) == artifact.sha256


def _decompress(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    partial = dst.with_name(dst.name + _PARTIAL)
    with gzip.open(src, "rb") as fin, open(partial, "wb") as fout:
        shutil.copyfileobj(fin, fout, _CHUNK)
    partial.replace(dst)


def _download(url: str, dst: Path) -> None:
    """Fetch one file, resuming a partial transfer. `dst` appears only once complete."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    partial = dst.with_name(dst.name + _PARTIAL)
    logger.info(f"Downloading {url}")
    dl = Pypdl(logger=logger)
    dl.start(
        url=url,
        file_path=str(partial),
        retries=RETRIES,
        block=True,
        display=True,
    )
    if dl.failed:
        raise RuntimeError(f"Download failed after {RETRIES} retries: {url}")
    partial.replace(dst)


def fetch(
    names: Optional[Iterable[str]] = None,
    root: Optional[Path | str] = None,
    force: bool = False,
) -> list[str]:
    """Download and install the named artifacts, skipping any already present."""
    root = data_dir(root)
    selected = _select(names)
    url_base = base_url()
    if not url_base:
        raise RuntimeError(
            "No download location. Set PRIORIT_ARTIFACT_BASE_URL to where the artifacts are "
            f"deposited, or populate {root} by hand."
        )

    installed = []
    for artifact in selected:
        target = root / artifact.name
        if not force and target.exists():
            logger.info(f"{artifact.name} is already installed, skipping")
            continue

        if artifact.compressed:
            staged = root / f"{artifact.name}.gz"
            _download(f"{url_base}/{artifact.remote_name}", staged)
            logger.info(f"Decompressing {staged.name}")
            _decompress(staged, target)
            staged.unlink()
        else:
            _download(f"{url_base}/{artifact.remote_name}", target)

        if artifact.sha256 and _calc_sha256(target) != artifact.sha256:
            target.unlink(missing_ok=True)
            raise RuntimeError(f"{artifact.name} failed checksum verification and was removed")
        installed.append(artifact.name)
        logger.info(f"Installed {artifact.name}")

    return installed


def check(
    names: Optional[Iterable[str]] = None, root: Optional[Path | str] = None
) -> dict[str, bool]:
    """Report which artifacts are present. Presence only; :func:`verify` checks the contents."""
    root = data_dir(root)
    return {a.name: (root / a.name).exists() for a in _select(names)}


def _select(names: Optional[Iterable[str]]) -> list[Artifact]:
    if names is None:
        return list(REGISTRY.values())
    chosen = []
    for name in names:
        matches = [a for a in REGISTRY.values() if a.name == name or Path(a.name).name == name]
        if not matches:
            raise ValueError(f"Unknown artifact {name!r}. Known: {sorted(REGISTRY)}")
        chosen.extend(matches)
    return chosen
