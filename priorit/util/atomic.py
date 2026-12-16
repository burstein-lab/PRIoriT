from contextlib import contextmanager
from pathlib import Path
from typing import Generator

PARTIAL_SUFFIX = ".partial"


@contextmanager
def atomic_output_path(final_path: Path | str) -> Generator[Path, None, None]:
    """
    Yield a temporary path beside `final_path`, renamed onto it only when the block succeeds.

    A run killed mid-write leaves at most a `.partial` file, which no resume check looks for.
    """
    final_path = Path(final_path)
    partial_path = final_path.with_name(final_path.name + PARTIAL_SUFFIX)
    try:
        yield partial_path
        partial_path.replace(final_path)
    finally:
        partial_path.unlink(missing_ok=True)
