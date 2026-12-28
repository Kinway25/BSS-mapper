"""Output folder of a run (``--output`` of run_BSS.py and estimate_signal.py).

The pipelines write their results (tables, NIfTI maps, reports, BrainDeer
screenshots) by file name into the working directory and partly read them back
within the same run. A run therefore takes place *inside* its output folder:
input paths are made absolute first, then the working directory is changed for
the duration of the run.
"""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

# Parameters holding input paths, (section, key) with section None for top level.
# Outputs (e.g. postprocessing.seeded_map_file) are not listed: they stay
# relative, i.e. are written into the output folder.
INPUT_PARAMS = [
    (None, "recordings_file"),
    (None, "dataset_folder"),
    ("recording_fields", "template_RF_nii"),
    ("postprocessing", "seed_file"),
]


def default_output_dir() -> Path:
    """``mapping_results_<YYYYmmdd_HHMMSS>`` in the current directory."""
    return Path(f"mapping_results_{datetime.now():%Y%m%d_%H%M%S}")


def _absolute(path: str, base: Path) -> str:
    """Absolute path if ``path`` exists relative to ``base``."""
    candidate = base / Path(path).expanduser()
    return str(candidate.resolve()) if candidate.exists() else path


def absolute_input_paths(params: dict, base: str | Path | None = None) -> dict:
    """Make the input paths of ``params`` absolute (in place; returns ``params``).

    Relative paths are taken relative to ``base`` (default: the current
    directory). Paths that do not exist (e.g. placeholders) are left unchanged.
    """
    base = Path(base).expanduser() if base is not None else Path.cwd()
    for section, key in INPUT_PARAMS:
        container = params if section is None else params.get(section)
        if isinstance(container, dict) and isinstance(container.get(key), str):
            container[key] = _absolute(container[key], base)
    return params


@contextmanager
def run_in_output_dir(output: str | Path | None) -> Iterator[Path]:
    """Create ``output`` (default: a time-stamped folder) and work inside it.

    Yields the absolute output folder; the previous working directory is
    restored afterwards (also on errors).
    """
    folder = (Path(output) if output else default_output_dir()).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    previous = Path.cwd()
    os.chdir(folder)
    print(f"Results are stored in {folder}")
    try:
        yield folder
    finally:
        os.chdir(previous)
