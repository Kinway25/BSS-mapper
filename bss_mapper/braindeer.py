"""BrainDeer screenshots of recording fields and RF-referenced stat. maps.

The screenshot scripts run in BrainDeer's own environment
(``BRAINDEER_PATH/.venv``), as a subprocess; BrainDeer is not imported.
Installation paths are set in ``bss_mapper.braindeer_config``.

The electrode reconstruction (Lead-DBS ``ea_reconstruction.mat``) is taken from
the ``path2reco`` column of the recordings (see ``prepare_table_PL.py``). BrainDeer
shows one reconstruction, i.e. the recordings must come from a single patient.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from bss_mapper.braindeer_config import (
    BRAINDEER_PATH,
    BRAINDEER_PYTHON,
    MASKS,
    TEMPLATE,
)

# Columns the BrainDeer recording CSV needs (one row per frame of W_RFI / W_RFII).
_LABEL_COLUMNS = ["ID", "Hemi", "channel", "C1_X", "C1_Y", "C1_Z", "C2_X", "C2_Y", "C2_Z"]


def braindeer_available() -> bool:
    """True if BrainDeer's environment, the template and the masks (if any) exist."""
    required = (BRAINDEER_PYTHON, TEMPLATE, *MASKS)
    missing = [str(p) for p in required if not Path(p).exists()]
    if missing:
        print(f"BrainDeer screenshots skipped, not found: {', '.join(missing)}")
    return not missing


def reconstruction_of(recordings: pd.DataFrame | list[pd.DataFrame]) -> str | None:
    """The electrode reconstruction (``path2reco``) shared by all ``recordings``.

    None (with a message) if the column is missing or empty, the recordings
    refer to more than one reconstruction, or the file does not exist.
    """
    if isinstance(recordings, list):
        recordings = pd.concat(recordings, ignore_index=True)
    if "path2reco" not in recordings:
        print("BrainDeer screenshots skipped: no path2reco column in the recordings.")
        return None
    recos = recordings["path2reco"].dropna().astype(str).unique()
    if len(recos) != 1:
        print(
            "BrainDeer screenshots skipped: need exactly one reconstruction "
            f"(path2reco), found {len(recos)}."
        )
        return None
    if not Path(recos[0]).is_file():
        print(f"BrainDeer screenshots skipped, reconstruction not found: {recos[0]}")
        return None
    return recos[0]


def _unique_masks(out_dir: Path, taken: set[str]) -> list[Path]:
    """``MASKS``, copied to ``<out_dir>/masks`` under unique file names if needed.

    BrainDeer identifies its layers by file name, so masks with the same name
    (e.g. ``rh/STN.nii.gz`` and ``lh/STN.nii.gz``) or the name of a field / map
    (``taken``) get their folder name as prefix (``rh_STN.nii.gz``), plus a number
    if that is not enough. Masks with unique names are used where they are.
    """
    masks = [Path(mask) for mask in MASKS]
    counts: dict[str, int] = {}
    for mask in masks:
        counts[mask.name] = counts.get(mask.name, 0) + 1
    if all(counts[m.name] == 1 and m.name not in taken for m in masks):
        return masks

    staged, used = [], set(taken)
    folder = out_dir / "masks"
    folder.mkdir(parents=True, exist_ok=True)
    for mask in masks:
        name = mask.name
        if counts[name] > 1 or name in taken:
            name = f"{mask.parent.name}_{mask.name}"
        base, k = name, 2
        while name in used:
            name, k = f"{k}_{base}", k + 1
        used.add(name)
        if name == mask.name:
            staged.append(mask)
        else:
            shutil.copy2(mask, folder / name)
            staged.append(folder / name)
    return staged


def _run_braindeer(script: str, out_dir: Path, reco: str, **files) -> dict | None:
    """Run a BrainDeer screenshot script in BrainDeer's own environment.

    ``files`` become ``--<name> <path>`` arguments. Returns the script's
    ``index.json``, or None if the script failed (the mapping results are kept).
    """
    cmd = [str(BRAINDEER_PYTHON), str(BRAINDEER_PATH / "scripts" / script)]
    for name, path in files.items():
        cmd += [f"--{name}", str(Path(path).resolve())]
    if MASKS:
        # the labels table is not a layer; the fields / map are
        taken = {Path(path).name for name, path in files.items() if name != "labels"}
        masks = _unique_masks(out_dir, taken)
        cmd += ["--masks", *(str(mask.resolve()) for mask in masks)]
    cmd += [
        "--template", str(TEMPLATE),
        "--reconstruction", str(Path(reco).resolve()),
        "--out", str(out_dir.resolve()),
        "--no-sandbox",
    ]
    print(f"Running BrainDeer: {script} -> {out_dir}")
    try:
        subprocess.run(cmd, cwd=BRAINDEER_PATH, check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"BrainDeer {script} failed ({error}); continuing without its screenshots.")
        return None
    return json.loads((out_dir / "index.json").read_text())


def _screenshot_images(out_dir: Path, entry: dict, label: str) -> list[tuple[Path, str]]:
    """(png, caption) of one recording / volume of a BrainDeer index.json.

    BrainDeer combines the axial panels, 3D views and legends of each recording
    (or volume) into one figure, ``<out>/R<NN>_<name>.png``.
    """
    return [(out_dir / entry["figure"], label)]


def screenshot_recording_fields(
    recordings: pd.DataFrame, first: str | Path, second: str | Path, name: str, reco: str
) -> dict[str, list[tuple[Path, str]]]:
    """Screenshot the W_RFI / W_RFII fields of ``recordings`` (one row per frame).

    Returns the screenshots by lead (``"<ID>_<Hemi>"``).
    """
    recordings = recordings.reset_index(drop=True)
    out_dir = Path(f"braindeer_recording_fields_{name}")
    out_dir.mkdir(exist_ok=True)
    labels_file = out_dir / f"recordings_{name}.csv"
    recordings[_LABEL_COLUMNS].to_csv(labels_file, index=False)

    index = _run_braindeer(
        "recording_pair_screenshots.py",
        out_dir,
        reco,
        first=first,
        second=second,
        labels=labels_file,
    )
    by_lead: dict[str, list[tuple[Path, str]]] = {}
    for entry in (index or {}).get("frames", []):
        row = recordings.iloc[entry["frame"]]
        label = f"Recording fields {row['channel']} ({name})"
        by_lead.setdefault(f"{row['ID']}_{row['Hemi']}", []).extend(
            _screenshot_images(out_dir, entry, label)
        )
    return by_lead


def screenshot_stat_map(base: str, name: str, reco: str) -> dict[str, list[tuple[Path, str]]]:
    """Screenshot ``<base>.nii`` / ``<base>_volumes.csv`` from export_RF_referenced_stat_map().

    Returns the screenshots by lead (``"<ID>_<Hemi>"``, as in the volumes table).
    """
    out_dir = Path(f"braindeer_{base}")
    index = _run_braindeer(
        "recording_statmap_screenshots.py",
        out_dir,
        reco,
        map=f"{base}.nii",
        labels=f"{base}_volumes.csv",
    )
    by_lead: dict[str, list[tuple[Path, str]]] = {}
    for entry in (index or {}).get("volumes", []):
        label = f"Stat. map at contact {entry['contact']} ({name})"
        by_lead.setdefault(entry["id_hemi"], []).extend(
            _screenshot_images(out_dir, entry, label)
        )
    return by_lead


def merge_screenshots(
    *parts: dict[str, list[tuple[Path, str]]],
) -> dict[str, list[tuple[Path, str]]]:
    """Concatenate screenshot dicts lead by lead (in the given order)."""
    by_lead: dict[str, list[tuple[Path, str]]] = {}
    for part in parts:
        for lead, images in part.items():
            by_lead.setdefault(lead, []).extend(images)
    return by_lead


def braindeer_screenshots(
    params: dict, recording_types: list[str], recording_results: list[pd.DataFrame]
) -> dict[str, list[tuple[Path, str]]]:
    """Screenshot recording fields and RF-referenced stat. maps of a mapping run.

    Returns the screenshots by lead (``"<ID>_<Hemi>"``); empty if the recordings
    have no single reconstruction (``path2reco``).
    """
    reco = reconstruction_of(recording_results)
    if reco is None:
        return {}
    # Recording fields: export_recording_fields() names its files without the
    # recording type, so W_RFI/W_RFII on disk belong to the last recording type.
    results = recording_results[-1]
    recording_range = params["recording_fields"]["recording_range"]
    if recording_range is None:
        recording_range = range(len(results))
    recording_range = list(recording_range)
    suffix = f"r_{recording_range[0]}_{recording_range[-1]}"

    # The labels must match the frames of W_RFI/W_RFII, i.e. the filtered
    # recordings in the exported range -- not the raw params["recordings_file"].
    fields = screenshot_recording_fields(
        results.iloc[recording_range],
        f"W_RFI_{suffix}.nii",
        f"W_RFII_{suffix}.nii",
        f"{recording_types[-1]}_{suffix}",
        reco,
    )
    # RF-referenced stat. maps: one 4-D map per recording type.
    maps = [
        screenshot_stat_map(
            f"{recording_type}_stat_map_contacts_referenced_{suffix}",
            recording_type,
            reco,
        )
        for recording_type in recording_types
    ]
    return merge_screenshots(fields, *maps)
