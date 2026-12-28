"""Study folder of a precomputed model (settings + stat. map), and model selection.

Layout of a study folder (e.g. ``Butenko_et_al_2026``)::

    <study>/
    ├── <name>_settings.json          parameters of the discovery run
    └── <model folder>/               one model ...
        ├── <...>.npz                 4-D stat. map (key 'stat_map')
        ├── <template_RF_nii>         ROI template named in the settings
        ├── S_10CV.csv                optional: discovery signal (channels x leads)
        └── S_hat_10CV.csv            optional: its 10-fold CV estimates, for the
                                      misplacement check of external leads

or, with one model per hemisphere, two model folders ``<...>_RH`` and
``<...>_LH`` (each as above). Recordings (rows) whose contacts both lie at
negative X are predicted with the ``_LH`` model, all others with ``_RH``.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from bss_mapper.output_dir import absolute_input_paths

HEMISPHERES = ("RH", "LH")
# discovery-cohort signal (S) and its 10-fold cross-validated estimates (S_hat)
DISCOVERY_FILES = ("S_10CV.csv", "S_hat_10CV.csv")


@dataclass(frozen=True)
class StudyModel:
    """A precomputed model: its stat. map, ROI template and discovery data."""

    name: str  # "RH", "LH", or the folder name for a single model
    folder: Path
    stat_map_file: Path
    template_nii: Path
    # (S, S_hat) of the discovery cohort, None if not provided
    discovery: tuple[Path, Path] | None = None


def _only(files: list[Path], what: str, folder: Path) -> Path:
    if len(files) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {what} in {folder}, found {len(files)}"
            + (f": {[f.name for f in files]}" if files else "")
            + "."
        )
    return files[0]


def _load_model(name: str, folder: Path, template_name: str) -> StudyModel:
    stat_map_file = _only(sorted(folder.glob("*.npz")), "stat. map (*.npz)", folder)
    template_nii = folder / template_name
    if not template_nii.is_file():
        raise FileNotFoundError(
            f"ROI template {template_name!r} (recording_fields.template_RF_nii "
            f"of the settings) not found in {folder}."
        )
    discovery = tuple((folder / f).resolve() for f in DISCOVERY_FILES)
    present = [f.is_file() for f in discovery]
    if any(present) and not all(present):
        raise FileNotFoundError(
            f"Misplacement check needs both {list(DISCOVERY_FILES)} in {folder}, "
            f"found only {[f.name for f, ok in zip(discovery, present) if ok]}."
        )
    return StudyModel(
        name,
        folder.resolve(),
        stat_map_file.resolve(),
        template_nii.resolve(),
        discovery if all(present) else None,
    )


def load_study(study_folder: str | Path) -> tuple[dict, dict[str, StudyModel]]:
    """Read the settings and the model(s) of a study folder.

    Returns ``(params, models)``: ``models`` maps ``"RH"`` / ``"LH"`` to the
    hemisphere models if ``_RH`` / ``_LH`` folders exist, otherwise holds the
    single model folder under its name.
    """
    study = Path(study_folder).expanduser().resolve()
    if not study.is_dir():
        raise NotADirectoryError(f"Study folder {study} does not exist.")

    settings_file = _only(sorted(study.glob("*_settings.json")), "*_settings.json", study)
    with open(settings_file) as fp:
        params = json.load(fp)
    absolute_input_paths(params, study)  # other inputs (e.g. seed_file)
    template_name = Path(params["recording_fields"]["template_RF_nii"]).name

    subfolders = sorted(p for p in study.iterdir() if p.is_dir())
    hemi_folders = {
        hemi: [p for p in subfolders if p.name.endswith(f"_{hemi}")] for hemi in HEMISPHERES
    }
    if any(hemi_folders.values()):
        models = {
            hemi: _load_model(hemi, _only(folders, f"*_{hemi} folder", study), template_name)
            for hemi, folders in hemi_folders.items()
            if folders
        }
    else:
        folder = _only(
            [p for p in subfolders if any(p.glob("*.npz"))], "model folder (with *.npz)", study
        )
        models = {folder.name: _load_model(folder.name, folder, template_name)}
    return params, models


def select_models(recordings: pd.DataFrame, models: dict[str, StudyModel]) -> pd.Series:
    """Name of the model to predict each recording (row) with.

    With hemisphere models, ``"LH"`` if both contacts (``C1_X``, ``C2_X``) are
    at negative X, otherwise ``"RH"``. With a single model, that model.
    """
    if not set(models) <= set(HEMISPHERES):
        (name,) = models
        return pd.Series(name, index=recordings.index, name="model")

    left = (recordings["C1_X"] < 0) & (recordings["C2_X"] < 0)
    selected = left.map({True: "LH", False: "RH"}).rename("model")
    missing = set(selected) - set(models)
    if missing:
        raise ValueError(
            f"Recordings require the {sorted(missing)} model(s), but the study "
            f"folder provides only {sorted(models)}."
        )
    return selected
