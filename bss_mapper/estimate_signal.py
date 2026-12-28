"""Predict signals for an external cohort from a precomputed 4-D stat map.

Usage::

    python -m bss_mapper.estimate_signal <study_folder> <recordings_ext.csv> \
        [--braindeer] [--output DIR]

The study folder holds the settings (``*_settings.json``) and the precomputed
model(s): one folder with the 4-D stat. map (``.npz``) and the ROI template
(``template_RF_nii`` of the settings), or two such folders ``*_RH`` and ``*_LH``.
With hemisphere models, recordings whose contacts both lie at negative X are
predicted with the ``_LH`` model, all others with ``_RH`` (see bss_mapper.study).

The predicted scores are saved to the ``--output`` folder (default:
``mapping_results_<YYYYmmdd_HHMMSS>`` in the current directory). If the recordings
contain the signal (``params["signal_params"]["signal_type"]``), each lead is
checked for misplacement against the discovery cohort of its model
(``S_10CV.csv`` / ``S_hat_10CV.csv`` in the model folder; models without them
skip the check). With ``--braindeer`` and at most
two leads, BrainDeer screenshots of the recording fields and the RF-referenced
stat. map are added to one report per lead.
"""

import argparse
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from bss_mapper.dataframe_methods import resolve_reco_paths
from bss_mapper.misplacement import check_misplacement
from bss_mapper.output_dir import run_in_output_dir
from bss_mapper.recording_fields import export_recording_fields, get_distance_weights
from bss_mapper.roi import RegionOfInterest
from bss_mapper.study import DISCOVERY_FILES, StudyModel, load_study, select_models
from bss_mapper.utilities import (
    compute_scores_ext,
    export_RF_referenced_stat_map,
    load_stat_map_full_4D,
)


def normalize_labels(recordings: pd.DataFrame) -> pd.DataFrame:
    """Harmonize channel and hemisphere labels with the discovery cohort."""
    recordings = recordings.copy()
    recordings["channel"] = recordings["channel"].astype(str).replace(
        {"1": "01", "2": "02", "3": "03"}
    )
    recordings["Hemi"] = recordings["Hemi"].replace({"Right": "right", "Left": "left"})
    recordings["ID"] = recordings["ID"].astype(str)
    return recordings


def apply_field_threshold(W_RFs: np.ndarray, params: dict) -> np.ndarray:
    """Zero recording-field weights below the discovery threshold, in place.

    Mirrors the discovery pipelines: weights below
    ``weightThreshold * threshold_factor`` are set to zero. The N-map threshold
    is deliberately not applied, since it restricts the discovery voxel space,
    which the precomputed stat. map already encodes.
    """
    threshold = (
        params["Nmap_thresholding"]["weightThreshold"] * params["threshold_factor"]
    )
    W_RFs[W_RFs < threshold] = 0.0
    return W_RFs


@contextmanager
def _working_dir(folder: Path) -> Iterator[None]:
    """Create ``folder`` and work inside it (the previous directory is restored)."""
    folder.mkdir(parents=True, exist_ok=True)
    previous = Path.cwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(previous)


def _predict_with_model(
    recordings: pd.DataFrame, model: StudyModel, params: dict
) -> tuple[np.ndarray, dict]:
    """Scores of ``recordings`` (reset index) with one model, and its arrays.

    The arrays (ROI, stat. map, mask, recording fields) are returned for the
    BrainDeer screenshots.
    """
    analyzed_mask = nib.load(model.template_nii).get_fdata()
    mask_stat_map = np.where(analyzed_mask.flatten() == 1.0)[0]
    roi = RegionOfInterest()
    roi.import_ROI(str(model.template_nii))  # in N space

    # full stat map of shape (Nx, Ny, Nz, M)
    stat_map_full_4D = np.nan_to_num(load_stat_map_full_4D(model.stat_map_file))

    RF2check, RF2check_iso = get_distance_weights(recordings, roi.vox_coords)
    apply_field_threshold(RF2check, params)
    scores = compute_scores_ext(stat_map_full_4D, RF2check, mask_stat_map)
    arrays = {
        "roi": roi,
        "stat_map_full_4D": stat_map_full_4D,
        "mask_stat_map": mask_stat_map,
        "RF2check": RF2check,
        "RF2check_iso": RF2check_iso,
    }
    return scores, arrays


def _external_screenshots(
    recordings_ext: pd.DataFrame,
    roi: RegionOfInterest,
    stat_map_full_4D: np.ndarray,
    mask_stat_map: np.ndarray,
    RF2check: np.ndarray,
    RF2check_iso: np.ndarray,
) -> dict:
    """Export the external fields and RF-referenced stat. map, screenshot both."""
    from bss_mapper.braindeer import (
        merge_screenshots,
        reconstruction_of,
        screenshot_recording_fields,
        screenshot_stat_map,
    )

    reco = reconstruction_of(recordings_ext)
    if reco is None:
        return {}

    recording_range = range(len(recordings_ext))
    suffix = f"r_{recording_range[0]}_{recording_range[-1]}"

    # W_RFI / W_RFII of the external recordings (one frame per recording)
    export_recording_fields(roi, RF2check, recording_range)

    # (M, M) stat. map over the analyzed voxels, as in get_stat_map_M_M():
    # rows are the 4th dimension of the full map, columns the voxels.
    M = stat_map_full_4D.shape[-1]
    stat_maps_M = np.moveaxis(stat_map_full_4D, -1, 0).reshape(M, -1)[:, mask_stat_map]
    roi.vox_flat_above_N = mask_stat_map
    export_RF_referenced_stat_map(
        stat_maps_M,
        RF2check_iso,
        recordings_ext,
        recording_range,
        roi,
        recording_type="external",
    )

    return merge_screenshots(
        screenshot_recording_fields(
            recordings_ext,
            f"W_RFI_{suffix}.nii",
            f"W_RFII_{suffix}.nii",
            f"external_{suffix}",
            reco,
        ),
        screenshot_stat_map(
            f"external_stat_map_contacts_referenced_{suffix}", "external", reco
        ),
    )


def estimate_signal(
    study_folder: str | Path,
    recordings_ext_file: str | Path,
    braindeer: bool = False,
) -> pd.DataFrame:
    """Score external recordings against a study's 4-D stat map(s), check misplacement.

    Each recording is predicted with the model chosen by select_models()
    (stored in the ``model`` column). With ``braindeer`` and at most two leads (one patient, whose reconstruction
    is given in the ``path2reco`` column), BrainDeer screenshots are added to one
    report per lead.
    """
    params, models = load_study(study_folder)
    if not params["recording_fields"].get("useDistanceApproximation", True):
        raise NotImplementedError(
            "External prediction supports only distance-approximated recording "
            "fields; VCM-based fields are not supported yet."
        )
    recordings_ext = normalize_labels(
        resolve_reco_paths(pd.read_csv(recordings_ext_file, sep=","), recordings_ext_file)
    )
    params["recording_type"] = "all"
    stat_params = params["stat_params"]
    signal_type = params["signal_params"]["signal_type"]

    recordings_ext = recordings_ext.reset_index(drop=True)
    recordings_ext["model"] = select_models(recordings_ext, models)
    recordings_ext["scores_hat"] = np.nan
    model_arrays = {}
    for name, rows in recordings_ext.groupby("model", sort=False):
        print(f"Predicting {len(rows)} recordings with model {name} ({models[name].folder})")
        scores, model_arrays[name] = _predict_with_model(
            rows.reset_index(drop=True), models[name], params
        )
        recordings_ext.loc[rows.index, "scores_hat"] = scores
    results_name = (
        f"{params['recording_type']}_{stat_params['test_type']}_"
        f"{stat_params['test_against']}_recordings_results_"
        f"{params['Nmap_thresholding']['NmapThreshold']}_{params['threshold_factor']}"
    )
    recordings_ext.to_csv(f"{results_name}.csv", index=False)

    # if there are no more than two leads, create BrainDeer screenshots
    # (before sorting: the exported frames follow the order of the input rows)
    screenshots = {}
    n_leads = recordings_ext.groupby(["ID", "Hemi"]).ngroups
    if braindeer:
        from bss_mapper.braindeer import braindeer_available

        if n_leads > 2:
            print(f"BrainDeer screenshots skipped: {n_leads} leads (at most 2).")
        elif braindeer_available():
            from bss_mapper.braindeer import merge_screenshots

            parts = []
            for name, rows in recordings_ext.groupby("model", sort=False):
                arrays = model_arrays[name]
                args = (
                    rows.reset_index(drop=True),
                    arrays["roi"],
                    arrays["stat_map_full_4D"],
                    arrays["mask_stat_map"],
                    arrays["RF2check"],
                    arrays["RF2check_iso"],
                )
                if len(model_arrays) == 1:
                    parts.append(_external_screenshots(*args))
                    continue
                # one subfolder per model: the exported files are named by
                # recording range only and would collide
                folder = Path(f"braindeer_{name}").resolve()
                with _working_dir(folder):
                    part = _external_screenshots(*args)
                parts.append(
                    {
                        lead: [(folder / png, caption) for png, caption in images]
                        for lead, images in part.items()
                    }
                )
            screenshots = merge_screenshots(*parts)

    # break by hemi-ID
    recordings_ext["hemi_ID"] = recordings_ext.groupby(["ID", "Hemi"]).ngroup()
    recordings_ext = recordings_ext.sort_values(by="hemi_ID", ascending=True)

    # if actual recordings are available, run the misplacement analysis (on ring
    # channels only) per model, against that model's discovery cohort
    has_signal = signal_type in recordings_ext.columns
    misplacements = {}
    if has_signal:
        rings = recordings_ext[
            (recordings_ext["pairType"] != "WithinLevelSegments")
            & (recordings_ext["pairType"] != "AcrossLevelsSegments")
        ]
        for name, df in rings.groupby("model", sort=False):
            model = models[name]
            if model.discovery is None:
                print(
                    f"Misplacement check skipped for model {name}: no discovery data "
                    f"({' / '.join(DISCOVERY_FILES)}) in {model.folder}."
                )
                continue
            pivoted = df.pivot(index="channel", columns="hemi_ID", values="scores_hat").dropna()
            pivoted_signal = df.pivot(
                index="channel", columns="hemi_ID", values=signal_type
            ).dropna()

            suffix = "" if len(models) == 1 else f"_{name}"
            S_ext = f"S_external{suffix}.csv"
            pivoted_signal.to_csv(S_ext, index_label="channel")
            S_hat_ext = f"S_hat_external{suffix}.csv"
            pivoted.to_csv(S_hat_ext, index_label="channel")

            print(f"Misplacement check, model {name}:")
            misplacements[name] = check_misplacement(*model.discovery, S_ext, S_hat_ext)

    # With at most two leads, plot each lead's bootstrap null and external score
    # (from which its misplacement p-value is computed).
    null_plots = {}
    if misplacements and n_leads <= 2:
        from functools import partial

        from bss_mapper.misplacement import plot_misplacement_null

        # S_ext columns (the misplacement probes) are hemi_IDs, read back as
        # text by read_signal_csv() ("0" or "0.0")
        lead_of = {
            int(hemi_id): f"{row.ID}_{row.Hemi}"
            for hemi_id, row in recordings_ext.groupby("hemi_ID").first().iterrows()
        }
        for misplacement in misplacements.values():
            for k, probe in enumerate(misplacement["labels"]):
                lead = lead_of[int(float(probe))]
                null_plots[lead] = partial(
                    plot_misplacement_null,
                    misplacement,
                    k,
                    f"Misplacement, lead {lead}: p = {misplacement['p_values'][k]:.3g}",
                )

    # if either BrainDeer or misplacement detection was conducted, write the report(s)
    if has_signal or screenshots:
        from bss_mapper.plotting_light import plot_results_light

        report = recordings_ext.copy()
        if has_signal:
            report["signal"] = report[signal_type]
        title = f"External cohort: {stat_params['test_type']}, {signal_type}"
        if has_signal:
            plot_results_light(
                report,
                report_file=f"{results_name}_light.html",
                title=title,
                extra_plots=list(null_plots.values()),
                cv_mode="external",
            )
        # one report per lead (at most two leads), with its screenshots and
        # misplacement plot if available -- also if the misplacement check was
        # skipped (no discovery data for the lead's model)
        for (lead_id, hemi), lead_results in report.groupby(["ID", "Hemi"]):
            lead = f"{lead_id}_{hemi}"
            if n_leads <= 2 and (has_signal or lead in screenshots):
                plot_results_light(
                    lead_results,
                    report_file=f"{results_name}_light_{lead}.html",
                    title=f"{title}, lead {lead}",
                    images=screenshots.get(lead, []),
                    extra_plots=[null_plots[lead]] if lead in null_plots else [],
                    cv_mode="external",
                )

    return recordings_ext


def main(argv: list[str] | None = None) -> None:
    """Parse ``argv`` (defaults to ``sys.argv[1:]``) and run the estimation."""
    parser = argparse.ArgumentParser(
        prog="bss_mapper.estimate_signal",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "study_folder",
        help="study folder with *_settings.json and the model folder(s) "
        "(4-D stat. map .npz and ROI template; optionally *_RH and *_LH)",
    )
    parser.add_argument("recordings_ext_file", help="external recordings (CSV)")
    parser.add_argument(
        "--braindeer",
        action="store_true",
        help="add BrainDeer screenshots to one report per lead (at most two leads)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="folder for all results (created if needed); "
        "default: ./mapping_results_<timestamp>",
    )
    args = parser.parse_args(argv)
    study_folder = Path(args.study_folder).expanduser().resolve()
    recordings_ext_file = Path(args.recordings_ext_file).resolve()

    with run_in_output_dir(args.output):
        estimate_signal(study_folder, recordings_ext_file, args.braindeer)


if __name__ == "__main__":
    main()
