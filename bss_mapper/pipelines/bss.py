"""Pipeline for generating statistical maps for bipolar signal mapping."""

import logging
from typing import Any, MutableMapping

import numpy as np
import pandas as pd

from bss_mapper.dataframe_methods import (
    drop_missing_recordings,
    filter_artifacts,
    load_recordings,
)
from bss_mapper.recording_fields import (
    export_recording_fields,
    get_distance_weights,
    get_recording_field_weights_sEEG,
    import_and_assemble_RFs,
)
from bss_mapper.roi import RegionOfInterest, assume_ROI_params
from bss_mapper.signals import get_artificial_signal
from bss_mapper.stats.parallel_tests import compute_stat_maps
from bss_mapper.utilities import (
    compute_scores,
    export_RF_referenced_stat_map,
    export_seeded_stat_map,
    export_signal_on_RF_channels,
)

logger = logging.getLogger(__name__)

W_RF_TYPE = "split"
_COLUMN_RENAMES = {
    "first_comp_1": "C1_X",
    "first_comp_2": "C1_Y",
    "first_comp_3": "C1_Z",
    "second_comp_1": "C2_X",
    "second_comp_2": "C2_Y",
    "second_comp_3": "C2_Z",
    "midPoint_1": "MidPoint_X",
    "midPoint_2": "MidPoint_Y",
    "midPoint_3": "MidPoint_Z",
}
_SCORE_COLUMNS = (
    "scores_hat",
    "T-map_coverage_RFI",
    "W_sum_coverage_RFI",
    "T-map_proportion_RFI",
    "T-map_coverage_RFII",
    "W_sum_coverage_RFII",
    "T-map_proportion_RFII",
)


def run_biMapper_mapping(
    params: MutableMapping[str, Any], recording_type: str
) -> pd.DataFrame:
    """Run the pipeline to spatially map bipolar LFP recordings.

    Returns the per-recording results (as saved to ``*_recordings_results_*.csv``).
    """
    recordings = _prepare_recordings(params, recording_type)
    roi, split_weights, isolated_weights = _create_roi_and_weights(recordings, params)
    recording_range = params["recording_fields"]["recording_range"]
    selected_weights = isolated_weights if W_RF_TYPE == "isolated" else split_weights

    if params["recording_fields"]["export_RFs"]:
        export_recording_fields(roi, selected_weights, recording_range)

    _assign_signal(recordings, roi, split_weights, isolated_weights, params)
    threshold = (
        params["Nmap_thresholding"]["weightThreshold"] * params["threshold_factor"]
    )
    selected_weights[selected_weights < threshold] = 0.0
    isolated_weights_max = np.maximum(
        isolated_weights[:, :, 0], isolated_weights[:, :, 1]
    )
    roi.truncate_ROI(
        isolated_weights_max,
        params["Nmap_thresholding"]["NmapThreshold"],
        params["Nmap_thresholding"]["weightThreshold"],
        recording_type,
    )

    stat_map = compute_stat_maps(recordings, roi, selected_weights, params)
    _export_stat_maps(
        stat_map,
        isolated_weights,
        recordings,
        recording_range,
        roi,
        params,
        recording_type,
    )

    for column in _SCORE_COLUMNS:
        recordings[column] = np.nan

    lead_results = pd.DataFrame()
    lead_results, recordings, _ = compute_scores(
        params,
        recordings,
        roi,
        stat_map,
        selected_weights,
        lead_results,
    )
    _save_results(lead_results, recordings, params, recording_type)
    return recordings


def _prepare_recordings(
    params: MutableMapping[str, Any], recording_type: str
) -> pd.DataFrame:
    """Load, normalize, and filter the input recordings."""
    recordings = load_recordings(params)
    recordings = rename_columns(recordings)

    recordings.loc[recordings["channel"] == "1", "channel"] = "01"
    recordings.loc[recordings["channel"] == "2", "channel"] = "02"
    recordings.loc[recordings["channel"] == "3", "channel"] = "03"
    recordings["Hemi"] = recordings["Hemi"].replace({"Right": "right", "Left": "left"})
    recordings["ID"] = recordings["ID"].astype(str)

    recordings = filter_artifacts(recordings)
    recordings = filter_recording_type(recordings, recording_type)
    params["recording_type"] = recording_type
    return drop_missing_recordings(recordings, params)


def _create_roi_and_weights(
    recordings: pd.DataFrame, params: MutableMapping[str, Any]
) -> tuple[RegionOfInterest, np.ndarray, np.ndarray]:
    """Create the ROI and construct split and isolated recording-field weights."""
    roi = RegionOfInterest()
    recording_fields = params["recording_fields"]
    roi_config = params["region_of_interest"]

    if recording_fields["useDistanceApproximation"]:
        roi_params = _get_roi_params(recordings, roi_config)
        roi.create_ROI(roi_params)
        split_weights, isolated_weights = get_distance_weights(
            recordings, roi.vox_coords
        )
    elif recording_fields["sEEG_RF_pipeline"]:
        if roi_config["auto_ROI"]:
            roi.create_ROI(_get_roi_params(recordings, roi_config))
        else:
            roi.import_ROI(recording_fields["template_RF_nii"])
        split_weights, isolated_weights = get_recording_field_weights_sEEG(
            recordings, params["dataset_folder"], roi
        )
    else:
        roi.import_ROI(recording_fields["template_RF_nii"])
        split_weights, isolated_weights = import_and_assemble_RFs(
            recordings, params["dataset_folder"], roi.vox_coords
        )

    return roi, split_weights, isolated_weights


def _get_roi_params(
    recordings: pd.DataFrame, roi_config: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    """Return configured ROI parameters, deriving the bounds when requested."""
    if not roi_config["auto_ROI"]:
        return roi_config

    roi_params = assume_ROI_params(recordings)
    roi_params["resolution"] = roi_config["resolution"]
    return roi_params


def _assign_signal(
    recordings: pd.DataFrame,
    roi: RegionOfInterest,
    split_weights: np.ndarray,
    isolated_weights: np.ndarray,
    params: MutableMapping[str, Any],
) -> None:
    """Assign the configured signal and export it over recording fields if needed."""
    signal_params = params["signal_params"]
    if signal_params["use_artificial_signal"]:
        recordings["signal"] = get_artificial_signal(roi, isolated_weights, params)
        export_signal_on_RF_channels(
            recordings,
            roi,
            split_weights,
            params["recording_fields"]["recording_range"],
        )
        return

    recordings["signal"] = recordings[signal_params["signal_type"]]
    recordings.loc[recordings["signal"] < 0.0, "signal"] = 0.0


def _export_stat_maps(
    stat_map: Any,
    isolated_weights: np.ndarray,
    recordings: pd.DataFrame,
    recording_range: range,
    roi: RegionOfInterest,
    params: MutableMapping[str, Any],
    recording_type: str,
) -> None:
    """Export requested statistical maps, converting GPU output only once."""
    postprocessing = params["postprocessing"]
    should_export = (
        postprocessing["seed_stat_map"] or params["recording_fields"]["export_RFs"]
    )
    if not should_export:
        return

    if params["processing"]["GPU_processing"]:
        stat_map = stat_map.get()

    if postprocessing["seed_stat_map"]:
        export_seeded_stat_map(
            stat_map,
            postprocessing["seed_file"],
            roi,
            postprocessing["seeded_map_file"],
            recording_type=recording_type,
        )
    if params["recording_fields"]["export_RFs"]:
        #export_RF_weigthed_stat_map(
        export_RF_referenced_stat_map(
            stat_map,
            isolated_weights,
            recordings,
            recording_range,
            roi,
            recording_type=recording_type,
        )


def _save_results(
    lead_results: pd.DataFrame,
    recordings: pd.DataFrame,
    params: MutableMapping[str, Any],
    recording_type: str,
) -> None:
    """Save per-lead scores and per-recording results to CSV files."""
    filename_parts = (
        recording_type,
        params["stat_params"]["test_type"],
        params["stat_params"]["test_against"],
        str(params["Nmap_thresholding"]["NmapThreshold"]),
        str(params["threshold_factor"]),
    )
    prefix = "_".join(filename_parts[:3])
    suffix = "_".join(filename_parts[3:])
    lead_results.to_csv(f"{prefix}_lead_results_{suffix}.csv", index=False)
    recordings.to_csv(f"{prefix}_recordings_results_{suffix}.csv", index=False)


def rename_columns(recordings: pd.DataFrame) -> pd.DataFrame:
    """Rename legacy coordinate column names to the canonical names."""
    return recordings.rename(columns=_COLUMN_RENAMES)


def filter_recording_type(
    recordings: pd.DataFrame, recording_type: str
) -> pd.DataFrame:
    """Select axial, transversal, or all recording pairs."""
    within_level = recordings["pairType"].eq("WithinLevelSegments")
    if recording_type == "axial":
        return recordings.loc[~within_level]
    if recording_type == "transversal":
        return recordings.loc[within_level]
    return recordings
