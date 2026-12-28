"""Pipeline for generating statistical maps using "monopolar" mapping."""

import nibabel as nib
import numpy as np
import pandas as pd

from bss_mapper.dataframe_methods import (
    drop_missing_recordings,
    filter_artifacts,
    load_recordings,
)
from bss_mapper.pipelines.mono_model import compute_mono_stat_map, compute_scores_mono
from bss_mapper.recording_fields import get_distance_mono_weights
from bss_mapper.roi import RegionOfInterest, assume_ROI_params
from bss_mapper.signals import get_artificial_mono_signal
from bss_mapper.utilities import define_stat_monomap_peak


def run_monoMapper_mapping(params, recording_type):
    """
    Run the pipeline to spatially map 'monopolar' LFPs

    Parameters:
    - params: dict, configutration of model's inputs and parameters
    - recording_type: str, type of the channels to map ('axial', 'transversal','all')

    Returns:
    - pd.DataFrame, per-recording results (as saved to the recordings results CSV)
    """

    recordings = load_recordings(params)

    # Rename columns using a dictionary
    new_names = {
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
    recordings = recordings.rename(columns=new_names)

    # MATLAB table corr
    # recordings['Hemi'] = 'right'
    # recordings['ID'] = 'Custom'

    recordings.loc[recordings["channel"] == "1", "channel"] = "01"
    recordings.loc[recordings["channel"] == "2", "channel"] = "02"
    recordings.loc[recordings["channel"] == "3", "channel"] = "03"
    recordings.loc[recordings["Hemi"] == "Right", "Hemi"] = "right"
    recordings.loc[recordings["Hemi"] == "Left", "Hemi"] = "left"

    # drop recordings flagged with artifacts or missing mapping inputs
    recordings = filter_artifacts(recordings)
    recordings = drop_missing_recordings(recordings, params)

    # the model is more accurate when mapping transversal and axial channels separately
    if recording_type == "axial":
        recordings = recordings[~recordings["pairType"].isin(["WithinLevelSegments"])]
    elif recording_type == "transversal":
        recordings = recordings[recordings["pairType"].isin(["WithinLevelSegments"])]
    params["recording_type"] = recording_type

    recordings = recordings.reset_index(drop=True)

    # create a voxel space for the analysis
    ROI = RegionOfInterest()

    # import/define recording fields
    if params["recording_fields"]["useDistanceApproximation"]:
        if params["region_of_interest"]["auto_ROI"]:
            params_ROI = assume_ROI_params(recordings)
            params_ROI["resolution"] = params["region_of_interest"]["resolution"]
        else:
            params_ROI = params["region_of_interest"]

        ROI.create_ROI(params_ROI)
        W_RFs_mono = get_distance_mono_weights(recordings, ROI.vox_coords)
    else:
        print("Monopolar VCM-based RFs are not implemented.")

    if params["signal_params"]["use_artificial_signal"]:
        recordings["signal"] = get_artificial_mono_signal(ROI, W_RFs_mono, params)
    else:
        recordings["signal"] = recordings[params["signal_params"]["signal_type"]]

    if params["recording_fields"]["export_RFs"]:
        # export mono fields
        W_RFs_mono_range = W_RFs_mono[
            :, params["recording_fields"]["recording_range"]
        ].T
        W_RFs_mono_3D = np.reshape(
            W_RFs_mono_range,
            [
                len(params["recording_fields"]["recording_range"]),
                ROI.number_of_voxels[0],
                ROI.number_of_voxels[1],
                ROI.number_of_voxels[2],
            ],
        )
        img = nib.nifti1.Nifti1Image(np.moveaxis(W_RFs_mono_3D, 0, -1), ROI.affine)
        nib.save(img, "W_RF_mono.nii")

        for rec_i, rec in enumerate(params["recording_fields"]["recording_range"]):
            W_RFs_mono_3D[rec_i, :, :, :] = recordings["signal"][rec] * (
                W_RFs_mono_3D[rec_i, :, :, :] != 0.0
            )

        img = nib.nifti1.Nifti1Image(np.moveaxis(W_RFs_mono_3D, 0, -1), ROI.affine)
        nib.save(
            img,
            "Signal_mono_RF_r_"
            + str(params["recording_fields"]["recording_range"][0])
            + "_"
            + str(params["recording_fields"]["recording_range"][-1])
            + ".nii",
        )

    # export_signal_on_RF_channels(recordings,ROI,W_RFs,params['recording_fields']['recording_range'])

    # check for outliers
    # recordings = check_outlying_trajectories(recordings,W_RFs,params['Nmap_thresholding']['weightThreshold'])

    # truncate ROI based on the N-map
    ROI.truncate_ROI(
        W_RFs_mono,
        params["Nmap_thresholding"]["NmapThreshold"],
        params["Nmap_thresholding"]["weightThreshold"],
        recording_type,
    )
    # W_RFs_mono = W_RFs_mono / params['threshold_factor']
    W_RFs_mono[
        W_RFs_mono
        < params["Nmap_thresholding"]["weightThreshold"] * params["threshold_factor"]
    ] = 0.0

    # check the monomap
    Mono_T_map_above_N = compute_mono_stat_map(recordings, ROI, W_RFs_mono, params)

    recordings_mono = recordings
    pts = recordings["ID"].unique()
    lead_results_mono = pd.DataFrame()
    lead_results_mono, recordings, lost_records = compute_scores_mono(
        params, recordings_mono, ROI, Mono_T_map_above_N, W_RFs_mono, lead_results_mono
    )

    # save results
    lead_results_mono.to_csv(
        recording_type
        + "_"
        + params["stat_params"]["test_type"]
        + "_"
        + params["stat_params"]["test_against"]
        + "_lead_results_mono_"
        + str(params["Nmap_thresholding"]["NmapThreshold"])
        + "_"
        + str(params["threshold_factor"])
        + ".csv",
        index=False,
    )
    recordings.to_csv(
        recording_type
        + "_"
        + params["stat_params"]["test_type"]
        + "_"
        + params["stat_params"]["test_against"]
        + "_recordings_results_mono_"
        + str(params["Nmap_thresholding"]["NmapThreshold"])
        + "_"
        + str(params["threshold_factor"])
        + ".csv",
        index=False,
    )

    # recordings_only_predicted = recordings_mono.dropna()
    # from scipy.stats import spearmanr, pearsonr
    # res_pears = pearsonr(recordings_only_predicted['scores_hat'],recordings_only_predicted['signal'])
    # res_spear = spearmanr(recordings_only_predicted['scores_hat'],recordings_only_predicted['signal'])
    # print("Mono Pearson's r': ", res_pears.statistic, "  p: ", res_pears.pvalue)
    # print("Mono Spearman's r': ", res_spear.statistic, "  p: ", res_spear.pvalue)

    if params["postprocessing"]["compute_stat_map_peak"]:
        define_stat_monomap_peak(params, ROI, Mono_T_map_above_N)

    return recordings
