"""Pipeline for generating statistical maps using "monopolar" mapping in k folds."""

import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from bss_mapper.dataframe_methods import (
    drop_missing_recordings,
    filter_artifacts,
    load_recordings,
)
from bss_mapper.pipelines.mono_model import compute_mono_stat_map, compute_scores_mono
from bss_mapper.recording_fields import get_distance_mono_weights
from bss_mapper.roi import RegionOfInterest, assume_ROI_params
from bss_mapper.signals import get_artificial_mono_signal
from bss_mapper.utilities import lead_correlations_from_scores


def run_monoMapper_kFold_mapping(params, recording_type, cv_folds="LOLO"):
    """
    Run the pipeline to spatially map 'monopolar' LFPs

    Parameters:
    - params: dict, configutration of model's inputs and parameters
    - recording_type: str, type of the channels to map ('axial', 'transversal','all')
    - cv_folds: str, optional, type of parcellation for CV ('10-fold','10-fold-subject','LOLO','LOPO','LORO')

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

    # the model is more accurate when mapping transversal and axial channels separately
    if recording_type == "axial":
        recordings = recordings[~recordings["pairType"].isin(["WithinLevelSegments"])]
    elif recording_type == "transversal":
        recordings = recordings[recordings["pairType"].isin(["WithinLevelSegments"])]
    params["recording_type"] = recording_type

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
        raise SystemExit

    if params["signal_params"]["use_artificial_signal"]:
        # W_RF_iso[W_RF_iso < params['Nmap_thresholding']['weightThreshold']*1.0] = 0.0
        recordings["signal"] = get_artificial_mono_signal(ROI, W_RFs_mono, params)
    else:
        recordings["signal"] = recordings[params["signal_params"]["signal_type"]]

    # truncate ROI based on the N-map
    ROI.truncate_ROI(
        W_RFs_mono,
        params["Nmap_thresholding"]["NmapThreshold"],
        params["Nmap_thresholding"]["weightThreshold"],
        recording_type,
    )

    W_RFs_mono[
        W_RFs_mono
        < params["Nmap_thresholding"]["weightThreshold"] * params["threshold_factor"]
    ] = 0.0
    # W_RFs_mono = W_RFs_mono / params['threshold_factor']

    # export mono fields
    if params["recording_fields"]["export_RFs"]:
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

    # check for outliers
    # recordings = check_outlying_trajectories(recordings,W_RF_split,params['Nmap_thresholding']['weightThreshold'])

    lead_results = pd.DataFrame()
    recordings["scores_hat"] = np.nan

    ## run K-fold CV
    if cv_folds == "10-fold":
        # TBD: flexible N-fold based on the string value
        # folds defined across leads, not across patients!
        k = 10
        pts = recordings["hemi_ID"].unique()
    elif cv_folds == "LOLO":
        # leave-one-lead-out
        pts = recordings["hemi_ID"].unique()
        k = len(pts)
    elif cv_folds == "10-fold-subject":
        # folds defined across patients: both leads of a patient share a fold
        k = 10
        pts = recordings["ID"].unique()
    elif cv_folds == "LOPO":
        # leave-one-patient-out
        pts = recordings["ID"].unique()
        k = len(pts)
    elif cv_folds == "LORO":
        # leave-one-recording-out (one stat map per recording: slow for large R)
        pts = recordings.index.to_numpy()
        k = len(pts)
    else:
        print("The CV parcellation type is not supported")
        raise SystemExit()

    # patient-based folds (held-out leads selected by ID, not hemi_ID)
    by_subject = cv_folds in ("LOPO", "10-fold-subject")

    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    folds = []
    for train_index, test_index in kf.split(pts):
        folds.append((train_index, test_index))

    if params["processing"]["GPU_predictions"]:
        import cupy as cp

        W_RFs_above_N = cp.array(W_RFs_mono[ROI.vox_flat_above_N, :])
    else:
        W_RFs_above_N = np.array(W_RFs_mono[ROI.vox_flat_above_N, :])

    for fold_i in range(len(folds)):
        test_pts = []

        for pt in range(len(folds[fold_i][1])):
            test_pts.append(pts[folds[fold_i][1][pt]])

        if cv_folds == "LORO":
            recordings_test = recordings.loc[test_pts]
            recordings_train = recordings.drop(index=test_pts)
        elif by_subject:
            recordings_train = recordings[~recordings["ID"].isin(test_pts)]
            recordings_test = recordings[recordings["ID"].isin(test_pts)]
            test_pts = recordings_test["ID"].unique()
        else:
            recordings_train = recordings[~recordings["hemi_ID"].isin(test_pts)]
            recordings_test = recordings[recordings["hemi_ID"].isin(test_pts)]
            test_pts = recordings_test["hemi_ID"].unique()

        W_RFs_train = np.delete(W_RFs_mono, recordings_test.index, axis=1)

        # compute stat-maps
        Mono_stat_map_M = compute_mono_stat_map(
            recordings_train, ROI, W_RFs_train, params
        )

        lead_results, recordings, lost_records = compute_scores_mono(
            params,
            recordings,
            ROI,
            Mono_stat_map_M,
            W_RFs_mono,
            lead_results,
            test_pts=test_pts,
            fold_inx=fold_i,
            LOPO=by_subject,
            test_records=(
                recordings_test.index.to_numpy() if cv_folds == "LORO" else None
            ),
        )

    if cv_folds == "LORO":
        # lead-wise correlations of the held-out scores
        lead_results = lead_correlations_from_scores(
            recordings, params["stat_params"]["corr_type_per_lead"]
        )

    # save results
    lead_results.to_csv(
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

    return recordings
