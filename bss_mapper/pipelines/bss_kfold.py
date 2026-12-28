"""Pipeline for generating statistical maps for bipolar signal mapping in k folds."""

import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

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
from bss_mapper.utilities import compute_scores, lead_correlations_from_scores

W_RF_TYPE = "split"  # HARDCODED for NOW


def run_biMapper_kFold_mapping(params, recording_type, cv_folds="LOLO"):
    """
    Run the pipeline to spatially map bipolar LFPs

    Parameters:
    - params: dict, configutration of model's inputs and parameters
    - recording_type: str, type of the channels to map ('axial', 'transversal','all')
    - cv_folds: str, optional, type of parcellation for CV ('10-fold','10-fold-subject','LOLO','LOPO','LORO')

    Returns:
    - pd.DataFrame, per-recording results (as saved to the recordings results CSV)
    """

    # each fold fits its own stat. map on a subset, so an exported map would be
    # that of the last fold (all folds write the same file)
    if params["recording_fields"].get("export_stat_maps"):
        warnings.warn(
            "export_stat_maps is only supported for the circular fit; "
            f"disabled for cross-validation ({cv_folds}).",
            stacklevel=2,
        )
        params["recording_fields"]["export_stat_maps"] = False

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

    # MATLAB table corr
    # recordings['Hemi'] = 'right'
    # recordings['ID'] = 'Custom'
    recordings.loc[recordings["channel"] == "1", "channel"] = "01"
    recordings.loc[recordings["channel"] == "2", "channel"] = "02"
    recordings.loc[recordings["channel"] == "3", "channel"] = "03"
    recordings.loc[recordings["Hemi"] == "Right", "Hemi"] = "right"
    recordings.loc[recordings["Hemi"] == "Left", "Hemi"] = "left"
    params["recording_type"] = recording_type

    # drop recordings flagged with artifacts or missing mapping inputs
    recordings = filter_artifacts(recordings)
    recordings = drop_missing_recordings(recordings, params)

    # --- ROI and Recording Field Weights ---
    # --- ROI and Recording Field Weights ---
    ROI = RegionOfInterest()
    if params["recording_fields"]["useDistanceApproximation"]:
        if params["region_of_interest"]["auto_ROI"]:
            params_ROI = assume_ROI_params(recordings)
            params_ROI["resolution"] = params["region_of_interest"]["resolution"]
        else:
            params_ROI = params["region_of_interest"]

        ROI.create_ROI(params_ROI)
        W_RF_split, W_RF_iso = get_distance_weights(recordings, ROI.vox_coords)
    else:
        # ToDo: make sure there is no voxel drift
        if params["recording_fields"]["sEEG_RF_pipeline"]:
            if params["region_of_interest"]["auto_ROI"]:
                params_ROI = assume_ROI_params(recordings)
                params_ROI["resolution"] = params["region_of_interest"]["resolution"]
                ROI.create_ROI(params_ROI)
            else:
                ROI.import_ROI(params["recording_fields"]["template_RF_nii"])

            W_RF_split, W_RF_iso = get_recording_field_weights_sEEG(
                recordings, params["dataset_folder"], ROI
            )
        else:
            ROI.import_ROI(params["recording_fields"]["template_RF_nii"])
            W_RF_split, W_RF_iso = import_and_assemble_RFs(
                recordings, params["dataset_folder"], ROI.vox_coords
            )

    W_RFs = W_RF_iso if W_RF_TYPE == "isolated" else W_RF_split

    if params["recording_fields"]["export_RFs"]:
        export_recording_fields(
            ROI, W_RFs, params["recording_fields"]["recording_range"]
        )

    # --- Signal Generation ---
    if params["signal_params"]["use_artificial_signal"]:
        recordings["signal"] = get_artificial_signal(ROI, W_RF_iso, params)
    else:
        recordings["signal"] = recordings[params["signal_params"]["signal_type"]]
        recordings.loc[recordings["signal"] < 0.0, "signal"] = 0.0

    # --- Weight Thresholding ---
    W_RFs[
        W_RFs
        < params["Nmap_thresholding"]["weightThreshold"] * params["threshold_factor"]
    ] = 0.0
    W_RF_iso_max = np.maximum(W_RF_iso[:, :, 0], W_RF_iso[:, :, 1])

    # print(W_RF_iso_max.shape)
    # W_RF_iso_max_all = np.max(W_RF_iso_max,axis=1)
    # W_RF_iso_max_all_3D = np.reshape(W_RF_iso_max_all,[ROI.number_of_voxels[0],ROI.number_of_voxels[1],ROI.number_of_voxels[2]])
    # import nibabel as nib
    # img = nib.nifti1.Nifti1Image(W_RF_iso_max_all_3D, ROI.affine)
    # nib.save(img, 'W_RF_iso_max_all.nii')

    # truncate ROI based on the N-map
    ROI.truncate_ROI(
        W_RF_iso_max,
        params["Nmap_thresholding"]["NmapThreshold"],
        params["Nmap_thresholding"]["weightThreshold"],
        recording_type,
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

        W_RFs_train = np.delete(W_RFs, recordings_test.index, axis=1)

        # compute stat-maps
        stat_map_M = compute_stat_maps(recordings_train, ROI, W_RFs_train, params)

        # compute predicted scores
        lead_results, recordings, lost_records = compute_scores(
            params,
            recordings,
            ROI,
            stat_map_M,
            W_RFs,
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
        + "_lead_results_"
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
        + "_recordings_results_"
        + str(params["Nmap_thresholding"]["NmapThreshold"])
        + "_"
        + str(params["threshold_factor"])
        + ".csv",
        index=False,
    )

    return recordings
