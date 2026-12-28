"""Scoring, export and miscellaneous utilities for bipolar LFP mapping."""

import os
import time

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import affine_transform, convolve
from scipy.spatial import distance
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

try:
    import cupy as cp

    _CUPY_AVAILABLE = True
except ImportError:
    # import numpy as xp
    _CUPY_AVAILABLE = False

# Laplace's eq based on spherical shells
INNER_R = 0.65
OUTER_R = 300.0
INNER_V = 1.0

# def compute_laplace_approx(distances):
#     """
#     Compute Laplace's equation to approximate recording fields in a homogeneous VCM

#     Args:
#         distances: NumPy array Nx1, distances at which the electric potential is to be computed
#     Returns:
#         NumPy array Nx1
#     """
#     return (-1*INNER_V * INNER_R) / (OUTER_R - INNER_R) + (1 / distances) * (INNER_V) * INNER_R * OUTER_R / (OUTER_R - INNER_R)


def compute_laplace_approx(distances):
    """
    Compute Laplace's equation to approximate recording electric fields in a homogeneous VCM

    Args:
        distances: NumPy array Nx1, distances at which the electric field is to be computed
    Returns:
        NumPy array Nx1 (Electric field magnitude)
    """
    return (1000 / (distances**2)) * (INNER_V * INNER_R * OUTER_R) / (OUTER_R - INNER_R)


def check_outlying_trajectories(recordings, W_RF_split, weightThreshold):
    """
    For each recording, compute an angular deviation from the average trajectory
    and check if its recording field is "sufficiently strong" in the ROI

    Args:
        recordings: pandas dataframe with R entries that describe recorded data.
        W_RF_split: NumPy array of shape (N,R,2) containing the recording fields across voxels, recordings and channel parts
        weightThreshold: float, minimal value of the recording field in the voxel to be considered
    Returns:
        pandas dataframe with only axial recordings and corresponding angular deviation of the trajectories
    """

    # ToDo: add angles directly to recordings instead

    recordings_axial = recordings[~recordings["pairType"].isin(["WithinLevelSegments"])]
    recordings_axial = recordings_axial.reset_index(drop=True)
    x_av = np.mean(recordings_axial.gradientUnitVector_1[:])
    y_av = np.mean(recordings_axial.gradientUnitVector_2[:])
    z_av = np.mean(recordings_axial.gradientUnitVector_3[:])
    av_traj = np.array([x_av, y_av, z_av])
    av_traj_norm = av_traj / np.linalg.norm(av_traj)

    recordings["angle_deviation"] = 0.0
    for record_i in range(recordings.shape[0]):
        if recordings["pairType"][record_i] != "WithinLevelSegments":
            lead_traj = np.array(
                [
                    recordings.gradientUnitVector_1[record_i],
                    recordings.gradientUnitVector_2[record_i],
                    recordings.gradientUnitVector_3[record_i],
                ]
            )
            dot_product = np.dot(av_traj_norm, lead_traj)
            dot_product = np.clip(dot_product, -1.0, 1.0)
            angle_radians = np.arccos(dot_product)
            recordings.loc[record_i, "angle_deviation"] = np.degrees(angle_radians)
        elif (
            recordings["ID"][record_i] == recordings["ID"][record_i - 1]
            and recordings["Hemi"][record_i] == recordings["Hemi"][record_i - 1]
        ):
            # assuming that transversal recordings are never the first for the lead
            recordings.loc[record_i, "angle_deviation"] = recordings["angle_deviation"][
                record_i - 1
            ]
        else:
            print("First recording of the lead is transversal, wrong angle deviations!")
            # recordings['angle_deviation'] = 0.0
            # break

        # check that each contact of each recording > threshold
        # max(W_RF_I(record)) * max(W_RF_II(record)) > threshold
        if (
            np.max(W_RF_split[:, record_i, 0]) * np.max(W_RF_split[:, record_i, 1])
            < weightThreshold**2
        ):
            print("Poor coverage for recording: ", record_i)

    return recordings


def compute_scores(
    params,
    recordings,
    ROI,
    stat_maps_M,
    W_RFs,
    lead_results,
    test_pts=None,
    fold_inx=-1,
    LOPO=False,
    test_records=None,
):
    """
    Computes scores for recordings based on statistical maps and recording fields.

    Args:
        params (dict): Input parameters.
        recordings (pd.DataFrame): DataFrame containing recording data.
        ROI (RegionOfInterest): Region of Interest object.
        stat_maps_M: NumPy array of shape (M,M), 4-D statistical map in the truncated space.
        W_RFs: NumPy array of shape (N,R,2) containing the recording fields across voxels, recordings and channel parts
        lead_results (pd.DataFrame): DataFrame to store per-lead results.
        test_pts (list, optional): IDs for out-of-fold evaluation. Defaults to None (all recordings).
        fold_inx (int, optional): Index for the left-out fold. Defaults to -1 (no fold).
        LOPO (bool, optional): If True, use patient-based parcellation of folds
        test_records (array, optional): recording indices to score (LORO); if given,
            only these are scored and no per-lead correlation is computed

    Returns:
        tuple: A tuple containing:
            - lead_results (pd.DataFrame): DataFrame with per-lead results.
            - recordings (pd.DataFrame): Updated recordings DataFrame with estimated scores.
            - lost_records (int): Number of recordings where score estimation was skipped.
    """

    # 1. Data Preparation & Preprocessing
    W_RFs = _preprocess_W_RFs(W_RFs)
    W_RFs_M = W_RFs[ROI.vox_flat_above_N, :, :]
    W_RF = np.maximum(W_RFs[:, :, 0], W_RFs[:, :, 1])
    W_RF_sum = np.sum(W_RF, axis=1)

    # sum map to check for the coverage quality
    W_RFI_sum_record = np.sum(W_RFs_M[:, :, 0], axis=0)
    W_RFII_sum_record = np.sum(W_RFs_M[:, :, 1], axis=0)

    # GPU Handling
    use_gpu = params["processing"]["GPU_predictions"]
    if use_gpu:
        import cupy as cp

        stat_maps_M = cp.array(stat_maps_M)
        W_RFI_sum_record = cp.array(W_RFI_sum_record)
        W_RFII_sum_record = cp.array(W_RFII_sum_record)
        W_RFs_M = cp.array(W_RFs_M)
    xp = cp if use_gpu else np

    # For odds ratios, untested / non-significant pairs are NaN (the null is 1,
    # not 0): they are always excluded from the score (and from its denominators).
    # For the other tests these pairs are 0 and by default enter the denominators
    # as r = 0; with stat_params["skip_untested_pairs"] they are excluded instead.
    # After thresholding, a stat is nonzero iff the pair was tested and significant.
    if params["stat_params"]["test_type"] == "Odds Ratio":
        stat_map_defined = (~xp.isnan(stat_maps_M)).astype(float)
        stat_maps_M = xp.where(stat_map_defined > 0, stat_maps_M, 0.0)
        stat_map_binary = stat_map_defined.astype(bool)
    else:
        stat_maps_M = xp.nan_to_num(stat_maps_M, nan=0.0)
        stat_map_binary = stat_maps_M.astype(bool)
        if params["stat_params"].get("skip_untested_pairs", False):
            stat_map_defined = stat_map_binary.astype(float)
        else:
            stat_map_defined = None

    if use_gpu:
        stat_map_binary_merged = cp.sum(stat_map_binary, axis=0).astype(bool)
    else:
        stat_map_binary_merged = np.sum(stat_map_binary, axis=0).astype(bool)

    # 3. Main Processing Loop
    lost_records = 0
    tic = time.perf_counter()
    lead_rows = []
    corr_type = params["stat_params"]["corr_type_per_lead"]
    for pt_entry, correlate in leads_to_score(
        recordings, test_pts, fold_inx, LOPO, test_records
    ):
        scores_lead = []
        scores_hat_lead = []

        for record_i in range(pt_entry.shape[0]):
            # Compute Coverage
            recordings.loc[pt_entry.index[record_i], "T-map_coverage_RFI"] = (
                _compute_coverage(
                    stat_map_binary_merged,
                    W_RFs_M[:, pt_entry.index[record_i], 0],
                    use_gpu,
                )
            )
            recordings.loc[pt_entry.index[record_i], "T-map_coverage_RFII"] = (
                _compute_coverage(
                    stat_map_binary_merged,
                    W_RFs_M[:, pt_entry.index[record_i], 1],
                    use_gpu,
                )
            )

            recordings.loc[pt_entry.index[record_i], "W_sum_coverage_RFI"] = (
                _compute_w_coverage(W_RF_sum, W_RFs[:, pt_entry.index[record_i], 0])
            )
            recordings.loc[pt_entry.index[record_i], "W_sum_coverage_RFII"] = (
                _compute_w_coverage(W_RF_sum, W_RFs[:, pt_entry.index[record_i], 1])
            )

            # we can also check how many T-maps voxels have W_RFs above the threshold in relation to the total number of voxels
            WI_on_T = stat_map_binary_merged * W_RFs_M[:, pt_entry.index[record_i], 0]
            WII_on_T = stat_map_binary_merged * W_RFs_M[:, pt_entry.index[record_i], 1]
            vox_Wthresh_I = np.where(
                W_RFs[:, pt_entry.index[record_i], 0]
                > params["Nmap_thresholding"]["weightThreshold"]
            )
            vox_Wthresh_II = np.where(
                W_RFs[:, pt_entry.index[record_i], 1]
                > params["Nmap_thresholding"]["weightThreshold"]
            )
            if params["processing"]["GPU_predictions"]:
                vox_Wthresh_I_in_T = cp.where(
                    WI_on_T > params["Nmap_thresholding"]["weightThreshold"]
                )
                vox_Wthresh_II_in_T = cp.where(
                    WII_on_T > params["Nmap_thresholding"]["weightThreshold"]
                )
            else:
                vox_Wthresh_I_in_T = np.where(
                    WI_on_T > params["Nmap_thresholding"]["weightThreshold"]
                )
                vox_Wthresh_II_in_T = np.where(
                    WII_on_T > params["Nmap_thresholding"]["weightThreshold"]
                )

            # A recording without any voxel above weightThreshold has zero
            # coverage (proportion 0), so it is excluded by the overlap check.
            recordings.loc[pt_entry.index[record_i], "T-map_proportion_RFII"] = (
                vox_Wthresh_II_in_T[0].size / vox_Wthresh_II[0].size
                if vox_Wthresh_II[0].size > 0
                else 0.0
            )
            recordings.loc[pt_entry.index[record_i], "T-map_proportion_RFI"] = (
                vox_Wthresh_I_in_T[0].size / vox_Wthresh_I[0].size
                if vox_Wthresh_I[0].size > 0
                else 0.0
            )

            # Apply overlap threshold filtering
            if params["Nmap_thresholding"]["excludeUncoveredRecordings"]:
                if _apply_overlap_threshold(
                    recordings, pt_entry.index[record_i], params
                ):
                    lost_records += 1
                    continue

            # Compute Score
            score_hat = _compute_score(
                stat_maps_M,
                W_RFs_M,
                W_RFII_sum_record,
                W_RFI_sum_record,
                pt_entry.index[record_i],
                use_gpu,
                stat_map_defined,
            )

            # no defined (tested & significant) pair under this recording
            if stat_map_defined is not None and not bool(xp.isfinite(score_hat)):
                lost_records += 1
                continue

            if use_gpu:
                scores_hat_lead.append(cp.float32(score_hat.get()))
                recordings.loc[pt_entry.index[record_i], "scores_hat"] = cp.float32(
                    score_hat.get()
                )
            else:
                scores_hat_lead.append(score_hat)
                recordings.loc[pt_entry.index[record_i], "scores_hat"] = score_hat

            recordings.loc[pt_entry.index[record_i], "fold"] = fold_inx
            scores_lead.append(recordings["signal"][pt_entry.index[record_i]])

        # 4. Lead-wise correlation (not for LORO: one recording per fold)
        if correlate:
            lead_rows.append(
                lead_correlation_row(pt_entry, scores_hat_lead, scores_lead, corr_type)
            )

    if lead_rows:
        lead_results = append_lead_result(lead_results, lead_rows)

    toc = time.perf_counter()
    # print(f"Scores computed in {toc - tic:0.4f} seconds")

    return lead_results, recordings, lost_records


def leads_to_score(
    recordings, test_pts=None, fold_inx=-1, LOPO=False, test_records=None
):
    """
    Split the recordings to be scored into leads (one hemisphere of one patient).

    Returns a list of ``(lead_recordings, correlate)``; ``correlate`` is False only
    for LORO (``test_records``), where the held-out recording(s) are scored without
    a per-lead correlation.

    * LORO (``test_records``): the given recordings.
    * CV (``fold_inx != -1``): the leads of the held-out patients (``LOPO``) or of
      the held-out ``hemi_ID`` values (``test_pts``).
    * otherwise: all leads of the patients in ``test_pts`` (default: all patients).
    """
    if test_records is not None:
        return [(recordings.loc[test_records], False)]

    # test_pts may be any array-like: with pandas >= 3, unique() of a string
    # column (e.g. patient IDs) is a StringArray, not an np.ndarray
    if test_pts is not None and fold_inx != -1:
        column = "ID" if LOPO else "hemi_ID"
        selected = recordings[recordings[column].isin(test_pts)]
    elif test_pts is not None:
        selected = recordings[recordings["ID"].isin(test_pts)]
    else:
        selected = recordings

    keys = "hemi_ID" if "hemi_ID" in selected else ["ID", "Hemi"]
    return [(lead, True) for _, lead in selected.groupby(keys, sort=False)]


def append_lead_result(lead_results, lead_rows):
    """Append per-lead rows to ``lead_results`` (dropping empty pre-allocated rows)."""
    new_rows = pd.DataFrame(lead_rows)
    if lead_results is None:
        return new_rows
    existing = lead_results.dropna(how="all")
    if existing.empty:
        return new_rows
    return pd.concat([existing, new_rows], ignore_index=True)


def lead_correlation_row(lead, scores_hat, signals, corr_type):
    """One row of lead-wise results (NaN correlation if fewer than 2 scores)."""
    row = {"ID": lead["ID"].iloc[0], "Hemi": lead["Hemi"].iloc[0]}
    if "hemi_ID" in lead:
        row["hemi_ID"] = lead["hemi_ID"].iloc[0]
    row["n_scored"] = len(scores_hat)
    row["corr_coef"], row["p_value"] = np.nan, np.nan
    if len(scores_hat) >= 2:
        correlate = spearmanr if corr_type == "Spearman" else pearsonr
        res = correlate(scores_hat, signals)
        row["corr_coef"], row["p_value"] = res.statistic, res.pvalue
    return row


def lead_correlations_from_scores(recordings, corr_type="Spearman", min_records=3):
    """
    Per-lead (hemi_ID) correlation between out-of-fold ``scores_hat`` and signal.

    Used for leave-one-recording-out CV, where each fold holds a single recording,
    so lead-wise correlations can only be computed after all folds are scored.
    Leads with fewer than ``min_records`` scored recordings get NaN.
    """
    rows = []
    for hemi_id, lead in recordings.groupby("hemi_ID"):
        lead = lead.dropna(subset=["scores_hat", "signal"])
        row = {
            "ID": lead["ID"].iloc[0] if len(lead) else np.nan,
            "Hemi": lead["Hemi"].iloc[0] if len(lead) else np.nan,
            "hemi_ID": hemi_id,
            "corr_coef": np.nan,
            "p_value": np.nan,
        }
        varies = lead["scores_hat"].nunique() > 1 and lead["signal"].nunique() > 1
        if len(lead) >= min_records and varies:
            correlate = spearmanr if corr_type == "Spearman" else pearsonr
            res = correlate(lead["scores_hat"], lead["signal"])
            row["corr_coef"], row["p_value"] = res.statistic, res.pvalue
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------- Helper Functions -----------------


def _preprocess_W_RFs(W_RFs):
    """Preprocesses the recording fields (W_RFs)."""

    # nulify inverse pairs (important for W_RF_isolated)
    mask_I = W_RFs[:, :, 0] >= W_RFs[:, :, 1]
    W_RFs[~mask_I, 0] = 0.0
    W_RFs[mask_I, 1] = 0.0

    return W_RFs


def _compute_coverage(stat_map_binary_merged, W_RF_slice, use_gpu):
    """Computes the coverage based on the statistical map and recording field."""
    if use_gpu:
        return (cp.sum(stat_map_binary_merged * W_RF_slice)).get()
    else:
        return np.sum(stat_map_binary_merged * W_RF_slice)


def _compute_w_coverage(W_RF_sum, W_RF_slice):
    """Computes the coverage based on the weighted recording field."""
    return np.sum(W_RF_sum * W_RF_slice)


def _apply_overlap_threshold(recordings, record_index, params):
    """Applies overlap threshold filtering."""
    overlap_threshold = params["Nmap_thresholding"]["overlapThreshold"]
    proportion_RFI = recordings.loc[record_index, "T-map_proportion_RFI"]
    proportion_RFII = recordings.loc[record_index, "T-map_proportion_RFII"]

    if proportion_RFI < overlap_threshold or proportion_RFII < overlap_threshold:
        return True  # Skip recording
    return False  # Keep recording


def _compute_score(
    stat_maps_M,
    W_RFs_M,
    W_RFII_sum_record,
    W_RFI_sum_record,
    record_i,
    use_gpu,
    stat_map_defined=None,
):
    """
    Computes the recording score (Eq. 2)::

        sum_ij wI_i wII_j r_ij / sum_ij wI_i wII_j

    If ``stat_map_defined`` (M, M; 1 = defined, 0 = undefined) is given, only
    defined pairs enter both the numerator and the denominator (NaN if none).
    Otherwise all pairs count, and the denominator is sum(wI) * sum(wII).
    """
    w_I = W_RFs_M[:, record_i, 0]
    w_II = W_RFs_M[:, record_i, 1]
    numerator = w_I @ (stat_maps_M.T @ w_II)
    if stat_map_defined is None:
        return numerator / (W_RFI_sum_record[record_i] * W_RFII_sum_record[record_i])
    denominator = w_I @ (stat_map_defined.T @ w_II)
    return numerator / denominator if denominator > 0 else np.nan * numerator


def fit_linear_model_and_compute_rmse(X, y):
    """
    Fits a linear regression model and computes the root mean squared error (RMSE).

    Args:
        X (array-like): Input features (independent variables).
        y (array-like): Target values (dependent variable).

    Returns:
        tuple: A tuple containing the fitted model and the RMSE.
    """

    # Reshape X if it's a 1D array (single feature)
    if len(X.shape) == 1:
        X = X.reshape(-1, 1)

    # Reshape y if it's a 1D array
    if len(y.shape) == 1:
        y = y.reshape(-1, 1)

    # Create and fit the linear regression model
    model = LinearRegression()
    model.fit(X, y)

    # Make predictions
    y_pred = model.predict(X)

    # Compute the RMSE
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    abs_err = abs(y - y_pred)

    return model, rmse, abs_err


def export_signal_on_RF_channels(recordings, ROI, W_RF_split, recording_range):
    """
    Plot signals on recording fields of bipolar channels

    Args:
        recordings: pandas dataframe with R entries that describe recorded data.
        ROI: a RegionOfInterest instance
        W_RF_split: NumPy array of shape (N,R,2) containing the recording fields across voxels, recordings and channel parts
        recording_range: range of the speficied indices of recordings
    """

    thresh = 0.01

    W_RF_I_split = W_RF_split[:, recording_range, 0].T
    W_RF_I_split_3D = np.reshape(
        W_RF_I_split,
        [
            len(recording_range),
            ROI.number_of_voxels[0],
            ROI.number_of_voxels[1],
            ROI.number_of_voxels[2],
        ],
    )
    # img = nib.nifti1.Nifti1Image(W_RF_I_split_3D.T, ROI_affine)

    W_RF_I_split_3D[W_RF_I_split_3D < thresh] = 0.0
    for rec_i, rec in enumerate(recording_range):
        W_RF_I_split_3D[rec_i, :, :, :] = recordings["signal"][rec] * (
            W_RF_I_split_3D[rec_i, :, :, :] != 0.0
        )

    img = nib.nifti1.Nifti1Image(np.moveaxis(W_RF_I_split_3D, 0, -1), ROI.affine)
    nib.save(
        img,
        "Signal_RFI_r_"
        + str(recording_range[0])
        + "_"
        + str(recording_range[-1])
        + ".nii",
    )

    W_RF_II_split = W_RF_split[:, recording_range, 1].T
    W_RF_II_split_3D = np.reshape(
        W_RF_II_split,
        [
            len(recording_range),
            ROI.number_of_voxels[0],
            ROI.number_of_voxels[1],
            ROI.number_of_voxels[2],
        ],
    )
    # img = nib.nifti1.Nifti1Image(W_RF_II_split_3D.T, ROI_affine)

    W_RF_II_split_3D[W_RF_II_split_3D < thresh] = 0.0
    for rec_i, rec in enumerate(recording_range):
        W_RF_II_split_3D[rec_i, :, :, :] = recordings["signal"][rec] * (
            W_RF_II_split_3D[rec_i, :, :, :] != 0.0
        )

    img = nib.nifti1.Nifti1Image(np.moveaxis(W_RF_II_split_3D, 0, -1), ROI.affine)
    nib.save(
        img,
        "Signal_RFII_r_"
        + str(recording_range[0])
        + "_"
        + str(recording_range[-1])
        + ".nii",
    )


def reslice_nifti_to_reference(
    input_nifti_path, reference_nifti_path, output_nifti_path=None
):
    """
    Reslices an input NIfTI image to the voxel space of a reference NIfTI image.

    Args:
        input_nifti_path (str): Path to the input NIfTI file.
        reference_nifti_path (str): Path to the reference NIfTI file.
        output_nifti_path (str): Path to save the resliced NIfTI file.
    Returns:
        NumPy array of shape ROI.number_of_voxels
    """

    try:
        input_img = nib.load(input_nifti_path)
        reference_img = nib.load(reference_nifti_path)
    except FileNotFoundError as e:
        print(f"Error: File not found: {e}")
        return

    input_data = input_img.get_fdata()
    reference_affine = reference_img.affine
    input_affine = input_img.affine
    reference_shape = reference_img.shape

    # Calculate the transformation matrix
    transform = np.linalg.inv(input_affine) @ reference_affine

    # Calculate the offset
    offset = transform[:3, 3]

    # Resample the input data to the reference voxel space
    resampled_data = affine_transform(
        input_data,
        transform[:3, :3],
        offset=offset,
        output_shape=reference_shape,
        order=1,
    )

    # Create a new NIfTI image with the resampled data and reference affine
    resliced_img = nib.Nifti1Image(resampled_data, reference_affine)

    # Save the resliced image
    if output_nifti_path:
        nib.save(resliced_img, output_nifti_path)

    return resampled_data


def export_seeded_stat_map(
    stat_maps_M, seed_3D_file, ROI, file2save, recording_type="all"
):
    """
    Seed the 4-D stat. map by a 3-D volume.

    Args:
        stat_maps_M: NumPy array of shape (M,M), 4-D statistical map.
        seed_3D: NumPy array of shape (X,Y,Z)
        ROI: a RegionOfInterest instance
        file2save: string, full path to export the map
        recording_type: string, optional
    """

    # first import and re-slice seed_3D to the M-space
    resliced_seed_3D_file = seed_3D_file[0:-4] + "_resliced2ROI.nii"
    seed_3D_resliced = reslice_nifti_to_reference(
        seed_3D_file, ROI.template_file, resliced_seed_3D_file
    )
    seed_3D_resliced_flat = np.reshape(
        seed_3D_resliced,
        ROI.number_of_voxels[0] * ROI.number_of_voxels[1] * ROI.number_of_voxels[2],
    )

    seeded_statmap_full_space = np.full(ROI.number_of_voxels.prod(), np.nan)
    seeded_statmap_full_space[ROI.vox_flat_above_N] = np.matmul(
        stat_maps_M.T, seed_3D_resliced_flat[ROI.vox_flat_above_N]
    )

    # define the output path
    directory, filename = os.path.split(file2save)
    base_name, extension = os.path.splitext(filename)
    new_filename = f"{recording_type}_{base_name}{extension}"
    new_full_path = os.path.join(directory, new_filename)

    img = nib.nifti1.Nifti1Image(
        np.reshape(seeded_statmap_full_space, ROI.number_of_voxels), ROI.affine
    )
    nib.save(img, new_full_path)


def export_RF_weigthed_stat_map(
    stat_maps_M, W_RF_iso, recordings, recording_range, ROI, recording_type="all"
):
    """
    Sample the 4-D stat. map by recording fields

    Args:
        stat_maps_M: NumPy array of shape (M,M), 4-D statistical map.
        W_RF_iso: NumPy array of shape (N,R,2) containing the recording fields across voxels, recordings and isolated channel parts
        recordings: pandas dataframe with R entries that describe recorded data
        recording_range: range, indices of recording fields to sample with
        ROI: a RegionOfInterest instance
        recording_type: string, optional
    """

    if recording_range is None:
        # export all recordings if no specific range is provided
        recording_range = range(W_RF_iso.shape[1])

    el_channels = {}

    for RF_inx in (
        recording_range
    ): 
        ID_hemi = recordings["ID"][RF_inx] + "_" + recordings["Hemi"][RF_inx]

        if ID_hemi not in el_channels:
            el_channels[ID_hemi] = []

        if len(recordings["channel"][RF_inx]) == 2:
            C1 = recordings["channel"][RF_inx][0]
            C2 = recordings["channel"][RF_inx][1]
        else:
            C1 = recordings["channel"][RF_inx][:2]
            C2 = recordings["channel"][RF_inx][2:]

        if C1 not in el_channels[ID_hemi]:
            # only export this contact recording field if wasn't before
            el_channels[ID_hemi].append(C1)
            RF = W_RF_iso[ROI.vox_flat_above_N, RF_inx, 0]

            stat_map_full_space_RF = np.full(ROI.number_of_voxels.prod(), np.nan)

            stat_map_full_space_RF[ROI.vox_flat_above_N] = np.matmul(stat_maps_M.T, RF)
            stat_map_full_4D_space_RF = np.reshape(
                stat_map_full_space_RF, ROI.number_of_voxels
            )

            img = nib.nifti1.Nifti1Image(stat_map_full_4D_space_RF, ROI.affine)
            nib.save(
                img,
                recording_type
                + "_stat_map_"
                + ID_hemi
                + "_contact_"
                + C1
                + "_referenced.nii",
            )

        if C2 not in el_channels[ID_hemi]:
            # only export this contact recording field if wasn't before
            el_channels[ID_hemi].append(C2)
            RF = W_RF_iso[ROI.vox_flat_above_N, RF_inx, 1]

            stat_map_full_space_RF = np.full(ROI.number_of_voxels.prod(), np.nan)

            stat_map_full_space_RF[ROI.vox_flat_above_N] = np.matmul(stat_maps_M.T, RF)
            stat_map_full_4D_space_RF = np.reshape(
                stat_map_full_space_RF, ROI.number_of_voxels
            )

            img = nib.nifti1.Nifti1Image(stat_map_full_4D_space_RF, ROI.affine)
            nib.save(
                img,
                recording_type
                + "_stat_map_"
                + ID_hemi
                + "_contact_"
                + C2
                + "_referenced.nii",
            )


def export_RF_referenced_stat_map(
    stat_maps_M, W_RF_iso, recordings, recording_range, ROI, recording_type="all"
):
    """
    Sample the 4-D stat. map by contact (isolated) recording fields and store
    all sampled maps in a single 4-D NIfTI (one volume per unique contact).

    Same functionality as export_RF_weigthed_stat_map(), but instead of one
    3-D file per contact, the maps are stacked along the 4th dimension.
    A CSV sidecar maps each volume index to its electrode/hemisphere and contact.

    Args:
        stat_maps_M: NumPy array of shape (M,M), 4-D statistical map.
        W_RF_iso: NumPy array of shape (N,R,2) containing the recording fields across voxels, recordings and isolated channel parts
        recordings: pandas dataframe with R entries that describe recorded data
        recording_range: range, indices of recording fields to sample with
        ROI: a RegionOfInterest instance
        recording_type: string, optional
    """

    tic = time.perf_counter()

    if recording_range is None:
        # export all recordings if no specific range is provided
        recording_range = range(W_RF_iso.shape[1])

    # collect unique contacts: (ID_hemi, contact, RF index, isolated part)
    el_channels = {}
    contacts = []
    for RF_inx in recording_range:
        ID_hemi = recordings["ID"][RF_inx] + "_" + recordings["Hemi"][RF_inx]
        el_channels.setdefault(ID_hemi, [])

        channel = recordings["channel"][RF_inx]
        if len(channel) == 2:
            C1, C2 = channel[0], channel[1]
        else:
            C1, C2 = channel[:2], channel[2:]

        for part, C in enumerate((C1, C2)):
            # only export this contact recording field if wasn't before
            if C not in el_channels[ID_hemi]:
                el_channels[ID_hemi].append(C)
                contacts.append((ID_hemi, C, RF_inx, part))

    if not contacts:
        return

    rf_inds = np.array([c[2] for c in contacts])
    parts = np.array([c[3] for c in contacts])

    # (N_above, K) matrix of contact recording fields
    RFs = W_RF_iso[ROI.vox_flat_above_N][:, rf_inds, parts]

    # sample all contacts at once: (N_above, K)
    sampled = np.matmul(stat_maps_M.T, RFs) / np.sum(RFs, axis=0)

    n_contacts = len(contacts)
    stat_map_full_space = np.full(
        (ROI.number_of_voxels.prod(), n_contacts), np.nan
    )
    stat_map_full_space[ROI.vox_flat_above_N, :] = sampled
    stat_map_full_4D_space = np.reshape(
        stat_map_full_space, (*ROI.number_of_voxels, n_contacts)
    )

    base_name = (
        recording_type
        + "_stat_map_contacts_referenced_r_"
        + str(recording_range[0])
        + "_"
        + str(recording_range[-1])
    )

    img = nib.nifti1.Nifti1Image(stat_map_full_4D_space, ROI.affine)
    nib.save(img, base_name + ".nii")

    # sidecar describing the 4th dimension
    pd.DataFrame(
        {
            "volume": np.arange(n_contacts),
            "ID_hemi": [c[0] for c in contacts],
            "contact": [c[1] for c in contacts],
            "recording_index": rf_inds,
            "isolated_part": parts,
        }
    ).to_csv(base_name + "_volumes.csv", index=False)

    toc = time.perf_counter()
    print(f"Exported referenced maps in {toc - tic:0.4f} seconds")


def RF_weigthed_avg_map(stat_maps_M, W_RF_iso, params, ROI):
    """
    Sample the 4-D stat. map with every iso recording field and sum them, normalizing for each voxel by np.sum(W_RF_iso[i,:])
    (we assume that voxels are 'equal' in the stat. map space)

    Args:
        stat_maps_M: NumPy array of shape (M,M), 4-D statistical map.
        W_RF_iso: NumPy array of shape (N,R,2) containing the recording fields across voxels, recordings and isolated channel parts
        params: dict, input parameters
        ROI: a RegionOfInterest instance
    """

    # make sure non NaN in the stat map

    # # we can just flatten W_RF_iso along axis=2
    # RFI_sampled_stat_maps = np.matmul(W_RF_iso[ROI.vox_flat_above_N,:,0].T,stat_maps_M)
    # RFII_sampled_stat_maps = np.matmul(W_RF_iso[ROI.vox_flat_above_N,:,1].T,stat_maps_M)
    # RFI_avg_map = np.sum(RFI_sampled_stat_maps,axis=0) / np.sum(W_RF_iso[ROI.vox_flat_above_N,:,0],axis=1)
    # RFII_avg_map = np.sum(RFII_sampled_stat_maps,axis=0) / np.sum(W_RF_iso[ROI.vox_flat_above_N,:,1],axis=1)
    # RF_avg_map = np.maximum(RFI_avg_map,RFII_avg_map)

    # GPU Handling
    use_gpu = params["processing"]["GPU_predictions"]
    if use_gpu:
        import cupy as xp

        stat_maps_M = cp.array(stat_maps_M)
        W_RF_iso = cp.array(W_RF_iso)
    else:
        import numpy as xp

    W_RF_iso_stacked = W_RF_iso.reshape(W_RF_iso.shape[0], -1)
    RF_sampled_stat_maps = xp.matmul(
        W_RF_iso_stacked[ROI.vox_flat_above_N, :].T, stat_maps_M.T
    )
    RF_avg_map = xp.sum(RF_sampled_stat_maps, axis=0) / xp.sum(
        W_RF_iso_stacked[ROI.vox_flat_above_N, :], axis=1
    )

    # export the avaraged map
    RF_avg_map_full_space = xp.full(ROI.number_of_voxels.prod(), xp.nan)
    RF_avg_map_full_space[ROI.vox_flat_above_N] = RF_avg_map
    RF_avg_map_full_3D_space = xp.reshape(RF_avg_map_full_space, ROI.number_of_voxels)

    if use_gpu:
        img = nib.nifti1.Nifti1Image(RF_avg_map_full_3D_space.get(), ROI.affine)
    else:
        img = nib.nifti1.Nifti1Image(RF_avg_map_full_3D_space, ROI.affine)
    nib.save(img, params["recording_type"] + "_RF_avg_stat_map.nii")


def channel_weigthed_avg_map(stat_maps_M, W_RF_split, params, ROI):
    """
    Sample the 4-D stat. map with each channel RFs and normalize by voxel-wise RF

    Args:
        stat_maps_M: NumPy array of shape (M,M), 4-D statistical map.
        W_RF_split: NumPy array of shape (N,R,2) containing the recording fields across voxels, recordings and channel parts
        params: dict, input parameters
        ROI: a RegionOfInterest instance
    """

    W_RFs_M = W_RF_split[ROI.vox_flat_above_N, :, :]

    # GPU Handling
    use_gpu = params["processing"]["GPU_predictions"]
    if use_gpu:
        import cupy as xp

        stat_maps_M = cp.array(stat_maps_M)
        W_RFs_M = cp.array(W_RFs_M)
        W_RF_split = cp.array(W_RF_split)
    else:
        import numpy as xp

    W_RFs_M_max = xp.maximum(W_RFs_M[:, :, 0], W_RFs_M[:, :, 1])

    # record_i = 1
    # stat_map_RFII = np.matmul(stat_maps_M.T, W_RFs_M[:, record_i, 1]) # contact referenced map
    # stat_map_RF = np.multiply(W_RFs_M[:, record_i,0],stat_map_RFII)

    stat_map_RFIIs = xp.matmul(stat_maps_M.T, W_RFs_M[:, :, 1])
    stat_map_RFs = W_RFs_M[:, :, 0] * stat_map_RFIIs
    stat_map_RF_norm = xp.sum(stat_map_RFs, axis=1) / xp.sum(W_RFs_M_max, axis=1)

    # export the avaraged map
    RF_avg_map_full_space = np.full(ROI.number_of_voxels.prod(), np.nan)
    if use_gpu:
        RF_avg_map_full_space[ROI.vox_flat_above_N] = stat_map_RF_norm.get()
    else:
        RF_avg_map_full_space[ROI.vox_flat_above_N] = stat_map_RF_norm
    RF_avg_map_full_3D_space = np.reshape(RF_avg_map_full_space, ROI.number_of_voxels)
    img = nib.nifti1.Nifti1Image(RF_avg_map_full_3D_space, ROI.affine)
    nib.save(img, params["recording_type"] + "_channel_avg_stat_map.nii")


def export_unit_averaged_stat_map(ROI, stat_maps_M, file2save):
    """
    Average the 4-D stat. map across the reference voxel dimension, without any weighting, and export to nifti.

    Args:
        ROI: a RegionOfInterest instance
        stat_maps_M: NumPy array of shape (M,M), 4-D statistical map.
        file2save: string, full path to export the map
    """

    stat_map_av = np.sum(stat_maps_M, axis=0) / stat_maps_M.shape[0]
    stat_map_av_full_space = np.full(ROI.number_of_voxels.prod(), np.nan)
    stat_map_av_full_space[ROI.vox_flat_above_N] = stat_map_av
    stat_map_av_full_space_4D = np.reshape(stat_map_av_full_space, ROI.number_of_voxels)

    img = nib.nifti1.Nifti1Image(stat_map_av_full_space_4D, ROI.affine)
    nib.save(img, file2save)


def convert_fields_to_RFs(reference_nifti_path, field_files):
    """
    Import fields (in MNI space), reslice them to ROI and contrast to get recording fields

    Args:
        reference_nifti_path (str): Path to the reference NIfTI file.
        field_files: list of strings, full paths to the field files

    Returns:
        W_RF_split: NumPy array of shape (N,1,2) containing the recording fields across voxels, recordings and channel parts
    """

    #

    if len(field_files) != 2:
        print("Two field files are expected")
        raise SystemExit()

    # load fields for both parts of the channel
    # unit_solution_I = nib.load(field_files[0])
    # unit_solution_II = nib.load(field_files[1])

    # reslice to ROI
    W_RF_mono_I = reslice_nifti_to_reference(field_files[0], reference_nifti_path)
    W_RF_mono_II = reslice_nifti_to_reference(field_files[1], reference_nifti_path)

    # contrast two recordings
    W_RF_split_I = np.abs(W_RF_mono_I.flatten()) - np.abs(W_RF_mono_II.flatten())
    W_RF_split_II = -1 * W_RF_split_I

    # negative values are meaningless
    W_RF_split_I[W_RF_split_I < 0.0] = 0.0
    W_RF_split_II[W_RF_split_II < 0.0] = 0.0

    W_RF_split = np.zeros((W_RF_split_I.shape[0], 1, 2), float)
    W_RF_split[:, 0, 0] = W_RF_split_I
    W_RF_split[:, 0, 1] = W_RF_split_II

    # simple normalization
    W_RF_split = W_RF_split / np.max(W_RF_split)

    # we could also try a sigmoid transform

    return W_RF_split


def load_stat_map_full_4D(stat_map_full_4D_file):
    """
    Load a full stat map (Nx x Ny x Nz x M) stored as ``.npz`` (key ``stat_map``).

    Legacy ``.npy`` files are still accepted.
    """
    data = np.load(stat_map_full_4D_file)
    if isinstance(data, np.lib.npyio.NpzFile):
        with data:
            return data["stat_map"]
    return data


def get_stat_map_M_M(stat_map_full_4D_file, analyzed_voxels_path):
    """
    Convert stat map to the truncated format (X-Y-Z-M) -> M-M(N)

    Args:
        stat_map_full_4D_file: str, full path to .npz with the Nx x Ny x Nz x M stat map
        analyzed_voxels_path: (str): Path to the binary NIfTI mask of the model's voxels .
    Returns:
        NumPy array of shape (M,M)
    """
    M_vox_img = nib.load(analyzed_voxels_path)
    M_vox_data = M_vox_img.get_fdata()

    vox_ind_M = np.where(M_vox_data.flatten())[0]
    stat_map_full_4D = np.nan_to_num(load_stat_map_full_4D(stat_map_full_4D_file))

    # convert to M x N
    stat_map_full_4D_reordered = np.moveaxis(stat_map_full_4D, -1, 0)
    print("Expected shape is M X Y Z, got ", stat_map_full_4D_reordered.shape)

    # # create its symmetric 4-D representation
    # source_map_full_flat = np.asarray(np.reshape(source_map_full,[stat_map_full_4D_reordered.shape[1]*stat_map_full_4D_reordered.shape[2]*stat_map_full_4D_reordered.shape[3]]))
    # is_zero = source_map_full_flat == 0
    # nonzero_rows = source_map_full_flat[:, None] * is_zero
    # source_map_full_flat_4D_sym = np.where(is_zero[:, None], source_map_full_flat, nonzero_rows)
    # print(source_map_full_flat_4D_sym[vox_ind_M].shape)
    # #stat_map_4D_M_N = source_map_full_flat_4D_sym[vox_ind_M]
    # #stat_map_4D_M_M = stat_map_4D_M_N[:,vox_ind_M]
    # # # print(stat_map_4D_M_M.shape)

    stat_map_4D_M_N = np.reshape(
        stat_map_full_4D_reordered,
        [
            stat_map_full_4D_reordered.shape[0],
            stat_map_full_4D_reordered.shape[1]
            * stat_map_full_4D_reordered.shape[2]
            * stat_map_full_4D_reordered.shape[3],
        ],
    )
    # stat_map_4D_M_N[source_map_full_flat_4D_sym[vox_ind_M]==0.0] = 0.0

    stat_map_4D_M_M = stat_map_4D_M_N[:, vox_ind_M]

    return stat_map_4D_M_M


def compute_scores_ext(stat_map_full_4D, W_RF_split_ext, vox_ind_M):
    """
    Compute model score for external recording fields

    Args:
        stat_map_full_4D: NumPy array of shape Nx x Ny x Nz x M
        W_RF_split_ext: NumPy array of shape (N, R, 2) containing external recording fields across voxels and channel parts
        vox_ind_M: NumPy array of shape (M, 1) or (M,) containing indices of filled voxels in the stat map
    Returns:
        NumPy array of shape (R,)
    """
    # Ensure vox_ind_M is a 1D array for proper indexing
    vox_ind_M = np.squeeze(vox_ind_M)

    # Sum over the filled voxels for each of the R components -> shape: (R,)
    W_RFI_sum_record = np.sum(W_RF_split_ext[vox_ind_M, :, 0], axis=0)
    W_RFII_sum_record = np.sum(W_RF_split_ext[vox_ind_M, :, 1], axis=0)

    # Convert to M x N (where N is total voxels: Nx * Ny * Nz)
    stat_map_full_4D_reordered = np.moveaxis(stat_map_full_4D, -1, 0)
    N_voxels = (
        stat_map_full_4D_reordered.shape[1]
        * stat_map_full_4D_reordered.shape[2]
        * stat_map_full_4D_reordered.shape[3]
    )
    stat_map_full_4D_M_N = np.reshape(
        stat_map_full_4D_reordered, [stat_map_full_4D_reordered.shape[0], N_voxels]
    )

    # M -> N space with R components:
    # stat_map_full_4D_M_N.T is (N, M), W_RF_split_ext[vox_ind_M, :, 1] is (M, R)
    # Result of matmul is (N, R), which is then normalized by W_RFII_sum_record of shape (R,)
    intermediate = (
        np.matmul(stat_map_full_4D_M_N.T, W_RF_split_ext[vox_ind_M, :, 1])
        / W_RFII_sum_record
    )

    # Compute column-wise dot product across voxels (axis 0) with W_RF_split_ext[:, :, 0] (shape: N, R)
    # and normalize by W_RFI_sum_record (shape: R,) -> final shape: (R,)
    score_hat = (
        np.sum(intermediate * W_RF_split_ext[:, :, 0], axis=0) / W_RFI_sum_record
    )

    # M -> M space equivalent (uncomment if needed for validation):
    # stat_map_full_4D_M_M = stat_map_full_4D_M_N[:, vox_ind_M]
    # intermediate_M = np.matmul(stat_map_full_4D_M_M.T, W_RF_split_ext[vox_ind_M, :, 1]) / W_RFII_sum_record
    # score_hat = np.sum(intermediate_M * W_RF_split_ext[vox_ind_M, :, 0], axis=0) / W_RFI_sum_record

    return score_hat


def compute_stim_score(stat_map_3D, E_field_file, E_thresh):
    """
    Computes Mean of Score for stim. E-field vs averaged stat. map.
    They are expected to be defined in the same voxel space

    Args:
        stat_map_3D: NumPy array of shape (ROI.number_of_voxels), 3-D (averaged) statistical map.
        E_field_file: string, full path to the averaged stat. map
        E_thresh: float, threshold for the E-field truncation and averaging

    Returns:
        float
    """

    E_field = nib.load(E_field_file)
    E_field_array = E_field.get_fdata()

    N_above_E_thresh = np.sum(E_field_array >= E_thresh)
    E_field_array[E_field_array < E_thresh] = 0

    score = np.sum(np.multiply(E_field_array, stat_map_3D)) / N_above_E_thresh

    return score


def compute_scores_gpu(ROI, stat_maps_M, RF_templates):
    """
    Computes scores using GPU parallel processing with CuPy.

    Args:
        ROI: a RegionOfInterest instance
        stat_maps_M: NumPy array of shape (M,M), 4-D statistical map.
        RF_templates: NumPy array of shape (M,M), recording weights for abstract "slided fields"

    Returns:
        cupy.ndarray: CuPy array of Scores.
    """

    import cupy as cp

    RF_templates = cp.array(RF_templates)
    stat_maps_M = cp.array(stat_maps_M)
    N = ROI.vox_flat_above_N.shape[0]
    Scores = cp.zeros((N, N), dtype=cp.float32)  # use float32 for gpu performance

    for vox_M in range(N):
        # scale each referenced map by the M-weight
        T_maps_weighted = (stat_maps_M.T * RF_templates[vox_M, :]).T / np.sum(
            RF_templates[vox_M, :]
        )

        # Vectorized computation for all vox_N
        numerators = cp.sum(
            cp.matmul(T_maps_weighted, RF_templates.T), axis=0
        )  # use matrix multiplication to do all vox_N at once.
        denominators = cp.sum(RF_templates, axis=1)

        Scores[vox_M, :] = numerators / denominators

    return Scores


def define_stat_map_peak_with_coverage(
    params, ROI, stat_maps_M, nonzero_channel_count, min_channels=12, find_peak=False
):
    """
    Average and smooth the 4-D stat map across voxels that have been mapped in at least X number of recordings (channels)
    Args:
        params: dict, input parameters
        ROI: a RegionOfInterest instance
        stat_maps_M: NumPy array of shape (M,M), 4-D statistical maps.
        nonzero_channel_count: NumPy array of shape Mx1, number of recordings (channels) at which the reference's voxel W_RF_split != 0.0
        find_peak: bool, optional, print out peak coordinates in the averaged and smoothed map
    """

    if params["processing"]["GPU_processing"]:
        stat_maps_M = stat_maps_M.get()

    # do not consider voxels that were mapped on in few channels
    print("Excluding", np.sum(nonzero_channel_count < min_channels), " voxels")
    stat_maps_M[nonzero_channel_count < min_channels, :] = 0.0

    # zero voxels masked out
    stat_maps_M_masked = stat_maps_M
    stat_maps_M_masked[stat_maps_M_masked == 0.0] = np.nan
    nan_mask = np.isnan(stat_maps_M_masked)
    all_nan_rows_mask = nan_mask.all(axis=1)

    # # we should not do nanmean on all nan rows
    avg_stat_map = np.zeros(stat_maps_M_masked.shape[0], float)
    avg_stat_map[~all_nan_rows_mask] = np.nanmean(
        stat_maps_M_masked[~all_nan_rows_mask], axis=1
    )
    # stat_maps_M = np.nan_to_num(stat_maps_M)

    # export the avaraged map
    avg_stat_map = np.nan_to_num(avg_stat_map)
    avg_stat_map_full_space = np.full(ROI.number_of_voxels.prod(), np.nan)
    avg_stat_map_full_space[ROI.vox_flat_above_N] = avg_stat_map
    avg_stat_map_full_3D_space = np.reshape(
        avg_stat_map_full_space, ROI.number_of_voxels
    )
    img = nib.nifti1.Nifti1Image(avg_stat_map_full_3D_space, ROI.affine)
    nib.save(img, params["recording_type"] + "_avg_stat_map.nii")

    ## kernel smoothing of the averaged map
    avg_stat_map_full_3D_space[avg_stat_map_full_3D_space == 0.0] = np.nan
    non_nan_mask = np.isfinite(avg_stat_map_full_3D_space)
    nnan_idx = np.nonzero(non_nan_mask)
    # nnan_idx = np.argwhere(~np.isnan(Score_map_full_3D_space))

    # # Laplace-based filter
    vox_radius = 2
    coords = np.arange(-vox_radius, vox_radius + 1)
    x, y, z = np.meshgrid(coords, coords, coords, indexing="ij")
    distances = np.sqrt(x**2 + y**2 + z**2) * ROI.resolution[0]
    distances[distances < INNER_R] = INNER_R
    kernel = compute_laplace_approx(distances)
    kernel[kernel > 1000.0] = 1000.0

    # # Uniform kernel
    # kernel = np.ones((3, 3, 3), dtype=np.float32)

    avg_stat_map_full_3D_space_filtered = apply_nan_ignoring_mean_filter(
        avg_stat_map_full_3D_space, kernel, ignore_nans=False
    )
    # Score_map_full_3D_space.flat[ROI.vox_flat_above_N] = Score_map_full_3D_space_filtered.flat[ROI.vox_flat_above_N]
    avg_stat_map_full_3D_space[nnan_idx] = avg_stat_map_full_3D_space_filtered[nnan_idx]

    img = nib.nifti1.Nifti1Image(avg_stat_map_full_3D_space, ROI.affine)
    nib.save(img, params["recording_type"] + "_avg_stat_map_kernel_smoothed.nii")


def define_stat_map_peak(params, ROI, stat_maps_M, find_peak=False):
    """
    Average and smooth (uniform kernel 3x3x3) the 4-D stat map
    Args:
        params: dict, input parameters
        ROI: a RegionOfInterest instance
        stat_maps_M: NumPy array of shape (M,M), 4-D statistical maps.
        find_peak: bool, optional, print out peak coordinates in the averaged and smoothed map
    """

    if params["processing"]["GPU_processing"]:
        stat_maps_M = stat_maps_M.get()

    # # zero voxels masked out
    # stat_maps_M_masked = stat_maps_M
    # stat_maps_M_masked[stat_maps_M_masked == 0.0] = np.nan
    # nan_mask = np.isnan(stat_maps_M_masked)
    # all_nan_rows_mask = nan_mask.all(axis=1)

    # # # we should not do nanmean on all nan rows
    # avg_stat_map = np.zeros(stat_maps_M_masked.shape[0],float)
    # avg_stat_map[~all_nan_rows_mask] = np.nanmean(stat_maps_M_masked[~all_nan_rows_mask],axis=1)
    # #stat_maps_M = np.nan_to_num(stat_maps_M)

    avg_stat_map = np.mean(stat_maps_M, axis=1)
    stat_maps_M_masked = stat_maps_M  # no masking

    # params['Nmap_thresholding']['weightThreshold'] = 0.1

    # Correction to avoid overinterpretation of averages on too few voxels
    # first, compute abstract W_RF_iso
    vox_radius = 10
    coords = np.arange(-vox_radius, vox_radius + 1)
    x, y, z = np.meshgrid(coords, coords, coords, indexing="ij")
    distances = np.sqrt(
        ROI.resolution[0] * (x**2)
        + ROI.resolution[1] * (y**2)
        + ROI.resolution[2] * (z**2)
    )
    distances[distances < INNER_R] = INNER_R
    kernel = compute_laplace_approx(distances)

    kernel[kernel > 1000.0] = 1000.0
    # kernel = kernel / np.max(kernel)
    thresh = 32.0  # 9 mm diameter

    # # check how many voxels would qualify for the W_RF_iso
    # RF_iso_voxels_above_threshold = np.sum(kernel >= params['Nmap_thresholding']['weightThreshold'])
    RF_iso_voxels_above_threshold = np.sum(kernel >= thresh)

    # print(RF_iso_voxels_above_threshold)
    # check how many voxels were in the stat map
    mask = ~np.isnan(stat_maps_M_masked)
    N_stat_voxels = mask.sum(axis=1)

    # small_stat_map_penalty = RF_iso_voxels_above_threshold / N_stat_voxels[~all_nan_rows_mask]
    # small_stat_map_penalty[small_stat_map_penalty < 1.0] = 1.0
    # avg_stat_map[~all_nan_rows_mask] = avg_stat_map[~all_nan_rows_mask] / small_stat_map_penalty

    # export the avaraged map
    avg_stat_map = np.nan_to_num(avg_stat_map)
    avg_stat_map_full_space = np.full(ROI.number_of_voxels.prod(), np.nan)
    avg_stat_map_full_space[ROI.vox_flat_above_N] = avg_stat_map
    avg_stat_map_full_3D_space = np.reshape(
        avg_stat_map_full_space, ROI.number_of_voxels
    )
    img = nib.nifti1.Nifti1Image(avg_stat_map_full_3D_space, ROI.affine)
    nib.save(img, params["recording_type"] + "_avg_stat_map.nii")

    ## kernel smoothing of the averaged map
    avg_stat_map_full_3D_space[avg_stat_map_full_3D_space == 0.0] = np.nan
    non_nan_mask = np.isfinite(avg_stat_map_full_3D_space)
    nnan_idx = np.nonzero(non_nan_mask)
    # nnan_idx = np.argwhere(~np.isnan(Score_map_full_3D_space))

    # # Laplace-based filter
    vox_radius = 2
    coords = np.arange(-vox_radius, vox_radius + 1)
    x, y, z = np.meshgrid(coords, coords, coords, indexing="ij")
    distances = np.sqrt(x**2 + y**2 + z**2) * ROI.resolution[0]
    distances[distances < INNER_R] = INNER_R
    kernel = compute_laplace_approx(distances)
    kernel[kernel > 1000.0] = 1000.0

    # # Uniform kernel
    # kernel = np.ones((3, 3, 3), dtype=np.float32)

    avg_stat_map_full_3D_space_filtered = apply_nan_ignoring_mean_filter(
        avg_stat_map_full_3D_space, kernel, ignore_nans=False
    )
    # Score_map_full_3D_space.flat[ROI.vox_flat_above_N] = Score_map_full_3D_space_filtered.flat[ROI.vox_flat_above_N]
    avg_stat_map_full_3D_space[nnan_idx] = avg_stat_map_full_3D_space_filtered[nnan_idx]

    img = nib.nifti1.Nifti1Image(avg_stat_map_full_3D_space, ROI.affine)
    nib.save(img, params["recording_type"] + "_avg_stat_map_kernel_smoothed.nii")

    if find_peak:
        ## identify peaks
        N_peaks = 10
        if (
            params["signal_params"]["signal_type"] == "HiP_signal"
            or params["signal_params"]["signal_type"] == "HiP_signal_003"
            or params["signal_params"]["signal_type"] == "HiP_signal_005"
        ):
            target = np.array([24.828, -37.249, -4.093])
        elif (
            params["signal_params"]["signal_type"] == "Amy_signal"
            or params["signal_params"]["signal_type"] == "Amy_mono_signal"
        ):
            target = np.array([25.1204, -4.0, -19.473])
        elif (
            params["signal_params"]["signal_type"] == "CMPf_signal"
            or params["signal_params"]["signal_type"] == "CMPf_mono_signal"
            or params["signal_params"]["signal_type"] == "CMPf_signal_003"
        ):
            target = np.array([8.43, -18.57, 1.14])
        elif params["signal_params"]["signal_type"] == "ANT_signal":
            target = np.array([10.54, -7.79, 10.58])
        elif params["signal_params"]["signal_type"] == "Caire":
            target = np.array([12.5575, -13.3805, -6.0563])
        else:
            target = np.array([10.54, -7.79, 10.58])

        ind_top_N = np.argsort(avg_stat_map)[-1 * N_peaks :][::-1]
        stat_maps_M = np.nan_to_num(stat_maps_M)

        for i_ind_max in range(len(ind_top_N)):
            i, j, k = np.unravel_index(
                ROI.vox_flat_above_N[ind_top_N[i_ind_max]], ROI.number_of_voxels
            )
            peak_coord = np.matmul(ROI.affine, np.array([i, j, k, 1]))

            print(peak_coord[:3])
            print(distance.euclidean(target, peak_coord[:3]))

            # stat_map_full_space_RFI = np.full(ROI.number_of_voxels.prod(),np.nan)

            # stat_map_full_space_RFI[ROI.vox_flat_above_N] = np.matmul(stat_maps_M.T,RF_templates[ind_top_N[i_ind_max],:])
            # stat_map_full_space_RFI[ROI.vox_flat_above_N[ind_top_N[i_ind_max]]] = np.nan  # just mark vox_M for orientation
            # stat_map_full_4D_space_RFI = np.reshape(T_map_full_space_RFI,ROI.number_of_voxels)

            # img = nib.nifti1.Nifti1Image(T_map_full_4D_space_RFI, ROI.affine)
            # nib.save(img, params['recording_type'] + '_stat_map_peak_'+str(i_ind_max)+'_weighted.nii')

            # RFI = np.full(ROI.number_of_voxels.prod(),np.nan)
            # RFI[ROI.vox_flat_above_N] = RF_templates[ind_top_N[i_ind_max],:]

            # img = nib.nifti1.Nifti1Image(np.reshape(RFI,ROI.number_of_voxels), ROI.affine)
            # nib.save(img, params['recording_type'] + '_' +str(i_ind_max)+'_RFI_peak.nii')

            # stat_map_full_space_RFI = np.full(ROI.number_of_voxels.prod(),np.nan)

            # stat_map_full_space_RFI[ROI.vox_flat_above_N] = stat_maps_M[ind_top_N[i_ind_max],:]
            # stat_map_full_space_RFI[ROI.vox_flat_above_N[ind_top_N[i_ind_max]]] = np.nan  # just mark vox_M for orientation
            # stat_map_full_4D_space_RFI = np.reshape(T_map_full_space_RFI,ROI.number_of_voxels)

            # img = nib.nifti1.Nifti1Image(T_map_full_4D_space_RFI, ROI.affine)
            # nib.save(img, params['recording_type'] + '_stat_map_peak_'+str(i_ind_max)+'.nii')


def define_stat_monomap_peak(params, ROI, stat_map):
    """
    Smooth (uniform kernel 3x3x3) the 3-D stat map

    Args:
        params: dict, input parameters
        ROI: a RegionOfInterest instance
        stat_map: NumPy array of shape (M,1), a 3-D statistical map.
    """

    if params["processing"]["GPU_processing"]:
        stat_map = stat_map.get()

    # export the stat map
    stat_map = np.nan_to_num(stat_map)
    stat_map_full_space = np.full(ROI.number_of_voxels.prod(), np.nan)

    stat_map_full_space[ROI.vox_flat_above_N] = stat_map
    stat_map_full_3D_space = np.reshape(stat_map_full_space, ROI.number_of_voxels)

    img = nib.nifti1.Nifti1Image(stat_map_full_3D_space, ROI.affine)
    nib.save(img, params["recording_type"] + "_stat_map.nii")

    ## kernel smoothing of the stat map

    stat_map_full_3D_space[stat_map_full_3D_space == 0.0] = np.nan
    non_nan_mask = np.isfinite(stat_map_full_3D_space)
    nnan_idx = np.nonzero(non_nan_mask)

    # # Laplace-based filter
    # vox_radius = 2
    # coords = np.arange(-vox_radius, vox_radius + 1)
    # x, y, z = np.meshgrid(coords, coords, coords, indexing='ij')
    # distances = np.sqrt(x**2 + y**2 + z**2) * ROI.resolution
    # distances[distances < INNER_R] = INNER_R
    # kernel = compute_laplace_approx(distances)

    # Uniform kernel
    kernel = np.ones((3, 3, 3), dtype=np.float32)
    stat_map_full_3D_space_filtered = apply_nan_ignoring_mean_filter(
        stat_map_full_3D_space, kernel
    )
    # Score_map_full_3D_space.flat[ROI.vox_flat_above_N] = Score_map_full_3D_space_filtered.flat[ROI.vox_flat_above_N]
    stat_map_full_3D_space[nnan_idx] = stat_map_full_3D_space_filtered[nnan_idx]

    img = nib.nifti1.Nifti1Image(stat_map_full_3D_space, ROI.affine)
    nib.save(img, params["recording_type"] + "_stat_map_kernel_smoothed.nii")


def compute_average_signal_and_estimate(recordings):
    """
    Compute average signal and its model estimate for each channel

    Args:
        recordings: pandas dataframe with recordings and their model-based estimation.
    Returns:
        dict: average signals
        dict: average signal estimates
    """

    channels = recordings["channel"].unique()
    average_signals = {}
    average_scores_hat = {}
    for i, channel in enumerate(channels):
        subset = recordings[recordings["channel"] == channel]
        average_signals[channel] = np.average(subset["signal"])
        average_scores_hat[channel] = np.average(subset["scores_hat"])

    # additionally, we should average segmented
    average_signal_segm_1st_level = (
        average_signals["1A1B"] + average_signals["1A1C"] + average_signals["1B1C"]
    ) / 3.0
    average_signal_segm_2nd_level = (
        average_signals["2A2B"] + average_signals["2A2C"] + average_signals["2B2C"]
    ) / 3.0
    average_signal_segm_interlevel = (
        average_signals["1A2A"] + average_signals["1B2B"] + average_signals["1C2C"]
    ) / 3.0

    average_score_hat_segm_1st_level = (
        average_scores_hat["1A1B"]
        + average_scores_hat["1A1C"]
        + average_scores_hat["1B1C"]
    ) / 3.0
    average_score_hat_segm_2nd_level = (
        average_scores_hat["2A2B"]
        + average_scores_hat["2A2C"]
        + average_scores_hat["2B2C"]
    ) / 3.0
    average_score_hat_segm_interlevel = (
        average_scores_hat["1A2A"]
        + average_scores_hat["1B2B"]
        + average_scores_hat["1C2C"]
    ) / 3.0

    average_signals["1A1B"], average_signals["1B1C"], average_signals["1A1C"] = (
        average_signal_segm_1st_level,
        average_signal_segm_1st_level,
        average_signal_segm_1st_level,
    )
    average_signals["2A2B"], average_signals["2B2C"], average_signals["2A2C"] = (
        average_signal_segm_2nd_level,
        average_signal_segm_2nd_level,
        average_signal_segm_2nd_level,
    )
    average_signals["1A2A"], average_signals["1B2B"], average_signals["1C2C"] = (
        average_signal_segm_interlevel,
        average_signal_segm_interlevel,
        average_signal_segm_interlevel,
    )

    (
        average_scores_hat["1A1B"],
        average_scores_hat["1B1C"],
        average_scores_hat["1A1C"],
    ) = (
        average_score_hat_segm_1st_level,
        average_score_hat_segm_1st_level,
        average_score_hat_segm_1st_level,
    )
    (
        average_scores_hat["2A2B"],
        average_scores_hat["2B2C"],
        average_scores_hat["2A2C"],
    ) = (
        average_score_hat_segm_2nd_level,
        average_score_hat_segm_2nd_level,
        average_score_hat_segm_2nd_level,
    )
    (
        average_scores_hat["1A2A"],
        average_scores_hat["1B2B"],
        average_scores_hat["1C2C"],
    ) = (
        average_score_hat_segm_interlevel,
        average_score_hat_segm_interlevel,
        average_score_hat_segm_interlevel,
    )

    return average_signals, average_scores_hat


def apply_nan_ignoring_mean_filter(input_array_3d, kernel, ignore_nans=True):
    """
    Applies a NaN-ignoring mean filter (kernel_size x kernel_size x kernel_size)
    to a 3-D numpy array.

    Missing values (NaNs) are ignored in the calculation of the local mean.
    The resulting array will have the same shape as the input array.

    Args:
        input_array_3d (np.ndarray): The 3-D numpy array with possible NaNs.
        kernel (np.ndarray): 3-D kernel function (e.g., 3 for 3x3x3).

    Returns:
        np.ndarray: The filtered 3-D array with the same shape as the input.
    """
    if input_array_3d.ndim != 3:
        raise ValueError("Input must be a 3-D NumPy array.")

    # 2. Prepare the data: Replace NaNs with 0 for the convolution sum
    map_zeros_filled = np.nan_to_num(input_array_3d, nan=0.0)

    # 3. Create the mask: Identify valid data points (non-NaN)
    valid_mask = (~np.isnan(input_array_3d)).astype(np.float32)

    # 4. Calculate Local Sum (Sum of non-NaN values in the kernel window)
    # mode='constant', cval=0 handles the array margins by treating external areas as 0.
    local_sum = convolve(map_zeros_filled, kernel, mode="constant", cval=0)

    # 5. Calculate Local Count (Count of non-NaN voxels in the kernel window)
    if ignore_nans:
        local_count = convolve(valid_mask, kernel, mode="constant", cval=0)
    else:
        local_count = kernel.flatten().shape[0]

    # 6. Calculate the Mean (Handle division by zero safely)
    # Replace 0 counts with 1 to avoid ZeroDivisionError during the division step.
    local_count_safe = np.where(local_count == 0, 1, local_count)

    # The result is the sum divided by the count
    filtered_map = local_sum / local_count_safe

    # 7. Restore NaNs: Where the count was originally 0 (no valid neighbors),
    # the result should be NaN.
    filtered_map[local_count == 0] = np.nan

    return filtered_map


def dice_coefficient(data1, data2) -> float:
    """
    Computes the Dice coefficient between two binary NIfTI masks.

    Returns:
        float: The calculated Dice coefficient.
    """

    # Ensure the data arrays are binary (0 or 1)
    data1 = np.where(data1 > 0, 1, 0)
    data2 = np.where(data2 > 0, 1, 0)

    # Pad the smaller array to match the larger one's shape.
    # This handles the case where one mask might be slightly truncated.
    s1 = np.array(data1.shape)
    s2 = np.array(data2.shape)
    max_shape = np.maximum(s1, s2)

    # Create zero-padded arrays of the maximum shape
    padded_data1 = np.zeros(max_shape)
    padded_data2 = np.zeros(max_shape)

    padded_data1[: s1[0], : s1[1], : s1[2]] = data1
    padded_data2[: s2[0], : s2[1], : s2[2]] = data2

    # Calculate the intersection and sum of the two masks
    # Intersection is where both masks have a value of 1
    intersection = np.sum(padded_data1 * padded_data2)
    # print(intersection)

    # The total number of voxels in both masks
    total_voxels = np.sum(padded_data1) + np.sum(padded_data2)
    # print(np.sum(padded_data1),np.sum(padded_data2))

    # Calculate the Dice coefficient
    if total_voxels == 0:
        return 1.0  # Or 0.0 depending on convention for empty masks, 1.0 is common

    dice = (2.0 * intersection) / total_voxels

    return dice


def create_unique_pairs(string_list):
    """
    Creates a list of unique pairs of strings from a given list of strings.

    Args:
        string_list: A list of strings.

    Returns:
        A list of lists, where each inner list is a unique pair of strings.
    """
    unique_pairs = []
    seen_pairs = set()

    for i in range(len(string_list)):
        for j in range(i + 1, len(string_list)):
            str1 = string_list[i]
            str2 = string_list[j]

            # To ensure uniqueness regardless of order, create a "canonical" representation
            # for the pair (e.g., sort the strings within the pair).
            pair_canonical = tuple(sorted((str1, str2)))

            if pair_canonical not in seen_pairs:
                unique_pairs.append([str1, str2])
                seen_pairs.add(pair_canonical)
    return unique_pairs


def generate_balanced_vector(N, X):
    """
    Generates a NumPy vector of size N with integers from 0 to X,
    ensuring each integer appears nearly the same number of times.
    Args:
        N (int): The desired size of the vector.
        X (int): The maximum integer value (the range is 0 to X).
    Returns:
        numpy.ndarray: The resulting balanced vector.
    """
    if N <= 0 or X < 0:
        raise ValueError("N must be positive and X must be non-negative.")
    # 1. Determine the number of unique integers (X + 1)
    num_unique = X + 1
    # 2. Create the core sequence using the modulo operator:
    # This generates a sequence 0, 1, ..., X, 0, 1, ..., X, ... up to size N.
    # The count of each number will differ by at most 1.
    vector = np.arange(N) % num_unique
    # 3. Shuffle the vector in-place to randomize the order
    np.random.shuffle(vector)
    return vector
