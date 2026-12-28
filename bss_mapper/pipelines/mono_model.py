"""Methods to build a simple "monopole" model."""

import time
import warnings

import nibabel as nib
import numpy as np

from bss_mapper.stats.parallel_tests import (
    benjamini_hochberg,
    normalize_rows_by_sum,
    weighted_one_sample_T_test_parallel,
    weighted_one_sample_T_test_vectorized,
)
from bss_mapper.utilities import (
    append_lead_result,
    lead_correlation_row,
    leads_to_score,
)

try:
    import cupy as cp

    _CUPY_AVAILABLE = True
except ImportError:
    # import numpy as xp
    _CUPY_AVAILABLE = False
    warnings.warn(
        "CuPy not found. Falling back to NumPy."
        "Install CuPy (e.g., pip install cupy-cudaXXX) for GPU acceleration."
    )


def compute_mono_stat_map(recordings, ROI, W_RF_mono, params):
    """
    Computes "monopolar" stat. map on a truncated space

    Args:
        recordings: pandas dataframe with R entries that describe recorded data.
        ROI: a RegionOfInterest instance
        W_RF_mono: NumPy array of shape (N,R) containing the recording fields across voxels, recordings and channel parts
        params: dict, input parameters

    Returns:
        A tuple containing:
            - NumPy array of shape (M), 3-D statistical maps.
            - NumPy array of shape (M,R), subset of max recording fields in the truncated space.
    """

    if params["processing"]["GPU_processing"]:
        xp = cp
        W_RF_mono_above_N = cp.array(W_RF_mono[ROI.vox_flat_above_N, :])
        truncated_space_stat_maps = cp.zeros(W_RF_mono_above_N.shape[0], float)
    else:
        xp = np
        W_RF_mono_above_N = W_RF_mono[ROI.vox_flat_above_N, :]
        truncated_space_stat_maps = np.zeros(W_RF_mono_above_N.shape[0], float)

    signal = xp.array(recordings["signal"])
    if params["stat_params"]["test_against"] == "Average":
        mu0 = np.mean(recordings["signal"])
    else:
        mu0 = 0.0

    tic = time.perf_counter()

    # only do tests on voxels with sufficiently high recordings fields
    if params["processing"]["GPU_processing"]:
        Nmap = cp.sum(
            W_RF_mono_above_N >= params["Nmap_thresholding"]["weightThreshold"], axis=1
        )
        W_RF_mono_above_N[
            params["Nmap_thresholding"]["NmapThreshold"] * W_RF_mono_above_N.shape[1]
            > Nmap,
            :,
        ] = 0.0
        nonempty = cp.nansum(W_RF_mono_above_N, axis=1) > 0
        nonemptyidx = cp.nonzero(nonempty)
    else:
        Nmap = np.sum(
            W_RF_mono_above_N >= params["Nmap_thresholding"]["weightThreshold"], axis=1
        )
        W_RF_mono_above_N[
            params["Nmap_thresholding"]["NmapThreshold"] * W_RF_mono_above_N.shape[1]
            > Nmap,
            :,
        ] = 0.0
        nonempty = np.nansum(W_RF_mono_above_N, axis=1) > 0
        nonemptyidx = np.nonzero(nonempty)

    idx_W_RF_qualified = nonemptyidx[0]
    signal_check = signal >= xp.max(signal) / 100.0
    masked_check = W_RF_mono_above_N[idx_W_RF_qualified, :] * signal_check
    signal_qualified = xp.any(masked_check, axis=1)
    signal_qualified = signal_qualified.astype(bool)

    valsin = W_RF_mono_above_N[idx_W_RF_qualified[signal_qualified], :]

    # valsin = W_RF_mono_above_N[nonempty,:]

    if params["stat_params"]["test_type"] == "T-test":
        mu0_vector = xp.ones(valsin.shape[0]) * mu0

    if valsin.size != 0:
        valsin = normalize_rows_by_sum(
            valsin, use_gpu=params["processing"]["GPU_processing"]
        )

        if params["stat_params"]["test_type"] == "T-test":
            if params["processing"]["GPU_processing"]:
                stats, p_values = weighted_one_sample_T_test_vectorized(
                    xp.array(recordings["signal"]), valsin, mu0_vector
                )
            else:
                stats, p_values = weighted_one_sample_T_test_parallel(
                    recordings["signal"], valsin, mu0
                )
        elif params["stat_params"]["test_type"] == "Correlation":
            spearman = params["stat_params"]["test_against"] == "Spearman"
            if params["processing"]["GPU_processing"]:
                from bss_mapper.stats.correlations_gpu import (
                    pearson_correlation_cupy,
                    spearman_correlation_cupy,
                )

                correlate = (
                    spearman_correlation_cupy if spearman else pearson_correlation_cupy
                )
                r_values, p_values = correlate(valsin, signal)
                stats = np.array(r_values.get())
                p_values = np.array(p_values.get())
            else:
                from bss_mapper.stats.correlations_cpu import (
                    pearson_correlation_cpu,
                    spearman_correlation_cpu,
                )

                correlate = (
                    spearman_correlation_cpu if spearman else pearson_correlation_cpu
                )
                stats, p_values = correlate(valsin, signal)
        else:
            print(params["stat_params"]["test_type"], "is currently not supported")
            raise SystemExit()

        # for stat_i in range(stats.shape[0]):
        #     if stats[stat_i] > 84.0:
        #         print(valsin[stat_i])
        #         print(recordings['signal'])
        #         print(mu0_vector[0])

        # check if any zero weight vectors slipped in
        # or only zero signals (could be the case for artificial "confined" sources)
        infinite_mask = np.isinf(stats)
        inf_indices = np.where(infinite_mask)
        if inf_indices[0].size != 0:
            signal_cpu = recordings["signal"].to_numpy()  # positional, not by label
            for inx in inf_indices[0]:
                row = valsin[inx, :]
                row = row.get() if params["processing"]["GPU_processing"] else row
                only_zero_weights = np.all(row == 0.0)

                if not only_zero_weights:
                    non_zero_weights_inx = np.nonzero(row)[0]
                    if np.var(signal_cpu[non_zero_weights_inx]) == 0.0:
                        stats[inx] = 0.0  # will be nanned
                else:
                    print("All zero weights, check the monopolar RFs")

        if (
            params["stat_params"]["stat. correction"] == "uncorrected"
            or params["stat_params"]["stat. correction"] == "FDR"
        ):
            # threshold the map based on statistical significance level
            if params["stat_params"]["stat. correction"] == "FDR":
                p_values = benjamini_hochberg(p_values)
            stats[p_values > params["stat_params"]["alpha"]] = 0.0
        elif isinstance(params["stat_params"]["stat. correction"], float):
            # threshold the map based on a specified value
            stats[
                (stats < params["stat_params"]["stat. correction"])
                & (stats > -1 * params["stat_params"]["stat. correction"])
            ] = 0.0
        elif params["stat_params"]["stat. correction"]:
            print("Unrecognized stat. correction")
            raise SystemExit

        # stats were computed for the signal-qualified subset of non-empty voxels
        truncated_space_stat_maps[idx_W_RF_qualified[signal_qualified]] = xp.asarray(
            stats, dtype=float
        )

    if params["processing"]["GPU_processing"]:
        stat_map_full_space = cp.full(ROI.number_of_voxels.prod(), cp.nan)
        stat_map_full_space[ROI.vox_flat_above_N] = truncated_space_stat_maps
        stat_map_full_3D_space = np.reshape(
            stat_map_full_space.get(),
            [ROI.number_of_voxels[0], ROI.number_of_voxels[1], ROI.number_of_voxels[2]],
        )
    else:
        stat_map_full_space = np.full([ROI.number_of_voxels.prod()], np.nan)
        stat_map_full_space[ROI.vox_flat_above_N] = truncated_space_stat_maps
        stat_map_full_3D_space = np.reshape(
            stat_map_full_space,
            [ROI.number_of_voxels[0], ROI.number_of_voxels[1], ROI.number_of_voxels[2]],
        )

    img = nib.nifti1.Nifti1Image(stat_map_full_3D_space, ROI.affine)
    nib.save(
        img,
        params["recording_type"]
        + "_"
        + params["stat_params"]["test_type"]
        + "_mono_map.nii",
    )

    return truncated_space_stat_maps


def compute_scores_mono(
    params,
    recordings,
    ROI,
    stat_map_M,
    W_RF_mono,
    lead_results,
    test_pts=None,
    fold_inx=-1,
    LOPO=False,
    test_records=None,
):
    """
    Based on the stat. maps, compute scores for (out-fold) recordings.
    Also, for each lead compute correlations of scores and actual signals

    Args:
        params: dict, input parameters
        recordings: pandas dataframe with R entries that describe recorded data.
        ROI: a RegionOfInterest instance
        stat_map_M: NumPy array of shape (M,M), 4-D statistical map.
        W_RF_mono: NumPy array of shape (N,R) containing the recording fields across voxels and recordings
        lead_results: pandas dataframe to store per lead results
        test_pts: list, optional, IDs in the out-fold
        fold_inx: int, optional, index for the left-out fold
        LOPO (bool, optional): If True, use patient-based parcellation of folds
        test_records (array, optional): recording indices to score (LORO); if given,
            only these are scored and no per-lead correlation is computed

    Returns:
        lead_results: pandas dataframe with per lead results
        recordings: pandas dataframe with R entries that describe recorded data with estimated scores
        lost_records: int, number of recordings where score estimation was skipped

    """

    W_RF_mono_above_N = W_RF_mono[ROI.vox_flat_above_N, :]
    W_RF_sum_record = np.sum(W_RF_mono, axis=0)

    if params["processing"]["GPU_predictions"]:
        import cupy as cp

        if not params["processing"]["GPU_processing"]:
            # load the T-maps on the GPU
            stat_map_M = cp.array(stat_map_M)
            W_RF_sum_record = cp.array(W_RF_sum_record)

        W_RF_mono_above_N = cp.array(W_RF_mono_above_N)
        stat_map_M = cp.nan_to_num(stat_map_M, 0.0)
    else:
        stat_map_M = np.nan_to_num(stat_map_M, 0.0)

    lost_records = 0

    tic = time.perf_counter()
    lead_rows = []
    corr_type = params["stat_params"]["corr_type_per_lead"]
    for pt_entry, correlate in leads_to_score(
        recordings, test_pts, fold_inx, LOPO, test_records
    ):
        # initialize local metrics
        scores_lead = []
        scores_hat_lead = []

        for record_i in range(pt_entry.shape[0]):
            # compute coverage (N-map peak)

            ## sum of scores
            if params["processing"]["GPU_predictions"]:
                score_hat = (
                    cp.matmul(
                        stat_map_M.T, W_RF_mono_above_N[:, pt_entry.index[record_i]]
                    )
                    / W_RF_sum_record[pt_entry.index[record_i]]
                )
                scores_hat_lead.append(cp.float32(score_hat.get()))
                recordings.loc[pt_entry.index[record_i], "scores_hat"] = cp.float32(
                    score_hat.get()
                )
            else:
                score_hat = (
                    np.matmul(
                        stat_map_M.T, W_RF_mono_above_N[:, pt_entry.index[record_i]]
                    )
                    / W_RF_sum_record[pt_entry.index[record_i]]
                )
                scores_hat_lead.append(score_hat)
                recordings.loc[pt_entry.index[record_i], "scores_hat"] = score_hat

            recordings.loc[pt_entry.index[record_i], "fold"] = fold_inx
            scores_lead.append(recordings["signal"][pt_entry.index[record_i]])

        # lead-wise correlation (not for LORO: one recording per fold)
        if correlate:
            lead_rows.append(
                lead_correlation_row(pt_entry, scores_hat_lead, scores_lead, corr_type)
            )

    if lead_rows:
        lead_results = append_lead_result(lead_results, lead_rows)

    toc = time.perf_counter()
    # print(f"Scores computed in {toc - tic:0.4f} seconds")

    return lead_results, recordings, lost_records
