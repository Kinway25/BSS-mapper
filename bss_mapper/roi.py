"""Region of interest (ROI) construction for bipolar LFP mapping."""

import nibabel as nib
import numpy as np
import pandas as pd

RINGS = ["12", "13", "02", "03", "23", "01"]
INTERLEVEL_SEGMENTS = ["1A2A", "1B2B", "1C2C"]
WITHIN_SEGMENTS = [["1A1B", "1B1C", "1A1C"], ["2A2B", "2B2C", "2A2C"]]
WITHIN_SEGMENTS_ALL = ["1A1B", "1B1C", "1A1C", "2A2B", "2B2C", "2A2C"]


class RegionOfInterest:
    """Class to define region of interest

    Parameters
    ----------
    ROI_center: NumPy array of shape (3, 1)
        3-D coordinate of the center
    dimensions: NumPy array of shape (3, 1)
        Lengths of ROI edges (in mm)
    resolution: float
        voxel size (in mm)

    """

    # def __init__(self,params):
    #    # not needed anymore

    def create_ROI(self, params):
        """
        Create region of interest for the analysis.

        params
        ----------
        ROI_center: NumPy array of shape (3, 1)
            3-D coordinate of the center
        dimensions: NumPy array of shape (3, 1)
            Lengths of ROI edges (in mm)
        resolution: float
            voxel size (in mm)

        Adds the following attributes:
            - ROI_vox_coords: NumPy array of shape (N, 3) containing ROI voxel coordinates in the world space.
            - ROI_affine: NumPy array of shape (4,4) containing the affine matrix.
            - number_of_voxels: NumPy array of shape (3,1) containing number of voxels along each edge
        """

        self.center = np.array(params["ROI_center"])
        self.dimensions = np.array(params["dimensions"])
        self.resolution = [
            params["resolution"],
            params["resolution"],
            params["resolution"],
        ]

        ROI_start = self.center - self.dimensions * 0.5
        self.affine = self.resolution[0] * np.eye(4)
        self.affine[0:3, 3] = ROI_start
        self.affine[3, 3] = 1.0
        number_of_voxels = self.dimensions / self.resolution[0]
        self.number_of_voxels = number_of_voxels.astype(int)

        # Create meshgrid of voxel indices
        x, y, z = np.meshgrid(
            np.arange(self.number_of_voxels[0]),
            np.arange(self.number_of_voxels[1]),
            np.arange(self.number_of_voxels[2]),
            indexing="ij",
        )

        # Convert voxel indices to homogeneous coordinates
        voxel_coords_hom = np.stack(
            [x.flatten(), y.flatten(), z.flatten(), np.ones(x.size)], axis=1
        )

        # Apply affine transformation
        ROI_vox_coords = np.matmul(self.affine, voxel_coords_hom.T).T
        self.vox_coords = ROI_vox_coords[:, 0:3]

    def import_ROI(self, template_nii):
        """
        Import region of interest for the analysis.

        Args:
            template_nii: str, full path to nifti which voxel space defined the ROI

        Adds the following attributes:
            - ROI_vox_coords: NumPy array of shape (N, 3) containing ROI voxel coordinates in the world space.
            - ROI_affine: NumPy array of shape (4,4) containing the affine matrix.
            - number_of_voxels: NumPy array of shape (3,1) containing number of voxels along each edge
        """

        template = nib.load(template_nii)

        self.affine = template.affine
        self.resolution = template.header.get_zooms()[0:3]

        number_of_voxels = np.array(template.header.get_data_shape()[0:3])
        self.number_of_voxels = number_of_voxels.astype(int)

        # Create meshgrid of voxel indices
        x, y, z = np.meshgrid(
            np.arange(self.number_of_voxels[0]),
            np.arange(self.number_of_voxels[1]),
            np.arange(self.number_of_voxels[2]),
            indexing="ij",
        )

        # Convert voxel indices to homogeneous coordinates
        voxel_coords_hom = np.stack(
            [x.flatten(), y.flatten(), z.flatten(), np.ones(x.size)], axis=1
        )

        # Apply affine transformation
        ROI_vox_coords = np.matmul(self.affine, voxel_coords_hom.T).T
        self.vox_coords = ROI_vox_coords[:, 0:3]

    def truncate_ROI(self, W_RF, NmapThreshold, weightThreshold, recording_type="all"):
        """
        Truncate ROI based on the N-map

        Args:
            W_RF: NumPy array of shape (N,R) containing max recording fields across voxels, recordings and channel parts
            NmapThreshold: float, voxelwise percent of recordings with the field above weightThreshold
            weightThreshold: float, minimal value of the recording field in the voxel to be considered
            recording_type, str, optional

        """

        # #N_value = int(W_RF.shape[1] * NmapThreshold)
        # N_value = 1  # exposure to at least one large field
        # qlf_entries = np.argwhere(W_RF > weightThreshold)
        # unique_values, counts = np.unique(qlf_entries[:,0], return_counts=True)
        # self.vox_flat_above_N = unique_values[counts >= N_value]
        # #vox_above_N = np.unravel_index(vox_flat_above_N, number_of_voxels)

        # do this filtering for unique iso recordings
        def _mask_duplicates(arr, tol=1e-6):
            # Get indices that would sort each row
            idx = np.argsort(arr, axis=1)
            # Create a sorted version of the array
            sorted_arr = np.take_along_axis(arr, idx, axis=1)

            # Find differences between adjacent elements in sorted rows
            # A difference <= tolerance indicates a duplicate
            diffs = np.diff(sorted_arr, axis=1)
            is_duplicate = np.zeros_like(sorted_arr, dtype=bool)
            is_duplicate[:, 1:] = np.abs(diffs) <= tol

            # We need to map these duplicate markers back to the original order
            # Create an 'inverse' index to unsort the mask
            inv_idx = np.argsort(idx, axis=1)
            final_mask = np.take_along_axis(is_duplicate, inv_idx, axis=1)

            # Set duplicates to 0.0
            result = arr.copy()
            result[final_mask] = 0.0
            return result

        N_value = 2  # at least two contacts record from the voxel
        W_RF_unique_only = _mask_duplicates(W_RF)
        qlf_entries = np.argwhere(W_RF_unique_only > weightThreshold)
        unique_values, counts = np.unique(qlf_entries[:, 0], return_counts=True)
        self.vox_flat_above_N = unique_values[counts >= N_value]

        print("Analyzed voxels: ", self.vox_flat_above_N.shape[0])

        # show which voxels are actually being processed
        analyzed_full_space_above_N = np.zeros(W_RF.shape[0])
        # analyzed_full_space_above_N[:] = np.nan
        analyzed_full_space_above_N[self.vox_flat_above_N] = 1.0
        analyzed_3D_above_N = np.reshape(
            analyzed_full_space_above_N, self.number_of_voxels
        )
        img = nib.nifti1.Nifti1Image(analyzed_3D_above_N, self.affine)
        nib.save(
            img,
            recording_type
            + "_analyzed_space_"
            + str(weightThreshold)
            + "_"
            + str(NmapThreshold)
            + ".nii",
        )
        self.template_file = (
            recording_type
            + "_analyzed_space_"
            + str(weightThreshold)
            + "_"
            + str(NmapThreshold)
            + ".nii"
        )


def assume_ROI_params(recordings, margin=10.0):
    """
    Compute the center and extent of ROI based on the channel coordinates

    Args:
        recordings: pandas dataframe with R entries that describe recorded data with estimated scores
        margin: float, additional offset in mm from the extreme channel coordinates
    Returns:
        dict
    """

    x_min = np.min(np.concatenate((recordings.C1_X.values, recordings.C2_X.values)))
    x_max = np.max(np.concatenate((recordings.C1_X.values, recordings.C2_X.values)))
    y_min = np.min(np.concatenate((recordings.C1_Y.values, recordings.C2_Y.values)))
    y_max = np.max(np.concatenate((recordings.C1_Y.values, recordings.C2_Y.values)))
    z_min = np.min(np.concatenate((recordings.C1_Z.values, recordings.C2_Z.values)))
    z_max = np.max(np.concatenate((recordings.C1_Z.values, recordings.C2_Z.values)))

    params_ROI = {}
    params_ROI["ROI_center"] = [
        (x_min + x_max) / 2,
        (y_min + y_max) / 2,
        (z_min + z_max) / 2,
    ]
    params_ROI["dimensions"] = [
        (-x_min + x_max) + margin * 2,
        (-y_min + y_max) + margin * 2,
        (-z_min + z_max) + margin * 2,
    ]

    return params_ROI


def compute_averaged_channels(recordings):
    """
    Compute an average electrode trajectory for the recorded electrodes

    Args:
        recordings: pandas dataframe with R entries that describe recorded data with estimated scores
    Returns:
        dict
    """

    # compute center of ROI based on 1-2 or averaged interlevel segments or averaged averaged within level segments
    ROI_centers = np.zeros(3, float)
    N_centers = 0

    hemi_ids = recordings["hemi_ID"].unique()
    traj_vector = np.zeros((hemi_ids.shape[0], 3), float)

    for counter, hemi_id in enumerate(hemi_ids):
        subset = recordings[recordings["hemi_ID"] == hemi_id]

        # first check 1-2
        channel_subset = subset[subset["channel"] == "12"]
        if not channel_subset.empty:
            ROI_centers = ROI_centers + np.array(
                [
                    channel_subset["MidPoint_X"].values[0],
                    channel_subset["MidPoint_Y"].values[0],
                    channel_subset["MidPoint_Z"].values[0],
                ]
            )

            x_vec = channel_subset["C2_X"].values[0] - channel_subset["C1_X"].values[0]
            y_vec = channel_subset["C2_Y"].values[0] - channel_subset["C1_Y"].values[0]
            z_vec = channel_subset["C2_Z"].values[0] - channel_subset["C1_Z"].values[0]
            traj_vector[counter, :] = np.array([x_vec, y_vec, z_vec]) / np.linalg.norm(
                np.array([x_vec, y_vec, z_vec])
            )

            N_centers += 1
        else:
            # check interlevel segments
            channel_subset = subset[subset["channel"].isin(INTERLEVEL_SEGMENTS)]
            if channel_subset.shape[0] == 3:
                ROI_centers = ROI_centers + np.array(
                    [
                        np.sum(channel_subset["MidPoint_X"]) / 3,
                        np.sum(channel_subset["MidPoint_Y"]) / 3,
                        np.sum(channel_subset["MidPoint_Z"]) / 3,
                    ]
                )

                x_vec = (
                    channel_subset["C2_X"].values[0] - channel_subset["C1_X"].values[0]
                )
                y_vec = (
                    channel_subset["C2_Y"].values[0] - channel_subset["C1_Y"].values[0]
                )
                z_vec = (
                    channel_subset["C2_Z"].values[0] - channel_subset["C1_Z"].values[0]
                )
                traj_vector[counter, :] = np.array(
                    [x_vec, y_vec, z_vec]
                ) / np.linalg.norm(np.array([x_vec, y_vec, z_vec]))

                N_centers += 1
            else:
                traj_vector[counter, :] = np.array([np.nan, np.nan, np.nan])

                # check WithinLevel segments
                channel_subset = subset[subset["channel"].isin(WITHIN_SEGMENTS_ALL)]
                if channel_subset.shape[0] == 6:
                    ROI_centers = ROI_centers + np.array(
                        [
                            np.sum(channel_subset["MidPoint_X"]) / 6,
                            np.sum(channel_subset["MidPoint_Y"]) / 6,
                            np.sum(channel_subset["MidPoint_Z"]) / 6,
                        ]
                    )
                    N_centers += 1
                else:
                    print(
                        "Can't find any channel for ",
                        channel_subset["ID"],
                        channel_subset["Hemi"],
                    )

    ROI_center = ROI_centers / N_centers

    av_traj = np.nanmean(traj_vector, axis=0)
    av_traj_norm = av_traj / np.linalg.norm(av_traj)

    # derive average location of
    average_electrode_channels = {
        "12": ROI_center,  # it is also AcrossLevelsSegments
        "03": ROI_center,
        "13": ROI_center
        + av_traj_norm * 1.0,  # it is also WithinLevelSegment 2nd level
        "02": ROI_center
        - av_traj_norm * 1.0,  # it is also WithinLevelSegment 1st level
        "23": ROI_center + av_traj_norm * 2.0,
        "01": ROI_center - av_traj_norm * 2.0,
    }

    return average_electrode_channels


def compute_third_level_distance(sweetspot_coords, lead_recordings):
    """
    Based on channel center coordinates, compute 3rd level distance to a sweetspot'

    Args:
        sweetspot_coords: NumPy array (3,1)
        lead_recordings: pandas dataframe with recording entries of one electrode
    Returns:
        float
    """

    # first try to compute with from 1-3
    channel_subset = lead_recordings[lead_recordings["channel"] == "13"]
    if not channel_subset.empty:
        dist = np.sqrt(
            (channel_subset["MidPoint_X"].values[0] - sweetspot_coords[0]) ** 2
            + (channel_subset["MidPoint_Y"].values[0] - sweetspot_coords[1]) ** 2
            + (channel_subset["MidPoint_Z"].values[0] - sweetspot_coords[2]) ** 2
        )
    else:
        # use intralevel segments
        channel_subset = lead_recordings[
            lead_recordings["channel"].isin(["2A2B", "2B2C", "2A2C"])
        ]
        if not channel_subset.empty:
            channel_X = np.sum(channel_subset["MidPoint_X"]) / 3
            channel_Y = np.sum(channel_subset["MidPoint_Y"]) / 3
            channel_Z = np.sum(channel_subset["MidPoint_Z"]) / 3

            dist = np.sqrt(
                (channel_X - sweetspot_coords[0]) ** 2
                + (channel_Y - sweetspot_coords[1]) ** 2
                + (channel_Z - sweetspot_coords[2]) ** 2
            )
        else:
            print(
                "Neither ring nor intralevel segment channels found for ",
                lead_recordings.loc[0, "ID"],
            )
            raise SystemError

    return dist


def compute_average_distance_to_averaged_channels(
    average_electrode_channels, lead_recordings
):
    """
    Based on channel center coordinates, compute electrode's distance to the average electrode trajectory'

    Args:
        average_electrode_channels: dict, channel center coordinates for the average electrode trajectory
        lead_recordings: pandas dataframe with recording entries of one electrode
    Returns:
        float
    """

    total_el_channel_dist = 0
    computed_dist = 0

    # compute distances between each ring channel
    for ring_channel in RINGS:
        channel_subset = lead_recordings[lead_recordings["channel"] == ring_channel]

        if not channel_subset.empty:
            total_el_channel_dist = total_el_channel_dist + np.sqrt(
                (
                    channel_subset["MidPoint_X"].values[0]
                    - average_electrode_channels[ring_channel][0]
                )
                ** 2
                + (
                    channel_subset["MidPoint_Y"].values[0]
                    - average_electrode_channels[ring_channel][1]
                )
                ** 2
                + (
                    channel_subset["MidPoint_Z"].values[0]
                    - average_electrode_channels[ring_channel][2]
                )
                ** 2
            )

            computed_dist += 1

    # averaged midpoints of segments
    channel_subset = lead_recordings[
        lead_recordings["channel"].isin(INTERLEVEL_SEGMENTS)
    ]

    if channel_subset.shape[0] == 3:
        # all three channels found, averaging
        channel_X = np.sum(channel_subset["MidPoint_X"]) / 3
        channel_Y = np.sum(channel_subset["MidPoint_Y"]) / 3
        channel_Z = np.sum(channel_subset["MidPoint_Z"]) / 3

        total_el_channel_dist = total_el_channel_dist + np.sqrt(
            (channel_X - average_electrode_channels["12"][0]) ** 2
            + (channel_Y - average_electrode_channels["12"][1]) ** 2
            + (channel_Z - average_electrode_channels["12"][2]) ** 2
        )

        computed_dist += 1

    # within segments, check both levels separately
    for level in range(2):
        channel_subset = lead_recordings[
            lead_recordings["channel"].isin(WITHIN_SEGMENTS[level])
        ]

        if channel_subset.shape[0] == 3:
            # all three channels found, averaging
            channel_X = np.sum(channel_subset["MidPoint_X"]) / 3
            channel_Y = np.sum(channel_subset["MidPoint_Y"]) / 3
            channel_Z = np.sum(channel_subset["MidPoint_Z"]) / 3

            if level == 0:
                actual_level = "02"
            else:
                actual_level = "13"

            total_el_channel_dist = total_el_channel_dist + np.sqrt(
                (channel_X - average_electrode_channels[actual_level][0]) ** 2
                + (channel_Y - average_electrode_channels[actual_level][1]) ** 2
                + (channel_Z - average_electrode_channels[actual_level][2]) ** 2
            )

            computed_dist += 1

    return total_el_channel_dist / computed_dist


def compute_interelectrode_distances(
    recordings, RINGS, INTERLEVEL_SEGMENTS, WITHIN_SEGMENTS
):
    """
    Compute distances between all electrode pairs based on channel coordinates
    and return a DataFrame of cross-distances alongside the summary statistics.

    Args:
        recordings: pandas dataframe with recording entries of electrodes
        RINGS: global variable list of ring channels
        INTERLEVEL_SEGMENTS: global variable list of interlevel channels
        WITHIN_SEGMENTS: global variable list of lists for within segment channels
    Returns:
        pd.DataFrame: Matrix of distances with hemi_ID as rows and columns
        float: mean distance
        float: median distance
    """

    # Extract unique hemi_IDs to establish rows and columns
    hemi_ids = recordings["hemi_ID"].unique()

    # Initialize the target DataFrame filled with zeros/NaNs
    interelectrode_distances = pd.DataFrame(0.0, index=hemi_ids, columns=hemi_ids)

    av_distances = []

    # Iterate over unique unique pairs to avoid redundant lookups and subsetting
    for counter, hemi_id in enumerate(hemi_ids):
        subset = recordings[recordings["hemi_ID"] == hemi_id]

        # We start inner loop from 'counter' to build a symmetric matrix and save time
        for hemi_id_inner in hemi_ids[counter:]:
            # Distance to itself is 0.0 (already initialized to 0.0)
            if hemi_id == hemi_id_inner:
                continue

            subset_2 = recordings[recordings["hemi_ID"] == hemi_id_inner]

            total_el_channel_dist = 0
            computed_dist = 0

            rings_computed = False
            interlevel_segm_computed = False

            # --- 1. Compute distances between each ring channel ---
            for ring_channel in RINGS:
                channel_subset = subset[subset["channel"] == ring_channel]
                channel_subset_2 = subset_2[subset_2["channel"] == ring_channel]

                if (not channel_subset.empty) and (not channel_subset_2.empty):
                    total_el_channel_dist += np.sqrt(
                        (
                            channel_subset["MidPoint_X"].values[0]
                            - channel_subset_2["MidPoint_X"].values[0]
                        )
                        ** 2
                        + (
                            channel_subset["MidPoint_Y"].values[0]
                            - channel_subset_2["MidPoint_Y"].values[0]
                        )
                        ** 2
                        + (
                            channel_subset["MidPoint_Z"].values[0]
                            - channel_subset_2["MidPoint_Z"].values[0]
                        )
                        ** 2
                    )
                    computed_dist += 1

                    rings_computed = True

            if not rings_computed:
                # do not match segments (bias issue)

                # --- 2. Averaged midpoints of segments (Interlevel) ---
                channel_subset = subset[subset["channel"].isin(INTERLEVEL_SEGMENTS)]
                channel_subset_2 = subset_2[
                    subset_2["channel"].isin(INTERLEVEL_SEGMENTS)
                ]
                if channel_subset.shape[0] == 3 and channel_subset_2.shape[0] == 3:
                    channel_X = np.sum(channel_subset["MidPoint_X"]) / 3
                    channel_Y = np.sum(channel_subset["MidPoint_Y"]) / 3
                    channel_Z = np.sum(channel_subset["MidPoint_Z"]) / 3

                    channel_matched_X = np.sum(channel_subset_2["MidPoint_X"]) / 3
                    channel_matched_Y = np.sum(channel_subset_2["MidPoint_Y"]) / 3
                    channel_matched_Z = np.sum(channel_subset_2["MidPoint_Z"]) / 3

                    total_el_channel_dist += np.sqrt(
                        (channel_X - channel_matched_X) ** 2
                        + (channel_Y - channel_matched_Y) ** 2
                        + (channel_Z - channel_matched_Z) ** 2
                    )
                    computed_dist += 1

                    interlevel_segm_computed = True

                if not interlevel_segm_computed:
                    # --- 3. Within segments, check both levels separately ---
                    for level in range(2):
                        channel_subset = subset[
                            subset["channel"].isin(WITHIN_SEGMENTS[level])
                        ]
                        channel_subset_2 = subset_2[
                            subset_2["channel"].isin(WITHIN_SEGMENTS[level])
                        ]

                        if (
                            channel_subset.shape[0] == 3
                            and channel_subset_2.shape[0] == 3
                        ):
                            channel_X = np.sum(channel_subset["MidPoint_X"]) / 3
                            channel_Y = np.sum(channel_subset["MidPoint_Y"]) / 3
                            channel_Z = np.sum(channel_subset["MidPoint_Z"]) / 3

                            channel_matched_X = (
                                np.sum(channel_subset_2["MidPoint_X"]) / 3
                            )
                            channel_matched_Y = (
                                np.sum(channel_subset_2["MidPoint_Y"]) / 3
                            )
                            channel_matched_Z = (
                                np.sum(channel_subset_2["MidPoint_Z"]) / 3
                            )

                            total_el_channel_dist += np.sqrt(
                                (channel_X - channel_matched_X) ** 2
                                + (channel_Y - channel_matched_Y) ** 2
                                + (channel_Z - channel_matched_Z) ** 2
                            )
                            computed_dist += 1

            # --- 4. Calculate Final Distance and Assign Symmetrically ---
            if computed_dist != 0:
                interelectrode_dist = total_el_channel_dist / computed_dist
                av_distances.append(interelectrode_dist)
            else:
                interelectrode_dist = np.nan

            # Save into DataFrame symmetrically (A -> B is the same as B -> A)
            interelectrode_distances.at[hemi_id, hemi_id_inner] = interelectrode_dist
            interelectrode_distances.at[hemi_id_inner, hemi_id] = interelectrode_dist

    # Calculate summary metrics safely
    mean_dist = np.mean(av_distances) if av_distances else np.nan
    median_dist = np.median(av_distances) if av_distances else np.nan

    print("Average distance across all electrodes: ", mean_dist)
    print("Median distance across all electrodes: ", median_dist)

    return interelectrode_distances, mean_dist, median_dist


def compute_average_distance_by_rings(average_electrode_channels, lead_recordings):
    """
    Based on channel center coordinates, compute electrode's distance to the average electrode trajectory'

    Args:
        average_electrode_channels: dict, channel center coordinates for the average electrode trajectory
        lead_recordings: pandas dataframe with recording entries of one electrode
    Returns:
        float
    """

    total_el_channel_dist = 0
    computed_dist = 0

    # compute distances between each ring channel
    for ring_channel in RINGS:
        channel_subset = lead_recordings[lead_recordings["channel"] == ring_channel]

        if not channel_subset.empty:
            total_el_channel_dist = total_el_channel_dist + np.sqrt(
                (
                    channel_subset["MidPoint_X"].values[0]
                    - average_electrode_channels[ring_channel][0]
                )
                ** 2
                + (
                    channel_subset["MidPoint_Y"].values[0]
                    - average_electrode_channels[ring_channel][1]
                )
                ** 2
                + (
                    channel_subset["MidPoint_Z"].values[0]
                    - average_electrode_channels[ring_channel][2]
                )
                ** 2
            )

            computed_dist += 1

    if computed_dist == 0:
        return np.nan
    else:
        return total_el_channel_dist / computed_dist


def compute_averaged_cl_channels(recordings, cl_hemis):
    """
    Compute an average electrode trajectory for the electrodes in the hemi_ID cluster

    Args:
        recordings: pandas dataframe with R entries that describe recorded data with estimated scores
        cl_hemis: indices of hemispheres in the cluster
    Returns:
        dict
    """

    recordings_cl = recordings.loc[recordings["hemi_ID"].isin(cl_hemis)]

    # compute center of ROI based on 1-2 or averaged interlevel segments or averaged averaged within level segments
    ROI_centers = np.zeros(3, float)
    N_centers = 0

    hemi_ids = recordings_cl["hemi_ID"].unique()
    traj_vector = np.zeros((hemi_ids.shape[0], 3), float)

    for counter, hemi_id in enumerate(hemi_ids):
        subset = recordings_cl[recordings_cl["hemi_ID"] == hemi_id]

        # first check 1-2
        channel_subset = subset[subset["channel"] == "12"]
        if not channel_subset.empty:
            ROI_centers = ROI_centers + np.array(
                [
                    channel_subset["MidPoint_X"].values[0],
                    channel_subset["MidPoint_Y"].values[0],
                    channel_subset["MidPoint_Z"].values[0],
                ]
            )

            x_vec = channel_subset["C2_X"].values[0] - channel_subset["C1_X"].values[0]
            y_vec = channel_subset["C2_Y"].values[0] - channel_subset["C1_Y"].values[0]
            z_vec = channel_subset["C2_Z"].values[0] - channel_subset["C1_Z"].values[0]
            traj_vector[counter, :] = np.array([x_vec, y_vec, z_vec]) / np.linalg.norm(
                np.array([x_vec, y_vec, z_vec])
            )

            N_centers += 1
        else:
            # check interlevel segments
            channel_subset = subset[subset["channel"].isin(INTERLEVEL_SEGMENTS)]
            if channel_subset.shape[0] == 3:
                ROI_centers = ROI_centers + np.array(
                    [
                        np.sum(channel_subset["MidPoint_X"]) / 3,
                        np.sum(channel_subset["MidPoint_Y"]) / 3,
                        np.sum(channel_subset["MidPoint_Z"]) / 3,
                    ]
                )

                x_vec = (
                    channel_subset["C2_X"].values[0] - channel_subset["C1_X"].values[0]
                )
                y_vec = (
                    channel_subset["C2_Y"].values[0] - channel_subset["C1_Y"].values[0]
                )
                z_vec = (
                    channel_subset["C2_Z"].values[0] - channel_subset["C1_Z"].values[0]
                )
                traj_vector[counter, :] = np.array(
                    [x_vec, y_vec, z_vec]
                ) / np.linalg.norm(np.array([x_vec, y_vec, z_vec]))

                N_centers += 1
            else:
                traj_vector[counter, :] = np.array([np.nan, np.nan, np.nan])

                # check WithinLevel segments
                channel_subset = subset[subset["channel"].isin(WITHIN_SEGMENTS_ALL)]
                if channel_subset.shape[0] == 6:
                    ROI_centers = ROI_centers + np.array(
                        [
                            np.sum(channel_subset["MidPoint_X"]) / 6,
                            np.sum(channel_subset["MidPoint_Y"]) / 6,
                            np.sum(channel_subset["MidPoint_Z"]) / 6,
                        ]
                    )
                    N_centers += 1
                else:
                    print(
                        "Can't find any channel for ",
                        channel_subset["ID"],
                        channel_subset["Hemi"],
                    )

    ROI_center = ROI_centers / N_centers

    av_traj = np.nanmean(traj_vector, axis=0)
    av_traj_norm = av_traj / np.linalg.norm(av_traj)

    # derive average location of
    average_electrode_channels = {
        "12": ROI_center,  # it is also AcrossLevelsSegments
        "03": ROI_center,
        "13": ROI_center
        + av_traj_norm * 1.0,  # it is also WithinLevelSegment 2nd level
        "02": ROI_center
        - av_traj_norm * 1.0,  # it is also WithinLevelSegment 1st level
        "23": ROI_center + av_traj_norm * 2.0,
        "01": ROI_center - av_traj_norm * 2.0,
    }

    return average_electrode_channels
