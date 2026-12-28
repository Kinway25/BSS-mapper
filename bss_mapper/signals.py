"""Generate analytical (synthetic) signals."""

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt

# Laplace's eq based on spherical shells
INNER_V = 1.0


def points_to_line_distances_3d(points, line_point1, line_point2):
    """
    Computes the shortest distances between a set of 3D points and a line segment.

    Args:
        points: A numpy array where each row represents a 3D point (x, y, z).
        line_point1: A numpy array representing the first point on the line (x, y, z).
        line_point2: A numpy array representing the second point on the line (x, y, z).

    Returns:
        A numpy array containing the shortest distances between each point and the line segment.
        Returns np.inf if either input is not a numpy array of the correct shape.
    """

    if not (
        isinstance(points, np.ndarray)
        and points.shape[1] == 3
        and isinstance(line_point1, np.ndarray)
        and line_point1.shape == (3,)
        and isinstance(line_point2, np.ndarray)
        and line_point2.shape == (3,)
    ):
        return np.inf  # Handle invalid input

    n_points = points.shape[0]  # Number of points
    line_vector = line_point2 - line_point1

    # Expand line_point1 and line_vector to match the shape of points for broadcasting
    line_point1_expanded = np.tile(
        line_point1, (n_points, 1)
    )  # Repeat line_point1 for each point
    line_vector_expanded = np.tile(
        line_vector, (n_points, 1)
    )  # Repeat line_vector for each point

    point_vectors = points - line_point1_expanded

    # Vectorized projection calculation
    projections = np.sum(point_vectors * line_vector_expanded, axis=1) / np.sum(
        line_vector**2
    )  # Dot product along axis 1

    # Vectorized closest point calculation
    closest_points = (
        line_point1_expanded + projections[:, np.newaxis] * line_vector_expanded
    )  # Broadcasting

    # Vectorized distance calculation
    distances = np.linalg.norm(points - closest_points, axis=1)

    return distances


def distance_points_nifti_matrix(points, nifti_image, voxel_size=(1, 1, 1)):
    """
    Calculates distances from multiple 3D points to a shape in a NIfTI image .

    Args:
        points (numpy.ndarray): An Nx3 array of 3D points in world coordinates.
        nifti_image (nibabel.NiftiImage): The NIfTI image object.
        voxel_size (tuple, optional): The size of the voxels in mm (x, y, z).
                                      Defaults to (1, 1, 1).

    Returns:
        numpy.ndarray: An N array of distances.  Returns an array of infinities
                       if the image is empty or invalid.
    """

    data = nifti_image.get_fdata()
    data = np.nan_to_num(data)

    if data.size == 0:  # Check for empty image data
        return np.full(len(points), np.inf)

    affine = nifti_image.affine

    # 1. Convert world coordinates to voxel indices (matrix operation)
    homogeneous_points = np.hstack((points, np.ones((len(points), 1))))  # Nx4
    voxel_coords = np.round(
        np.linalg.solve(affine, homogeneous_points.T).T[:, :3]
    ).astype(int)  # Nx3

    # 2. Check if points are within image bounds (vectorized)
    mask_inside = np.all(
        (voxel_coords >= 0) & (voxel_coords < np.array(data.shape)), axis=1
    )  # N
    distances = np.zeros(len(points))  # Initialize distances

    # Handle points outside the image bounds:
    points_outside = points[~mask_inside]
    voxel_coords_outside = voxel_coords[~mask_inside]
    for i, point in enumerate(points_outside):
        min_dist_to_edge = float("inf")
        for j in range(3):
            if voxel_coords_outside[i, j] < 0:
                min_dist_to_edge = min(
                    min_dist_to_edge, abs(voxel_coords_outside[i, j] * voxel_size[j])
                )
            elif voxel_coords_outside[i, j] >= data.shape[j]:
                min_dist_to_edge = min(
                    min_dist_to_edge,
                    abs(
                        (voxel_coords_outside[i, j] - data.shape[j] + 1) * voxel_size[j]
                    ),
                )
        distances[~mask_inside][i] = min_dist_to_edge

    # 3. Calculate distance transform (only once)
    if not hasattr(nifti_image, "distance_transform"):
        binary_mask = (data < 0.5).astype(
            int
        )  # here we have to invert (within the nii is zero distance)
        nifti_image.distance_transform = distance_transform_edt(
            binary_mask, sampling=voxel_size
        )

        # dist = distance_transform_edt(binary_mask, sampling=voxel_size, return_distances=True)
        # print(dist.shape)

        # img = nib.nifti1.Nifti1Image(dist, affine)
        # nib.save(img, 'd_edt.nii')

    # 4. Get distances for points inside the image using advanced indexing
    voxel_coords_inside = voxel_coords[mask_inside]
    distances[mask_inside] = nifti_image.distance_transform[
        tuple(voxel_coords_inside.T)
    ]

    return distances


def get_artificial_mono_signal(ROI, W_RF_mono, params):
    """
    Computes artificial signals based on the monopolar recording field's proximity to the abstract source

    Args:
        ROI: a RegionOfInterest instance
        W_RF_mono: NumPy array of shape (N,R) containing the recording fields across voxels, recordings and isolated channel parts
        params: dict, input parameters

    Returns:
        A NumPy array of shape (R,1).
    """
    if params["signal_params"]["source_model"] == "lowline":
        v1 = np.array([12.44842, -16.71422, -8.0618])
        v2 = np.array([12.44842, -11.36681, -10.6956])
    elif params["signal_params"]["source_model"] == "midline":
        v1 = np.array([12.44842, -15.47714, -4.749607])
        v2 = np.array([12.44842, -9.571043, -7.902183])
    else:
        # assuming a nifti is provided
        source_nii = nib.load(params["signal_params"]["source_model"])
        voxel_size = (
            source_nii.affine[0, 0],
            source_nii.affine[1, 1],
            source_nii.affine[2, 2],
        )

    signal = np.zeros(W_RF_mono.shape[1], float)

    weightThreshold_SignalDefinition = (
        1e-6  # use a low weight for an accurate approximation
    )

    for i in range(W_RF_mono.shape[1]):
        # find voxels for this recording where the signal is above the specified
        idx = np.array(np.where(W_RF_mono[:, i] >= weightThreshold_SignalDefinition)[0])

        # compute W_RF-weighted distance from these voxel to the source
        if (
            params["signal_params"]["source_model"] == "lowline"
            or params["signal_params"]["source_model"] == "midline"
        ):
            distances = points_to_line_distances_3d(ROI.vox_coords[idx], v1, v2)
        else:
            distances = distance_points_nifti_matrix(
                ROI.vox_coords[idx], source_nii, voxel_size
            )

        if i == 0:
            d_full_space = np.full(ROI.number_of_voxels.prod(), np.nan)
            d_full_space[idx] = distances

            img = nib.nifti1.Nifti1Image(
                np.reshape(d_full_space, ROI.number_of_voxels), ROI.affine
            )
            nib.save(img, "d.nii")

        W_RF_total = np.sum(W_RF_mono[idx, i])

        # confined source
        # only define the signal by voxels overlapping with the source
        tol = 0.75 / 2
        sub_idx = np.where(distances < tol)[0]

        signal[i] = INNER_V * np.abs(np.sum(W_RF_mono[idx[sub_idx], i]) / W_RF_total)

    # # binary event example
    # signal_threshold = 0.25 * np.max(signal)
    # signal = signal >= signal_threshold
    # signal = signal.astype(int)

    return signal


def get_artificial_signal(ROI, W_RF_iso, params):
    """
    Computes artificial signals based on the recording field's proximity to the abstract source

    Args:
        ROI: a RegionOfInterest instance
        W_RF_iso: NumPy array of shape (N,R) containing the recording fields across voxels, recordings and isolated channel parts
        params: dict, input parameters

    Returns:
        A NumPy array of shape (R,1).
    """

    if params["signal_params"]["source_model"] == "lowline":
        # v1 = np.array([12.44842,-16.71422,-8.0618])
        # v2 = np.array([12.44842,-11.36681,-10.6956])
        v1 = np.array([11.5, -16.71422, -8.0618])
        v2 = np.array([11.5, -11.36681, -10.6956])
    elif params["signal_params"]["source_model"] == "midline":
        v1 = np.array([12.44842, -15.47714, -4.749607])
        v2 = np.array([12.44842, -9.571043, -7.902183])
    elif params["signal_params"]["source_model"] == "sideline":
        v1 = np.array([12.44842, -14.387, -13.5])
        v2 = np.array([12.44842, -4.5, 0.6])
    else:
        # assuming a nifti is provided
        source_nii = nib.load(params["signal_params"]["source_model"])
        voxel_size = (
            source_nii.affine[0, 0],
            source_nii.affine[1, 1],
            source_nii.affine[2, 2],
        )

    signal = np.zeros(W_RF_iso.shape[1], float)

    weightThreshold_SignalDefinition = (
        1e-6  # use a low weight for an accurate approximation
    )

    for i in range(W_RF_iso.shape[1]):
        # find voxels for this recording where the signal is above the specified
        idx_I = np.array(
            np.where(W_RF_iso[:, i, 0] >= weightThreshold_SignalDefinition)[0]
        )
        idx_II = np.array(
            np.where(W_RF_iso[:, i, 1] >= weightThreshold_SignalDefinition)[0]
        )

        # compute W_RF-weighted distance from these voxel to the source
        if (
            params["signal_params"]["source_model"] == "lowline"
            or params["signal_params"]["source_model"] == "midline"
            or params["signal_params"]["source_model"] == "sideline"
        ):
            distances_I = points_to_line_distances_3d(ROI.vox_coords[idx_I], v1, v2)
            distances_II = points_to_line_distances_3d(ROI.vox_coords[idx_II], v1, v2)
        else:
            distances_I = distance_points_nifti_matrix(
                ROI.vox_coords[idx_I], source_nii, voxel_size
            )
            distances_II = distance_points_nifti_matrix(
                ROI.vox_coords[idx_II], source_nii, voxel_size
            )

        if i == 0:
            dI_full_space = np.full(ROI.number_of_voxels.prod(), np.nan)
            dI_full_space[idx_I] = distances_I

            img = nib.nifti1.Nifti1Image(
                np.reshape(dI_full_space, ROI.number_of_voxels), ROI.affine
            )
            nib.save(img, "dI.nii")

            dII_full_space = np.full(ROI.number_of_voxels.prod(), np.nan)
            dII_full_space[idx_II] = distances_II

            img = nib.nifti1.Nifti1Image(
                np.reshape(dII_full_space, ROI.number_of_voxels), ROI.affine
            )
            nib.save(img, "dII.nii")

        W_RFI_total = np.sum(W_RF_iso[idx_I, i, 0])
        W_RFII_total = np.sum(W_RF_iso[idx_II, i, 1])

        # confined source
        # only define the signal by voxels overlapping with the source
        tol = 0.75 / 2
        sub_idx_I = np.where(distances_I < tol)[0]
        sub_idx_II = np.where(distances_II < tol)[0]

        # see Eq. 3
        signal[i] = INNER_V * np.abs(
            np.sum(W_RF_iso[idx_I[sub_idx_I], i, 0]) / W_RFI_total
            - np.sum(W_RF_iso[idx_II[sub_idx_II], i, 1]) / W_RFII_total
        )

    # # # binary event example
    # signal_threshold = 0.25 * np.max(signal)
    # signal = signal >= signal_threshold
    # signal = signal.astype(int)

    return signal
