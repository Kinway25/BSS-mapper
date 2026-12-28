"""Generate analytical or import numerical recording fields."""

import os

import nibabel as nib
import numpy as np

from bss_mapper.utilities import compute_laplace_approx, reslice_nifti_to_reference

# Laplace's eq based on spherical shells
INNER_R = 0.65
INNER_V = 1.0

def get_recording_field_weights_sEEG(recordings, dataset_folder, ROI):
    """
    Import recording fields computed in OSS-DBS for sEEG electrodes.
    The ROI parameters should be set accordingly!

    Args:
        recordings: pandas dataframe with R entries that describe recorded data.
        dataset_folder: string, full path to the Lead-DBS dataset
        ROI: a RegionOfInterest instance
    Returns:
        W_RF_split: NumPy array of shape (N,R,2) containing the recording fields across voxels, recordings and channel parts
        W_RF_iso: NumPy array of shape (N,R,2) containing the recording fields across voxels, recordings and isolated channel parts

    """

    W_RF_split = np.zeros((ROI.vox_coords.shape[0], recordings.shape[0], 2), float)
    W_RF_iso = np.zeros((ROI.vox_coords.shape[0], recordings.shape[0], 2), float)

    # we should definitely reslice when computing in native space
    ROI_3D_space = np.zeros((ROI.number_of_voxels), float)
    img = nib.nifti1.Nifti1Image(ROI_3D_space, ROI.affine)
    reference_file = "ROI_reference_file.nii"
    nib.save(img, reference_file)

    # sEEG_recos_df = pd.read_csv(sEEG_recos, sep='\t')

    for i in range(recordings.shape[0]):
        # check channel's type
        contact_pair = recordings.channel[i].split("_", 1)
        # you need to find on which electrodes these contacts are
        # el4c1 = sEEG_recos_df.loc[sEEG_recos_df['name'] == contact_pair[0], 'Electrode_ID'].iloc[0]
        # el4c2 = sEEG_recos_df.loc[sEEG_recos_df['name'] == contact_pair[1], 'Electrode_ID'].iloc[0]

        path2fieldfiles = os.path.join(dataset_folder, "RFs")

        # load fields for both parts of the channel
        # fieldfile1st = os.path.join(path2fieldfiles,'1mA_' + contact_pair[0] + '_potential.nii')
        # fieldfile1st = os.path.join(path2fieldfiles,'E' + str(el4c1) + '_1V_' + contact_pair[0] + '_potential.nii.gz')
        # fieldfile1st = os.path.join(path2fieldfiles,'1V_c' + contact_pair[0] + '_phi_wb.nii.gz')
        fieldfile1st = os.path.join(
            path2fieldfiles, "1mA_c" + contact_pair[0] + "_efield_wb.nii.gz"
        )

        # not the save way (in case ROI changes)
        # resliced_fieldfile1st = os.path.join(path2fieldfiles,'E' + str(el4c1) + '_1V_' + contact_pair[0] + '_ROI_potential.nii.gz')
        # resliced_fieldfile1st = os.path.join(path2fieldfiles,'1V_c' + contact_pair[0] + '_phi_wb_ROI.nii.gz')
        resliced_fieldfile1st = os.path.join(
            path2fieldfiles, "1mA_c" + contact_pair[0] + "_efield_wb_ROI.nii.gz"
        )

        if not os.path.isfile(resliced_fieldfile1st):
            W_RF_mono_I = reslice_nifti_to_reference(
                fieldfile1st, reference_file, resliced_fieldfile1st
            )
            W_RF_mono_I = np.abs(W_RF_mono_I)
        else:
            unit_solution_I = nib.load(resliced_fieldfile1st)
            W_RF_mono_I = np.abs(unit_solution_I.get_fdata())

        # fieldfile2nd = os.path.join(path2fieldfiles,'1mA_' + contact_pair[1] + '_potential.nii')
        # fieldfile2nd = os.path.join(path2fieldfiles,'E' + str(el4c2) + '_1V_' + contact_pair[1] + '_potential.nii.gz')
        fieldfile2nd = os.path.join(
            path2fieldfiles, "1mA_c" + contact_pair[1] + "_efield_wb.nii.gz"
        )
        # resliced_fieldfile2nd = os.path.join(path2fieldfiles,'E' + str(el4c2) + '_1V_' + contact_pair[1] + '_ROI_potential.nii.gz')
        resliced_fieldfile2nd = os.path.join(
            path2fieldfiles, "1mA_c" + contact_pair[1] + "_efield_wb_ROI.nii.gz"
        )

        if not os.path.isfile(resliced_fieldfile2nd):
            W_RF_mono_II = reslice_nifti_to_reference(
                fieldfile2nd, reference_file, resliced_fieldfile2nd
            )
            W_RF_mono_II = np.abs(W_RF_mono_II)
        else:
            unit_solution_II = nib.load(resliced_fieldfile2nd)
            W_RF_mono_II = np.abs(unit_solution_II.get_fdata())

        W_RF_mono_I[W_RF_mono_I > 1000.0] = 1000.0
        W_RF_mono_II[W_RF_mono_II > 1000.0] = 1000.0

        # contrast two recordings
        W_RF_split_I = W_RF_mono_I.flatten() - W_RF_mono_II.flatten()
        W_RF_split_II = -1 * W_RF_split_I

        # negative values are meaningless
        W_RF_split_I[W_RF_split_I < 0.0] = 0.0
        W_RF_split_II[W_RF_split_II < 0.0] = 0.0

        # this implicitly checks the shape
        W_RF_split[:, i, 0] = W_RF_split_I
        W_RF_split[:, i, 1] = W_RF_split_II

        W_RF_iso[:, i, 0] = W_RF_mono_I.flatten()
        W_RF_iso[:, i, 1] = W_RF_mono_II.flatten()

    # simple normalization
    W_RF_split = W_RF_split / np.max(W_RF_split)
    # W_RF_split = W_RF_split / np.max(W_RF_iso)
    W_RF_iso = W_RF_iso / np.max(W_RF_iso)

    # we could also try a sigmoid transform

    return W_RF_split, W_RF_iso


def get_distance_mono_weights(recordings, ROI_vox_coords):
    """
    Approximate monopolar recording fields based on distance from the channel center to each voxel in the ROI (Laplace's equation)

    Args:
        recordings: pandas dataframe with R entries that describe recorded data.
        ROI_vox_coords: NumPy array of shape (N, 3) containing ROI voxel coordinates in the world space.
    Returns:
        W_RF_mono: NumPy array of shape (N,R) containing the recording fields across voxels and recordings
    """

    W_RF_mono = np.zeros((ROI_vox_coords.shape[0], recordings.shape[0]), float)
    for i in range(recordings.shape[0]):
        C1_coords = np.array(
            [recordings.C1_X[i], recordings.C1_Y[i], recordings.C1_Z[i]]
        )
        C2_coords = np.array(
            [recordings.C2_X[i], recordings.C2_Y[i], recordings.C2_Z[i]]
        )

        center_coords = (C1_coords + C2_coords) / 2.0

        d = np.sqrt(np.sum((ROI_vox_coords - center_coords) ** 2, 1))
        d[d < INNER_R] = INNER_R
        W_RF_mono_field = compute_laplace_approx(d)

        # W_RF_mono_field[W_RF_mono_field > INNER_V] = INNER_V
        W_RF_mono_field[W_RF_mono_field > 2000.0] = 2000.0

        W_RF_mono[:, i] = W_RF_mono_field

    W_RF_mono = W_RF_mono / np.max(W_RF_mono)

    return W_RF_mono


def get_distance_weights(recordings, ROI_vox_coords):
    """
    Approximate recordings fields based on distance from contacts to each voxel in the ROI

    Args:
        recordings: pandas dataframe with R entries that describe recorded data.
        ROI_vox_coords: NumPy array of shape (N, 3) containing ROI voxel coordinates in the world space.
    Returns:
        W_RF_split: NumPy array of shape (N,R,2) containing the recording fields across voxels, recordings and channel parts
        W_RF_iso: NumPy array of shape (N,R,2) containing the recording fields across voxels, recordings and isolated channel parts

    """

    W_RF_split = np.zeros((ROI_vox_coords.shape[0], recordings.shape[0], 2), float)
    W_RF_iso = np.zeros((ROI_vox_coords.shape[0], recordings.shape[0], 2), float)
    for i in range(recordings.shape[0]):
        C1_coords = np.array(
            [recordings.C1_X[i], recordings.C1_Y[i], recordings.C1_Z[i]]
        )
        C2_coords = np.array(
            [recordings.C2_X[i], recordings.C2_Y[i], recordings.C2_Z[i]]
        )

        # BC shifted dipole
        d_I = np.sqrt(np.sum((ROI_vox_coords - C1_coords) ** 2, 1))
        d_II = np.sqrt(np.sum((ROI_vox_coords - C2_coords) ** 2, 1))

        d_I[d_I < INNER_R] = INNER_R
        d_II[d_II < INNER_R] = INNER_R

        W_RF_I = compute_laplace_approx(d_I)
        W_RF_II = compute_laplace_approx(d_II)

        # W_RF_I[W_RF_I>INNER_V] = INNER_V
        # W_RF_II[W_RF_II>INNER_V] = INNER_V

        W_RF_I[W_RF_I > 2000.0] = 2000.0
        W_RF_II[W_RF_II > 2000.0] = 2000.0

        W_RF_split_I = W_RF_I - W_RF_II
        W_RF_split_II = -1 * W_RF_split_I

        # negative values are meaningless
        W_RF_split_I[W_RF_split_I < 0.0] = 0.0
        W_RF_split_II[W_RF_split_II < 0.0] = 0.0

        W_RF_split[:, i, 0] = W_RF_split_I
        W_RF_split[:, i, 1] = W_RF_split_II

        W_RF_iso[:, i, 0] = W_RF_I
        W_RF_iso[:, i, 1] = W_RF_II

    # simple normalization
    W_RF_split = W_RF_split / np.max(W_RF_split)
    # W_RF_split = W_RF_split / np.max(W_RF_iso)

    W_RF_iso = W_RF_iso / np.max(W_RF_iso)

    return W_RF_split, W_RF_iso


def get_field_data(contact, hemi, base_path):
    """Helper to load or generate field data for a contact."""
    filename = f"1mA_c{contact}_efield_{hemi}.nii.gz"
    # filename = f"1V_c{contact}_phi_{hemi}.nii.gz"
    filepath = os.path.join(base_path, filename)

    # Load and return the absolute data
    img = nib.load(filepath)
    return np.abs(img.get_fdata())


def import_and_assemble_RFs(recordings, dataset_folder, ROI_vox_coords):
    """
    Import recording fields computed in Lead-DBS & OSS-DBS.
    The ROI parameters should be set accordingly!

    Args:
        recordings: pandas dataframe with R entries that describe recorded data.
        dataset_folder: string, full path to the Lead-DBS dataset
        ROI_vox_coords: NumPy array of shape (N, 3) containing ROI voxel coordinates in the world space.
    Returns:
        W_RF_split: NumPy array of shape (N,R,2) containing the recording fields across voxels, recordings and channel parts
        W_RF_iso: NumPy array of shape (N,R,2) containing the recording fields across voxels, recordings and isolated channel parts

    """

    # ToDo: optional paths to RF folders from recordings

    channel_map = {
        "01": ["1", "234"],
        "02": ["1", "567"],
        "03": ["1", "8"],
        "12": ["234", "567"],  # these channels we can assemble
        "13": ["234", "8"],
        "23": ["567", "8"],
        "1A1B": ["2", "3"],
        "1A1C": ["2", "4"],
        "1B1C": ["3", "4"],
        "2A2B": ["5", "6"],
        "2A2C": ["5", "7"],
        "2B2C": ["6", "7"],
        "1A2A": ["2", "5"],
        "1B2B": ["3", "6"],
        "1C2C": ["4", "7"],
    }

    W_RF_split = np.zeros((ROI_vox_coords.shape[0], recordings.shape[0], 2), float)
    W_RF_iso = np.zeros((ROI_vox_coords.shape[0], recordings.shape[0], 2), float)

    for i in range(recordings.shape[0]):
        # check channel's type
        if recordings.channel[i] in channel_map:
            contact_pair = channel_map[recordings.channel[i]]

            # path2fieldfiles = dataset_folder  # via sEEG_RF_pipeline
            # Hemi = 'wb'  # wb - whole brain, hemi is not relevant here

            # path2fieldfiles = os.path.join(dataset_folder,recordings.ID[i],field_model)
            path2fieldfiles = os.path.join(
                dataset_folder,
                recordings.ID[i],
                "stimulations",
                "MNI152NLin2009bAsym",
                "BSS",
                "RFs",
            )  # via DBS_RF_pipeline
            # Hemi = recordings.Hemi[i]
            # flipped case
            if recordings.Hemi[i] == "left":
                Hemi = "left_fl"
            else:
                Hemi = recordings.Hemi[i]
        else:
            print("The channel type is not recognized!")
            raise SystemExit()

        W_RF_mono_I = get_field_data(contact_pair[0], Hemi, path2fieldfiles)
        W_RF_mono_II = get_field_data(contact_pair[1], Hemi, path2fieldfiles)

        W_RF_mono_I[W_RF_mono_I > 1000.0] = 1000.0
        W_RF_mono_II[W_RF_mono_II > 1000.0] = 1000.0

        # contrast two recordings
        W_RF_split_I = W_RF_mono_I.flatten() - W_RF_mono_II.flatten()
        W_RF_split_II = -1 * W_RF_split_I

        # negative values are meaningless
        W_RF_split_I[W_RF_split_I < 0.0] = 0.0
        W_RF_split_II[W_RF_split_II < 0.0] = 0.0

        W_RF_split[:, i, 0] = W_RF_split_I
        W_RF_split[:, i, 1] = W_RF_split_II

        W_RF_iso[:, i, 0] = W_RF_mono_I.flatten()
        W_RF_iso[:, i, 1] = W_RF_mono_II.flatten()

    # simple normalization
    W_RF_split = W_RF_split / np.max(W_RF_split)
    W_RF_iso = W_RF_iso / np.max(W_RF_iso)

    # we could also try a sigmoid transform

    return W_RF_split, W_RF_iso


def export_recording_fields(ROI, W_RF_split, recording_range):
    """
    Print and plot score vs signal correlations

    Args:
        ROI: a RegionOfInterest instance
        W_RF_split: NumPy array of shape (N,R,2) containing the recording fields across voxels, recordings and channel parts
        recording_range: range of the speficied indices of recordings
    """

    if recording_range is None:
        # export all recordings if no specific range is provided
        recording_range = range(W_RF_split.shape[1])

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
    img = nib.nifti1.Nifti1Image(np.moveaxis(W_RF_I_split_3D, 0, -1), ROI.affine)
    nib.save(
        img,
        "W_RFI_r_" + str(recording_range[0]) + "_" + str(recording_range[-1]) + ".nii",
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
    img = nib.nifti1.Nifti1Image(np.moveaxis(W_RF_II_split_3D, 0, -1), ROI.affine)
    nib.save(
        img,
        "W_RFII_r_" + str(recording_range[0]) + "_" + str(recording_range[-1]) + ".nii",
    )

    W_RF = np.maximum(W_RF_split[:, :, 0], W_RF_split[:, :, 1])
    W_RF_sum = np.sum(W_RF, axis=1)
    W_RF_sum_3D = np.reshape(
        W_RF_sum,
        [ROI.number_of_voxels[0], ROI.number_of_voxels[1], ROI.number_of_voxels[2]],
    )
    img = nib.nifti1.Nifti1Image(W_RF_sum_3D, ROI.affine)
    nib.save(img, "W_RF_sum.nii")
