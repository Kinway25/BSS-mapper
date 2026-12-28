"""Generate bipolar sEEG channel tables and filter them by tissue segmentation."""

import argparse
import itertools
import re

import nibabel as nib
import numpy as np
import pandas as pd


def get_lead_name(contact_name: str) -> str:
    """Extracts the lead name by removing trailing digits from the contact label."""
    match = re.match(r"^([A-Za-z]+)", contact_name)
    return match.group(1) if match else contact_name


def generate_bipolar_channels(
    tsv_path: str, max_distance: float = 15.0
) -> pd.DataFrame:
    """Generates bipolar channels from an electrodes TSV file with metadata columns."""
    electrodes = pd.read_csv(tsv_path, sep="\t")
    contacts = electrodes.to_dict("records")[::-1]

    bipolar_rows = []

    for c1, c2 in itertools.combinations(contacts, 2):
        p1 = np.array([c1["x"], c1["y"], c1["z"]])
        p2 = np.array([c2["x"], c2["y"], c2["z"]])
        dist = np.linalg.norm(p1 - p2)

        if dist <= max_distance:
            lead1 = get_lead_name(c1["name"])
            lead2 = get_lead_name(c2["name"])

            lead_id = lead1 if lead1 == lead2 else "interlead"
            hemi1 = "right" if c1["x"] >= 0 else "left"
            hemi2 = "right" if c2["x"] >= 0 else "left"
            hemi = hemi1 if hemi1 == hemi2 else "interhemi"

            bipolar_rows.append(
                {
                    "channel": f"{c1['name']}_{c2['name']}",
                    "contact_1": c1["name"],
                    "contact_2": c2["name"],
                    "C1_X": c1["x"],
                    "C1_Y": c1["y"],
                    "C1_Z": c1["z"],
                    "C2_X": c2["x"],
                    "C2_Y": c2["y"],
                    "C2_Z": c2["z"],
                    "distance": dist,
                    "ID": lead_id,
                    "Hemi": hemi,
                }
            )

    df_bipolar = pd.DataFrame(bipolar_rows)
    df_bipolar["hemi_ID"] = np.arange(1, len(df_bipolar) + 1)
    return df_bipolar


def filter_channels_by_tissue(
    df_bipolar: pd.DataFrame, nifti_path: str, tissue_labels: int | list[int]
) -> pd.DataFrame:
    """Loads a NIfTI segmentation file and removes any channel row if at least one of its contacts

    is located within the specified tissue label(s).

    Parameters:
    -----------
    df_bipolar : pd.DataFrame
        DataFrame containing bipolar channel pairs with C1_X, C1_Y, C1_Z, C2_X, C2_Y, C2_Z columns.
    nifti_path : str
        Path to the NIfTI segmentation image file (.nii or .nii.gz).
    tissue_labels : int or list of int
        Tissue label ID(s) to exclude (e.g., 0 for CSF/background, 42 for a specific structure).

    Returns:
    --------
    pd.DataFrame
        Filtered DataFrame with channels in specified tissue(s) removed.
    """
    if isinstance(tissue_labels, int):
        tissue_labels = [tissue_labels]

    # Load NIfTI segmentation volume and get affine matrix
    nii_img = nib.load(nifti_path)
    seg_data = nii_img.get_fdata()
    inv_affine = np.linalg.inv(nii_img.affine)

    def is_in_excluded_tissue(x: float, y: float, z: float) -> bool:
        """Converts world coordinates (x, y, z) to voxel indices and checks the tissue label."""
        # Map world coordinates to voxel indices via inverse affine
        voxel_coords = nib.affines.apply_affine(inv_affine, [x, y, z])
        i, j, k = np.round(voxel_coords).astype(int)

        # Ensure voxel coordinates fall within image dimensions
        if (
            0 <= i < seg_data.shape[0]
            and 0 <= j < seg_data.shape[1]
            and 0 <= k < seg_data.shape[2]
        ):
            return seg_data[i, j, k] in tissue_labels
        return False

    # Identify rows to keep (where NEITHER contact 1 nor contact 2 is in the excluded tissue)
    keep_mask = []
    for _, row in df_bipolar.iterrows():
        c1_in_tissue = is_in_excluded_tissue(row["C1_X"], row["C1_Y"], row["C1_Z"])
        c2_in_tissue = is_in_excluded_tissue(row["C2_X"], row["C2_Y"], row["C2_Z"])

        # Keep row only if neither contact is in the specified tissue label(s)
        keep_mask.append(not (c1_in_tissue or c2_in_tissue))

    return df_bipolar[keep_mask].reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    """Build a bipolar channel table and drop channels touching given tissues.

    Example::

        python -m bss_mapper.bipolar_seeg channels.csv segmask.nii out.csv --tissue-labels 3
        python -m bss_mapper.bipolar_seeg electrodes.tsv segmask.nii out.csv --from-tsv --max-distance 15
    """
    parser = argparse.ArgumentParser(description=main.__doc__.splitlines()[0])
    parser.add_argument(
        "input", help="bipolar channel CSV, or electrode TSV with --from-tsv"
    )
    parser.add_argument("nifti_seg", help="tissue segmentation NIfTI")
    parser.add_argument("output_csv", help="where to save the filtered channel table")
    parser.add_argument(
        "--from-tsv",
        action="store_true",
        help="generate bipolar channels from an electrode TSV first",
    )
    parser.add_argument(
        "--max-distance",
        type=float,
        default=15.0,
        help="max inter-contact distance in mm (with --from-tsv)",
    )
    parser.add_argument(
        "--tissue-labels",
        type=int,
        nargs="+",
        default=[3],
        help="segmentation labels to exclude",
    )
    args = parser.parse_args(argv)

    if args.from_tsv:
        bipolar_df = generate_bipolar_channels(
            args.input, max_distance=args.max_distance
        )
    else:
        bipolar_df = pd.read_csv(args.input, sep=",")

    df_filtered = filter_channels_by_tissue(
        bipolar_df, nifti_path=args.nifti_seg, tissue_labels=args.tissue_labels
    )
    df_filtered.to_csv(args.output_csv, index=False)


if __name__ == "__main__":
    main()
