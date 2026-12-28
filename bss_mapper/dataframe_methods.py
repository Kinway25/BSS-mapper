"""Pandas DataFrame helpers for bipolar LFP mapping."""

from pathlib import Path

import numpy as np
import pandas as pd


def load_recordings(params):
    """Read ``params["recordings_file"]``, optionally keeping a single hemisphere.

    If ``params["hemisphere"]`` is set (``"Right"`` or ``"Left"``), only rows whose
    ``Hemi`` column matches it (case-insensitive) are returned.
    """
    recordings = resolve_reco_paths(
        pd.read_csv(params["recordings_file"], sep=","), params["recordings_file"]
    )
    hemisphere = params.get("hemisphere")
    if hemisphere:
        mask = recordings["Hemi"].astype(str).str.lower() == hemisphere.lower()
        recordings = recordings.loc[mask].reset_index(drop=True)
        if recordings.empty:
            raise ValueError(
                f"No recordings with Hemi == {hemisphere!r} in {params['recordings_file']}"
            )
    return recordings


def resolve_reco_paths(recordings: pd.DataFrame, table_file) -> pd.DataFrame:
    """Make relative ``path2reco`` entries absolute, relative to ``table_file``'s folder.

    Lets tables refer to reconstructions next to them (e.g. test data) while the
    run itself takes place in another (output) folder.
    """
    if "path2reco" not in recordings:
        return recordings
    folder = Path(table_file).resolve().parent

    def resolve(path):
        if pd.isna(path) or Path(str(path)).expanduser().is_absolute():
            return path
        return str(folder / str(path))

    recordings = recordings.copy()
    recordings["path2reco"] = recordings["path2reco"].map(resolve)
    return recordings


# Columns every recording needs for mapping (identity, channel, contact positions)
REQUIRED_RECORDING_COLUMNS = (
    "ID",
    "Hemi",
    "channel",
    "C1_X",
    "C1_Y",
    "C1_Z",
    "C2_X",
    "C2_Y",
    "C2_Z",
)


def filter_artifacts(recordings: pd.DataFrame) -> pd.DataFrame:
    """Drop recordings flagged with ``Artifact_detected == 1``.

    Rows with any other flag, including a missing one, are kept.
    """
    if "Artifact_detected" not in recordings.columns:
        return recordings
    return recordings.loc[recordings["Artifact_detected"] != 1]


def drop_missing_recordings(recordings: pd.DataFrame, params) -> pd.DataFrame:
    """Drop recordings with missing values in the columns used for mapping.

    Checked are the identity, channel and contact coordinate columns, ``hemi_ID``
    if present, and the signal column unless an artificial signal is generated.
    Missing values in other columns are ignored. A missing signal would otherwise
    propagate into every voxel-pair test the recording takes part in.
    The index is reset.
    """
    columns = [c for c in REQUIRED_RECORDING_COLUMNS if c in recordings.columns]
    if "hemi_ID" in recordings.columns:
        columns.append("hemi_ID")
    signal_params = params["signal_params"]
    if not signal_params["use_artificial_signal"]:
        signal_column = signal_params["signal_type"]
        if signal_column not in recordings.columns:
            raise KeyError(f"Signal column {signal_column!r} not in recordings.")
        columns.append(signal_column)

    missing = recordings[columns].isna().any(axis=1)
    if missing.any():
        print(
            f"Dropping {int(missing.sum())} recording(s) with missing values in "
            f"{[c for c in columns if recordings.loc[missing, c].isna().any()]}."
        )
    return recordings.loc[~missing].reset_index(drop=True)


def compute_matched_difference(
    df1: pd.DataFrame, df2: pd.DataFrame, A, B, C
) -> pd.Series | float:
    """
    Matches rows of two pandas DataFrames based on column 'A', computes the
    difference between column 'B' in df1 and column 'C' in df2 for matched rows.
    Returns NaN if there are less than 6 matched rows.

    Args:
        df1 (pd.DataFrame): The first DataFrame, expected to have columns 'A' and 'B'.
        df2 (pd.DataFrame): The second DataFrame, expected to have columns 'A' and 'C'.

    Returns:
        NumPy array Lx1

    Raises:
        ValueError: If required columns ('A', 'B', 'C') are missing from the DataFrames.
    """

    # Validate required columns
    if not all(col in df1.columns for col in [A, B]):
        raise ValueError("df1 must contain columns 'A' and 'B'.")
    if not all(col in df2.columns for col in [A, C]):
        raise ValueError("df2 must contain columns 'A' and 'C'.")

    # Perform an inner merge on column 'A' to get only matching rows
    # We select only the necessary columns to optimize memory and speed
    merged_df = pd.merge(df1[[A, B]], df2[[A, C]], on=A, how="inner")

    # Check the number of matched rows
    num_matched_rows = len(merged_df)

    if num_matched_rows < 6:
        # print(f"Less than 6 rows matched ({num_matched_rows} matches found). Returning NaN.")
        return np.nan
    else:
        # average_Eucl_dif = distance.euclidean(merged_df[B].values,merged_df[C].values) / len(merged_df)
        norm_dif = np.linalg.norm(
            merged_df[B].values - merged_df[C].values, ord=6
        ) / len(merged_df)

        return norm_dif
