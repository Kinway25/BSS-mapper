"""Tests for the circular and k-fold bipolar mapping pipelines."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bss_mapper.pipelines import bss as BSS_pipeline
from bss_mapper.utilities import generate_balanced_vector


@pytest.fixture
def example_recordings_path():
    return Path(__file__).resolve().parent / "data" / "recordings_table_JD.csv"


@pytest.fixture
def example_recordings(example_recordings_path):
    return pd.read_csv(example_recordings_path)


def test_rename_columns_maps_legacy_names(example_recordings):
    legacy_names = {
        "C1_X": "first_comp_1",
        "C1_Y": "first_comp_2",
        "C1_Z": "first_comp_3",
        "C2_X": "second_comp_1",
        "C2_Y": "second_comp_2",
        "C2_Z": "second_comp_3",
    }
    legacy = example_recordings.rename(columns=legacy_names)

    renamed = BSS_pipeline.rename_columns(legacy)

    assert set(legacy_names).issubset(set(renamed.columns))
    assert not set(legacy_names.values()) & set(renamed.columns)
    pd.testing.assert_frame_equal(renamed, example_recordings)


def test_filter_artifacts_removes_detected_records(example_recordings):
    recordings = example_recordings.copy()
    recordings["Artifact_detected"] = [0, 1, 0, 1] + [0] * (len(recordings) - 4)

    filtered = BSS_pipeline.filter_artifacts(recordings)

    assert (filtered["Artifact_detected"] == 0).all()
    assert len(filtered) == (recordings["Artifact_detected"] == 0).sum()


def test_filter_recording_type_handles_axial_and_transversal(example_recordings):
    axial = BSS_pipeline.filter_recording_type(example_recordings, "axial")
    transversal = BSS_pipeline.filter_recording_type(example_recordings, "transversal")
    all_pairs = BSS_pipeline.filter_recording_type(example_recordings, "all")

    assert not axial["pairType"].isin(["WithinLevelSegments"]).any()
    assert transversal["pairType"].isin(["WithinLevelSegments"]).all()
    assert len(all_pairs) == len(example_recordings)


def test_run_biMapper_mapping_uses_example_recordings_file(
    tmp_path, monkeypatch, example_recordings_path
):
    params = {
        "recordings_file": str(example_recordings_path),
        "recording_fields": {
            "useDistanceApproximation": True,
            "sEEG_RF_pipeline": False,
            "template_RF_nii": "template.nii",
            "export_RFs": True,
            "recording_range": None,
        },
        "region_of_interest": {
            "auto_ROI": False,
            "resolution": 2.0,
        },
        "signal_params": {
            "use_artificial_signal": False,
            "signal_type": "beta_norm",
        },
        "Nmap_thresholding": {
            "weightThreshold": 0.1,
            "NmapThreshold": 0.0,
        },
        "threshold_factor": 1.0,
        "postprocessing": {"seed_stat_map": False},
        "processing": {"GPU_processing": False},
        "stat_params": {"test_type": "T-test", "test_against": "Average"},
    }

    class DummyROI:
        def __init__(self):
            self.vox_coords = np.zeros((3, 3))
            self.template_file = "dummy.nii"

        def create_ROI(self, roi_params):
            self.vox_coords = np.zeros((1, 3))

        def import_ROI(self, template):
            self.vox_coords = np.zeros((1, 3))

        def truncate_ROI(self, *args, **kwargs):
            pass

    def fake_get_distance_weights(recordings, vox_coords):
        n_voxels = max(1, len(vox_coords))
        n_recordings = len(recordings)
        return np.ones((n_voxels, n_recordings, 2)), np.ones(
            (n_voxels, n_recordings, 2)
        )

    def fake_compute_stat_maps(recordings, ROI, W_RFs, params):
        return np.zeros((len(recordings), len(recordings)))

    def fake_compute_scores(params, recordings, ROI, stat_map_M, W_RFs, lead_results):
        scores = recordings.copy()
        scores["scores_hat"] = 0.0
        scores["T-map_coverage_RFI"] = 0.0
        scores["W_sum_coverage_RFI"] = 0.0
        scores["T-map_proportion_RFI"] = 0.0
        scores["T-map_coverage_RFII"] = 0.0
        scores["W_sum_coverage_RFII"] = 0.0
        scores["T-map_proportion_RFII"] = 0.0
        result = pd.DataFrame(
            {"ID": list(scores["ID"].drop_duplicates()), "score": 0.0}
        )
        return result, scores, []

    monkeypatch.setattr(BSS_pipeline, "RegionOfInterest", DummyROI)
    monkeypatch.setattr(BSS_pipeline, "get_distance_weights", fake_get_distance_weights)
    monkeypatch.setattr(
        BSS_pipeline, "export_recording_fields", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(BSS_pipeline, "compute_stat_maps", fake_compute_stat_maps)
    monkeypatch.setattr(BSS_pipeline, "compute_scores", fake_compute_scores)
    monkeypatch.setattr(
        BSS_pipeline, "export_signal_on_RF_channels", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        BSS_pipeline, "export_RF_referenced_stat_map", lambda *args, **kwargs: None
    )

    monkeypatch.chdir(tmp_path)

    recording_results = BSS_pipeline.run_biMapper_mapping(params, "axial")

    saved = pd.read_csv(next(tmp_path.glob("axial_*_recordings_results_*.csv")))
    assert isinstance(recording_results, pd.DataFrame)
    assert len(recording_results) == len(saved)
    assert "scores_hat" in recording_results

    output_files = list(tmp_path.glob("axial_*_lead_results_*.csv"))
    assert output_files
    assert any(
        "recordings_results_" in path.name
        for path in tmp_path.glob("axial_*_recordings_results_*.csv")
    )


def test_generate_balanced_vector_has_balanced_distribution():
    vector = generate_balanced_vector(20, 3)

    assert len(vector) == 20
    assert set(np.unique(vector)).issubset({0, 1, 2, 3})
    counts = np.bincount(vector, minlength=4)
    assert counts.min() >= 4
    assert counts.max() <= 6
