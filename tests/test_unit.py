"""Unit tests for ROI construction, stat-map computation and scoring."""

import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from bss_mapper.roi import RegionOfInterest
from bss_mapper.stats.parallel_tests import compute_stat_maps

ROI = MagicMock()
ROI.vox_flat_above_N = np.arange(10, 20)
# stat_maps_M = np.random.rand(10, 10)
# W_RFs = np.random.rand(50, 4, 2)

params = {
    "processing": {"GPU_predictions": False},
    "stat_params": {
        "test_against": "Average",
        "test_type": "T-test",
        "alpha": 0.05,
        "stat. correction": None,
        "corr_type_per_lead": "Spearman",
    },
    "Nmap_thresholding": {
        "overlapThreshold": 0.9,
        "weightThreshold": 0.1,
        "NmapThreshold": 0.1,
        "excludeUncoveredRecordings": False,
    },
    "recording_fields": {"export_weighted_maps": False, "export_stat_maps": False},
    "threshold_factor": 0.0,
}
recordings = pd.DataFrame(
    {
        "ID": [1, 1, 2, 2],
        "Hemi": ["right", "left", "right", "left"],
        "signal": [0.1, 0.2, 0.3, 0.4],
        "hemI_ID": [1, 2, 3, 4],
    }
)

DATA_DIR = Path(__file__).resolve().parent / "data"
BENCHMARK_DATA = np.load(DATA_DIR / "benchmark_WRF_Tmap_Cmap_scores.npz")


class UnitTests(unittest.TestCase):
    def test_create_roi(self):
        roi_params = {
            "ROI_center": np.array([10, 20, 30]),
            "dimensions": np.array([5, 6, 7]),
            "resolution": 1.0,
        }
        roi = RegionOfInterest()
        roi.create_ROI(roi_params)

        # Check affine matrix
        expected_affine = np.eye(4) * 1.0
        expected_affine[0, 3] = 10 - 5 / 2
        expected_affine[1, 3] = 20 - 6 / 2
        expected_affine[2, 3] = 30 - 7 / 2
        self.assertTrue(np.allclose(roi.affine, expected_affine))

        # Check number of voxels
        expected_number_of_voxels = np.array([5, 6, 7])
        self.assertTrue(np.allclose(roi.number_of_voxels, expected_number_of_voxels))

        # Check shape of vox_coords
        self.assertEqual(roi.vox_coords.shape, (5 * 6 * 7, 3))

    def test_truncate_roi(self):
        roi_params = {
            "ROI_center": np.array([10, 20, 30]),
            "dimensions": np.array([5, 6, 7]),
            "resolution": 1.0,
        }
        roi = RegionOfInterest()
        roi.create_ROI(roi_params)

        # Create dummy W_RF data
        num_voxels = (
            roi.number_of_voxels[0] * roi.number_of_voxels[1] * roi.number_of_voxels[2]
        )
        W_RF = np.random.rand(num_voxels, 10)

        # truncate_ROI writes a NIfTI to the cwd; keep the repo clean
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                roi.truncate_ROI(W_RF, 0.5, 0.8, "test")
            finally:
                os.chdir(cwd)

        # Check if template_file is created (basic check)
        self.assertTrue(hasattr(roi, "template_file"))
        self.assertIsInstance(roi.template_file, str)
        self.assertTrue("test_analyzed_space_0.8_0.5.nii" in roi.template_file)

        # Check if vox_flat_above_N exists and is a numpy array
        self.assertTrue(hasattr(roi, "vox_flat_above_N"))
        self.assertIsInstance(roi.vox_flat_above_N, np.ndarray)

    def test_compute_stat_maps_basic(self):
        """Test with minimal data to verify basic functionality."""
        # Call the function
        params["stat_params"]["test_type"] = "T-test"
        params["stat_params"]["test_against"] = "Average"
        params["processing"]["GPU_processing"] = False

        print("===================")
        stat_maps = compute_stat_maps(
            recordings, ROI, BENCHMARK_DATA["W_RFs_bench"], params
        )

        # Assertions
        self.assertIsInstance(stat_maps, np.ndarray)
        self.assertEqual(stat_maps.shape, (10, 10))
        self.assertTrue(
            np.all(np.isreal(stat_maps))
        )  # Check stat maps are real numbers

        # check with the benchmark
        np.testing.assert_allclose(stat_maps, BENCHMARK_DATA["stat_maps_M_bench"])

    def test_compute_stat_maps_gpu(self):
        """Test with GPU processing enabled."""
        # Call the function
        params["stat_params"]["test_type"] = "T-test"
        params["stat_params"]["test_against"] = "Average"
        params["processing"]["GPU_processing"] = True

        try:
            import cupy as cp
        except ImportError:
            self.skipTest("CuPy is not installed; skipping the GPU computation test.")

        stat_maps = compute_stat_maps(
            recordings, ROI, BENCHMARK_DATA["W_RFs_bench"], params
        )

        # Assertions
        self.assertIsInstance(stat_maps, cp.ndarray)
        self.assertEqual(stat_maps.shape, (10, 10))
        self.assertTrue(np.all(np.isreal(stat_maps)))

        # check with the benchmark
        np.testing.assert_allclose(stat_maps.get(), BENCHMARK_DATA["stat_maps_M_bench"])

    def test_compute_stat_maps_covariance_test(self):
        """Test covariance test functionality."""

        params["processing"]["GPU_processing"] = False
        params["stat_params"]["test_type"] = "Covariance"
        stat_covar_maps = compute_stat_maps(
            recordings, ROI, BENCHMARK_DATA["W_RFs_bench"], params
        )
        # stat_covar_maps = stat_covar_maps.get()

        self.assertIsInstance(stat_covar_maps, np.ndarray)
        self.assertEqual(stat_covar_maps.shape, (10, 10))
        self.assertTrue(np.all(np.isreal(stat_covar_maps)))

        # check with the benchmark
        np.testing.assert_allclose(
            stat_covar_maps, BENCHMARK_DATA["stat_covar_maps_M_bench"]
        )

    def test_compute_stat_maps_correlation(self):
        """Test Pearson correlation map computation."""
        correlation_params = deepcopy(params)
        correlation_params["stat_params"] = {
            "test_type": "Correlation",
            "test_against": "Pearson",
            "corr_type_per_lead": "Spearman",
            "stat. correction": None,
            "alpha": 0.05,
        }
        correlation_params["processing"]["GPU_processing"] = False

        correlation_recordings = (
            pd.concat([recordings] * 3, ignore_index=True).iloc[:10].copy()
        )
        correlation_recordings["signal"] = np.linspace(0.1, 1.0, 10)
        correlation_weights = np.tile(BENCHMARK_DATA["W_RFs_bench"], (1, 3, 1))[
            :, :10, :
        ].copy()

        stat_corr_maps = compute_stat_maps(
            correlation_recordings,
            ROI,
            correlation_weights,
            correlation_params,
        )

        self.assertIsInstance(stat_corr_maps, np.ndarray)
        self.assertEqual(stat_corr_maps.shape, (10, 10))
        self.assertTrue(np.all(np.isreal(stat_corr_maps)))
        self.assertGreater(np.count_nonzero(stat_corr_maps), 0)
        np.testing.assert_allclose(
            stat_corr_maps, BENCHMARK_DATA["stat_corr_maps_M_bench"]
        )

    def test_compute_stat_maps_odds_ratio_test(self):
        """Test odds ratio test functionality."""

        or_params = deepcopy(params)
        or_params["processing"]["GPU_processing"] = False
        or_params["stat_params"]["test_type"] = "Odds Ratio"
        or_params["stat_params"]["stat. correction"] = None
        or_recordings = recordings.copy()
        or_recordings["signal"] = np.array([0, 0, 1, 1])
        stat_or_maps = compute_stat_maps(
            or_recordings, ROI, BENCHMARK_DATA["W_RFs_bench"].copy(), or_params
        )

        self.assertIsInstance(stat_or_maps, np.ndarray)
        self.assertEqual(stat_or_maps.shape, (10, 10))
        self.assertTrue(np.all(np.isreal(stat_or_maps)))
        # untested pairs (incl. the diagonal) are NaN, since the OR null is 1
        self.assertTrue(np.all(np.isnan(np.diag(stat_or_maps))))
        np.testing.assert_allclose(
            stat_or_maps, BENCHMARK_DATA["stat_OR_maps_M_bench"], equal_nan=True
        )

    def test_map_wide_fdr(self):
        """BH-FDR is applied once over all tested voxel pairs, then mirrored."""
        from bss_mapper.stats.parallel_tests import (
            _threshold_and_mirror_stat_maps,
            benjamini_hochberg,
        )

        rng = np.random.default_rng(0)
        M = 60
        rows, cols = np.triu_indices(M, 1)
        tested = rng.random(rows.size) < 0.7
        rows, cols = rows[tested], cols[tested]
        stats = rng.normal(size=rows.size)
        p_values = np.where(
            rng.random(rows.size) < 0.2,
            rng.random(rows.size) * 1e-3,
            rng.random(rows.size),
        )
        # upper triangle: raw stats, lower triangle: p-values, NaN: untested
        stat_map = np.full((M, M), np.nan)
        stat_map[rows, cols] = stats
        stat_map[cols, rows] = p_values

        _threshold_and_mirror_stat_maps(stat_map, 0.0, 0.05, fdr=True)

        significant = benjamini_hochberg(p_values) <= 0.05
        expected = np.zeros((M, M))
        expected[rows[significant], cols[significant]] = stats[significant]
        expected += expected.T
        self.assertGreater(significant.sum(), 0)
        np.testing.assert_array_equal(stat_map, expected)

    def test_covariance_permutation_null(self):
        """Permutation p-values of the covariance test are calibrated under H0."""
        from bss_mapper.stats.parallel_tests import covariance_test

        rng = np.random.default_rng(1)
        np.random.seed(1)
        n_rows, n_recordings = 300, 80
        signal = rng.gamma(2.0, size=n_recordings)
        weights = rng.random((n_rows, n_recordings)) * (
            rng.random((n_rows, n_recordings)) > 0.5
        )
        weights /= weights.sum(axis=1, keepdims=True)
        exposed = weights != 0
        n_exposed = exposed.sum(axis=1)
        mu0 = (weights.sum(axis=1) / n_exposed) * (exposed @ signal / n_exposed)

        _, p_values = covariance_test(
            weights, signal, mu0, "uncorrected", n_permutations=200
        )

        self.assertTrue(np.all((p_values > 0) & (p_values <= 1)))
        # nominal 5% (binomial SD ~1.3% for 300 rows)
        self.assertLess(abs(np.mean(p_values < 0.05) - 0.05), 0.04)

    def test_compute_scores_basic(self):

        recordings["scores_hat"] = np.nan
        recordings["T-map_coverage_RFI"] = np.nan
        recordings["W_sum_coverage_RFI"] = np.nan
        recordings["T-map_proportion_RFI"] = np.nan
        recordings["T-map_proportion_RFII"] = np.nan
        recordings["T-map_coverage_RFII"] = np.nan
        recordings["W_sum_coverage_RFII"] = np.nan

        lead_results = pd.DataFrame(columns=["ID", "Hemi", "corr_coef", "p_value"])

        from bss_mapper.utilities import compute_scores

        lead_results_out, recordings_out, lost_records_out = compute_scores(
            params,
            recordings.copy(),
            ROI,
            BENCHMARK_DATA["stat_maps_M_bench"],
            BENCHMARK_DATA["W_RFs_bench"],
            lead_results.copy(),
        )

        # Assert
        assert "scores_hat" in recordings_out.columns
        assert isinstance(recordings_out, pd.DataFrame)
        assert isinstance(lead_results_out, pd.DataFrame)

        # check with the benchmark
        scores_hat = recordings_out["scores_hat"].values
        np.testing.assert_allclose(scores_hat, BENCHMARK_DATA["scores_hat_bench"])

    def test_compute_scores_skip_untested_pairs(self):
        """With skip_untested_pairs, zero (untested / non-significant) pairs are
        excluded from both the numerator and the denominator of Eq. 2."""
        from bss_mapper.utilities import _preprocess_W_RFs, compute_scores

        skip_params = deepcopy(params)
        skip_params["stat_params"]["test_type"] = "T-test"
        skip_params["stat_params"]["skip_untested_pairs"] = True

        stat_map = BENCHMARK_DATA["stat_maps_M_bench"].copy()
        stat_map[np.abs(stat_map) < np.median(np.abs(stat_map))] = 0.0  # drop pairs
        lead_results = pd.DataFrame(columns=["ID", "Hemi", "corr_coef", "p_value"])

        _, recordings_out, _ = compute_scores(
            skip_params,
            recordings.copy(),
            ROI,
            stat_map,
            BENCHMARK_DATA["W_RFs_bench"].copy(),
            lead_results,
        )

        W_M = _preprocess_W_RFs(BENCHMARK_DATA["W_RFs_bench"].copy())[
            ROI.vox_flat_above_N
        ]
        defined = (stat_map != 0).astype(float)
        for r, score in enumerate(recordings_out["scores_hat"].values):
            w_I, w_II = W_M[:, r, 0], W_M[:, r, 1]
            denominator = w_I @ (defined.T @ w_II)
            if denominator > 0:
                expected = w_I @ (stat_map.T @ w_II) / denominator
                np.testing.assert_allclose(score, expected)
            else:
                self.assertTrue(np.isnan(score))

    def test_compute_scores_loro_scores_only_held_out_recording(self):
        """LORO: only the given recording is scored (and gets the fold index)."""
        from bss_mapper.utilities import compute_scores

        loro_params = deepcopy(params)
        loro_params["stat_params"]["test_type"] = "T-test"
        loro_recordings = recordings.copy()
        loro_recordings["hemi_ID"] = loro_recordings.groupby(["ID", "Hemi"]).ngroup()
        for column in ("scores_hat", "fold"):
            loro_recordings[column] = np.nan

        lead_results = pd.DataFrame(columns=["ID", "Hemi", "corr_coef", "p_value"])
        lead_out, recordings_out, _ = compute_scores(
            loro_params,
            loro_recordings,
            ROI,
            BENCHMARK_DATA["stat_maps_M_bench"],
            BENCHMARK_DATA["W_RFs_bench"].copy(),
            lead_results,
            fold_inx=5,
            test_records=np.array([2]),
        )

        scored = recordings_out["scores_hat"].notna()
        self.assertEqual(list(recordings_out.index[scored]), [2])
        self.assertEqual(recordings_out.loc[2, "fold"], 5)
        np.testing.assert_allclose(
            recordings_out.loc[2, "scores_hat"], BENCHMARK_DATA["scores_hat_bench"][2]
        )
        self.assertTrue(lead_out.empty)  # no per-lead correlation for one recording

    def test_lead_correlations_from_scores(self):
        from scipy.stats import spearmanr

        from bss_mapper.utilities import lead_correlations_from_scores

        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            {
                "ID": np.repeat([1, 1, 2], 5),
                "Hemi": np.repeat(["right", "left", "right"], 5),
                "signal": rng.random(15),
                "scores_hat": rng.random(15),
            }
        )
        df["hemi_ID"] = df.groupby(["ID", "Hemi"]).ngroup()
        df.loc[df["hemi_ID"] == 2, "scores_hat"] = np.nan  # unscored lead
        lead = lead_correlations_from_scores(df, "Spearman")
        self.assertEqual(len(lead), 3)
        first = df[df["hemi_ID"] == 0]
        self.assertAlmostEqual(
            lead.loc[0, "corr_coef"],
            spearmanr(first["scores_hat"], first["signal"]).statistic,
        )
        self.assertTrue(np.isnan(lead.loc[2, "corr_coef"]))

    def test_compute_scores_one_row_per_lead_with_hemi(self):
        """Each lead is scored once and labelled with its own Hemi (all modes)."""
        from bss_mapper.utilities import compute_scores

        cv_params = deepcopy(params)
        cv_params["stat_params"]["test_type"] = "T-test"
        cv_recordings = recordings.copy()
        cv_recordings["hemi_ID"] = cv_recordings.groupby(["ID", "Hemi"]).ngroup()

        def run(**kwargs):
            return compute_scores(
                cv_params,
                cv_recordings.copy(),
                ROI,
                BENCHMARK_DATA["stat_maps_M_bench"],
                BENCHMARK_DATA["W_RFs_bench"].copy(),
                pd.DataFrame(),
                **kwargs,
            )

        lead, _, _ = run()  # circular: all leads
        self.assertEqual(len(lead), 4)
        self.assertFalse(lead.duplicated(["ID", "Hemi"]).any())

        hemi_id = cv_recordings.loc[1, "hemi_ID"]  # ID 1, left
        lead, scored, _ = run(test_pts=np.array([hemi_id]), fold_inx=3)  # LOLO
        self.assertEqual(lead[["ID", "Hemi"]].values.tolist(), [[1, "left"]])
        self.assertEqual(list(scored.index[scored["fold"] == 3]), [1])

        lead, scored, _ = run(test_pts=np.array([2]), fold_inx=0, LOPO=True)
        self.assertEqual(
            sorted(lead["Hemi"].tolist()), ["left", "right"]
        )  # one row per lead of patient 2
        self.assertTrue((lead["ID"] == 2).all())
        self.assertEqual(sorted(scored.index[scored["fold"] == 0]), [2, 3])

    def test_leads_to_score_string_ids(self):
        """Held-out patients with string IDs (pandas StringArray) select only them."""
        from bss_mapper.utilities import leads_to_score

        df = pd.DataFrame(
            {
                "ID": pd.array(["sub01", "sub01", "sub02", "sub03"], dtype="string"),
                "Hemi": ["left", "right", "left", "right"],
            }
        )
        df["hemi_ID"] = df.groupby(["ID", "Hemi"]).ngroup()
        test_pts = df.loc[df["ID"] == "sub01", "ID"].unique()
        self.assertNotIsInstance(test_pts, np.ndarray)
        leads = leads_to_score(df, test_pts, fold_inx=0, LOPO=True)
        scored = pd.concat([lead for lead, _ in leads])
        self.assertEqual(sorted(scored.index), [0, 1])


if __name__ == "__main__":
    unittest.main()


def test_kfold_disables_stat_map_export(monkeypatch):
    """The stat. map export is only supported for the circular fit."""
    import pytest

    from bss_mapper.pipelines import bss_kfold

    class _Stop(Exception):
        pass

    def _stop(params):
        raise _Stop

    monkeypatch.setattr(bss_kfold, "load_recordings", _stop)
    params = {"recording_fields": {"export_stat_maps": True}}
    with pytest.warns(UserWarning, match="only supported for the circular fit"):
        with pytest.raises(_Stop):
            bss_kfold.run_biMapper_kFold_mapping(params, "all", cv_folds="LORO")
    assert params["recording_fields"]["export_stat_maps"] is False
