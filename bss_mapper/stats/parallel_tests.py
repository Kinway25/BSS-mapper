"""Statistical tests for bipolar LFP mapping (CPU and optional CuPy GPU)."""

import time

# import numpy as cp
import warnings

import nibabel as nib
import numpy as np
import statsmodels.api as sm
from joblib import Parallel, delayed
from scipy.special import stdtr
from scipy.stats import norm, rankdata, t

try:
    import cupy as cp

    _CUPY_AVAILABLE = True
except ImportError:
    # import numpy as xp
    _CUPY_AVAILABLE = False
    # warnings.warn("CuPy not found. Falling back to NumPy."
    #              "Install CuPy (e.g., pip install cupy-cudaXXX) for GPU acceleration.")


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """
    Applies the Benjamini-Hochberg (BH) procedure to control the False Discovery Rate (FDR).

    The BH procedure adjusts p-values to account for multiple comparisons,
    providing a corrected p-value that is less likely to result in a false discovery.

    Args:
        p_values (np.ndarray): A 1D NumPy array of original p-values.

    Returns:
        np.ndarray: A 1D NumPy array of adjusted p-values.
    """
    # Ensure p_values are a NumPy array
    if not isinstance(p_values, np.ndarray):
        p_values = np.array(p_values)

    # Check if p_values are valid (between 0 and 1)
    if not (np.all(p_values >= 0) and np.all(p_values <= 1)):
        print("Warning: p_values should be between 0 and 1. Adjusting invalid values.")
        p_values = np.clip(p_values, 0, 1)  # Clip values to be within [0, 1]

    n = len(p_values)
    if n == 0:
        return np.array([])

    # Sort p-values in ascending order and get their original indices
    sorted_indices = np.argsort(p_values)
    sorted_p_values = p_values[sorted_indices]

    # Calculate the BH adjusted p-values
    # Formula: p_i_adjusted = p_i * (m / rank_i)
    # where m is the total number of tests, and rank_i is the rank of the p-value
    adjusted_p_values = np.zeros_like(sorted_p_values)
    for i, p_val in enumerate(sorted_p_values):
        rank = i + 1  # Ranks are 1-based
        adjusted_p_values[i] = p_val * (n / rank)

    # Ensure monotonicity: each adjusted p-value is at least as large as the previous one
    # (when sorted by original p-value)
    # This step is crucial for the BH procedure's validity.
    for i in range(n - 2, -1, -1):
        adjusted_p_values[i] = min(adjusted_p_values[i], adjusted_p_values[i + 1])

    # Ensure adjusted p-values do not exceed 1
    adjusted_p_values = np.minimum(adjusted_p_values, 1.0)

    # Reorder adjusted p-values back to the original order
    original_order_adjusted_p_values = np.zeros_like(p_values)
    original_order_adjusted_p_values[sorted_indices] = adjusted_p_values

    return original_order_adjusted_p_values


def odds_ratios_vectorized(activ_prob_xp, outcome_xp, use_gpu: bool = False):
    """
    Calculates Odds Ratios, 95% Confidence Intervals, and p-values
    for multiple exposure likelihood vectors, using vectorized operations.
    Supports both NumPy (CPU) and CuPy (GPU) backends.

    See the method's description in Jergas et al 2023 https://doi.org/10.1101/2023.04.26.23289100

    Args:
        activ_prob_xp (xp.ndarray): A 2D array where each column represents
                                 an exposure likelihood vector.
                                 Shape: (R, N)
        outcome_xp (xp.ndarray): A 1D array of binary outcomes (0 or 1).
                              Shape: (R,)
        use_gpu (bool): If True, attempts to use CuPy for computations if available.
                        If CuPy is not available or use_gpu is False, NumPy is used.

    Returns:
        tuple: A tuple containing results on CPU NumPy arrays:
               - OR (np.ndarray): Odds Ratios for each exposure vector. Shape (N,)
               - CI95_up (np.ndarray): Upper 95% confidence interval for OR. Shape (N,)
               - CI95_low (np.ndarray): Lower 95% confidence interval for OR. Shape (N,)
               - p (np.ndarray): p-values for each OR. Shape (N,)
    """
    # --- Choose Backend (NumPy or CuPy) ---
    if use_gpu and _CUPY_AVAILABLE:
        # Use CuPy
        # Transfer data to GPU
        xp = cp
    else:
        # Use NumPy
        xp = np

    # --- Input Validation (common for both backends) ---
    if activ_prob_xp.ndim != 2:
        raise ValueError("activ_prob_xp must be a 2D array (R, N).")
    if outcome_xp.ndim != 1:
        raise ValueError("outcome_xp must be a 1D array (R,).")
    if activ_prob_xp.shape[0] != outcome_xp.shape[0]:
        raise ValueError(
            "Number of rows (R) in activ_prob_xp must match the length of outcome_xp."
        )
    if not xp.all(xp.isin(outcome_xp, xp.array([0, 1]))):
        raise ValueError("outcome_xp must contain only binary values (0 or 1).")
    if not xp.all((activ_prob_xp >= 0) & (activ_prob_xp <= 1)):
        raise ValueError(
            "activ_prob_xp values should be between 0 and 1 (likelihoods)."
        )

    R, N = activ_prob_xp.shape

    all_anti_values_xp = 1 - activ_prob_xp

    # Create boolean masks for outcome categories
    outcome_true_idx_xp = outcome_xp == 1
    outcome_false_idx_xp = outcome_xp == 0

    # --- Vectorized Contingency Table Population ---
    a_values_xp = activ_prob_xp[outcome_true_idx_xp, :].sum(axis=0)
    b_values_xp = all_anti_values_xp[outcome_true_idx_xp, :].sum(axis=0)
    c_values_xp = activ_prob_xp[outcome_false_idx_xp, :].sum(axis=0)
    d_values_xp = all_anti_values_xp[outcome_false_idx_xp, :].sum(axis=0)

    # --- Vectorized Haldane-Anscombe correction ---
    has_zero_cell_xp = (
        (a_values_xp == 0)
        | (b_values_xp == 0)
        | (c_values_xp == 0)
        | (d_values_xp == 0)
    )

    # Apply correction where needed using boolean indexing
    a_values_xp[has_zero_cell_xp] += 0.5
    b_values_xp[has_zero_cell_xp] += 0.5
    c_values_xp[has_zero_cell_xp] += 0.5
    d_values_xp[has_zero_cell_xp] += 0.5

    # --- Vectorized Odds Ratio Calculation ---
    OR_xp = xp.full(N, xp.nan, dtype=xp.float64)  # Ensure float type

    valid_or_idx_xp = (b_values_xp != 0) & (c_values_xp != 0)

    OR_xp[valid_or_idx_xp] = (
        a_values_xp[valid_or_idx_xp] * d_values_xp[valid_or_idx_xp]
    ) / (b_values_xp[valid_or_idx_xp] * c_values_xp[valid_or_idx_xp])

    or_inf_idx_xp = (b_values_xp == 0.5) & (c_values_xp != 0.5)
    OR_xp[or_inf_idx_xp] = xp.inf

    or_zero_idx_xp = (c_values_xp == 0.5) & (b_values_xp != 0.5)
    OR_xp[or_zero_idx_xp] = 0.0

    # --- Vectorized Confidence Interval (95% CI) Calculation ---
    CI95_up_xp = xp.full(N, xp.nan, dtype=xp.float64)
    CI95_low_xp = xp.full(N, xp.nan, dtype=xp.float64)

    valid_ci_idx_xp = (
        (a_values_xp > 0)
        & (b_values_xp > 0)
        & (c_values_xp > 0)
        & (d_values_xp > 0)
        & xp.isfinite(OR_xp)
        & (OR_xp > 0)
    )

    SE_log_OR_xp = xp.zeros(N, dtype=xp.float64)
    SE_log_OR_xp[valid_ci_idx_xp] = xp.sqrt(
        1 / a_values_xp[valid_ci_idx_xp]
        + 1 / b_values_xp[valid_ci_idx_xp]
        + 1 / c_values_xp[valid_ci_idx_xp]
        + 1 / d_values_xp[valid_ci_idx_xp]
    )

    log_OR_xp = xp.log(OR_xp[valid_ci_idx_xp])

    CI95_up_xp[valid_ci_idx_xp] = xp.exp(
        log_OR_xp + 1.96 * SE_log_OR_xp[valid_ci_idx_xp]
    )
    CI95_low_xp[valid_ci_idx_xp] = xp.exp(
        log_OR_xp - 1.96 * SE_log_OR_xp[valid_ci_idx_xp]
    )

    # --- Vectorized P-value Calculation ---
    p_xp = xp.full(N, xp.nan, dtype=xp.float64)

    valid_p_idx_xp = valid_ci_idx_xp & xp.isfinite(SE_log_OR_xp) & (SE_log_OR_xp != 0)

    if xp.any(valid_p_idx_xp):
        Est_valid_xp = xp.log(OR_xp[valid_p_idx_xp])
        SE_valid_xp = SE_log_OR_xp[valid_p_idx_xp]
        z_val_xp = xp.abs(Est_valid_xp / SE_valid_xp)
        p_xp[valid_p_idx_xp] = xp.exp((-0.717 * z_val_xp) - (0.416 * z_val_xp**2))

    # --- Transfer results back to CPU if CuPy was used ---
    if use_gpu and _CUPY_AVAILABLE:
        OR = OR_xp.get()
        CI95_up = CI95_up_xp.get()
        CI95_low = CI95_low_xp.get()
        p = p_xp.get()
    else:
        OR = OR_xp
        CI95_up = CI95_up_xp
        CI95_low = CI95_low_xp
        p = p_xp

    return OR, CI95_up, CI95_low, p


def covariance_test_batched_vectorized(
    weights,
    signals,
    mu0,
    use_gpu,
    stat_correction,
    n_permutations: int = 1000,
    batch_size: int = 100,
    perm_chunk: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Weighted covariance test with a permutation p-value for each row of ``weights``.

    For each row (voxel pair) only the recordings with nonzero weight ("exposed"
    recordings, n of them) enter the test. The statistic is::

        mean_nz(w * s) - mu0,   with  mu0 = mean_nz(w) * mean_nz(s),

    i.e. the (biased) sample covariance of weights and signals over the exposed
    recordings. Under H0 (signal exchangeable among exposed recordings) the
    signals are shuffled *among the exposed recordings only*, so the permutation
    distribution is centred exactly on ``mu0`` and the test is exact. Note that
    this yields the same p-values as a permutation test of Pearson's r computed
    over the exposed recordings.

    Args:
        weights (ndarray): (N, R) array (NumPy or CuPy) of pair weights.
        signals (ndarray): (R,) or (R, 1) array of recorded signals.
        mu0 (ndarray): (N,) array, mean_nz(w) * mean_nz(s) for each row.
        use_gpu (bool): Use CuPy if available.
        stat_correction (str | float): permutation p-values are computed only
            for 'uncorrected' or 'FDR'; otherwise p-values are set to 1.
        n_permutations (int): Number of permutations per row.
        batch_size (int): Rows processed per batch.
        perm_chunk (int): Permutations processed at once (bounds memory to
            batch_size * perm_chunk * R).

    Returns:
        (mean_difference, p_values) as NumPy arrays of shape (N,).
    """
    xp = cp if (use_gpu and _CUPY_AVAILABLE) else np

    if weights.ndim != 2:
        raise ValueError(
            f"Input 'weights' array must be 2-dimensional, but got {weights.ndim}-dimensional array."
        )
    if weights.shape[1] == 0:
        raise ValueError(
            "Input 'weights' array rows must contain at least one observation."
        )
    if n_permutations <= 0:
        raise ValueError("n_permutations must be a positive integer.")

    num_samples, num_observations = weights.shape
    mu0 = xp.broadcast_to(xp.asarray(mu0, dtype=float), (num_samples,))
    signals_xp = xp.asarray(signals, dtype=float).flatten()
    run_perm = stat_correction in ("FDR", "uncorrected")

    if batch_size is None or batch_size <= 0 or not run_perm:
        batch_size = num_samples

    def _to_cpu(a):
        return a.get() if xp is not np else a

    all_mean_differences = []
    all_p_values = []
    for start in range(0, num_samples, batch_size):
        sl = slice(start, min(start + batch_size, num_samples))
        w = weights[sl]
        mu0_b = mu0[sl]
        nz = w != 0
        n_nz = xp.count_nonzero(nz, axis=1)
        observed = xp.sum(w * signals_xp, axis=1) / n_nz
        obs_dev = xp.abs(observed - mu0_b)
        all_mean_differences.append(_to_cpu(observed - mu0_b))

        if not run_perm:
            all_p_values.append(np.ones(observed.shape))
            continue

        # Exposed-recording weights packed to the front of each row (zeros last).
        order = xp.argsort(~nz, axis=1, kind="stable")
        w_packed = xp.take_along_axis(w, order, axis=1)
        exceed = xp.zeros(w.shape[0], dtype=xp.int64)
        for p0 in range(0, n_permutations, perm_chunk):
            n_p = min(perm_chunk, n_permutations - p0)
            # random order of the exposed recordings (unexposed ones sorted last)
            keys = xp.random.random((w.shape[0], n_p, num_observations))
            keys[xp.broadcast_to(~nz[:, None, :], keys.shape)] = 2.0
            rand_order = xp.argsort(keys, axis=2)
            perm_signals = signals_xp[rand_order]  # (B, P, R)
            # k-th exposed weight paired with the k-th randomly drawn exposed signal;
            # entries beyond n_nz have zero weight and vanish.
            perm_stats = xp.einsum("bk,bpk->bp", w_packed, perm_signals) / n_nz[:, None]
            exceed += xp.sum(
                xp.abs(perm_stats - mu0_b[:, None]) >= obs_dev[:, None], axis=1
            )
        p_values = (exceed + 1) / (n_permutations + 1)
        all_p_values.append(_to_cpu(p_values))

    return np.concatenate(all_mean_differences), np.concatenate(all_p_values)


def weighted_one_sample_T_test_parallel(data, weights, mu0=0, n_jobs=-1):
    """
    Performs a weighted one-sample for each row of data in parallel on CPUs.

    Args:
        data: NumPy array of shape (R, 1) containing the data (recorded signals).
        weights: NumPy array of shape (N, R) containing the weights.
        mu0: Hypothesized population mean (default: 0).
        n_jobs: Number of parallel jobs to use (-1 uses all available cores).

    Returns:
        A tuple containing:
            - t_stats: NumPy array of shape (N,) containing the t-statistics for each row.
            - p_values: NumPy array of shape (N,) containing the p-values for each row.
    """

    def _single_row_t_test(row_weights, data):
        """
        Performs a weighted one-sample t-test for a single row.
        """
        weighted_mean = np.average(data, weights=row_weights)
        weighted_var = np.average((data - weighted_mean) ** 2, weights=row_weights)
        weighted_std = np.sqrt(weighted_var)
        df = np.sum(row_weights) ** 2 / np.sum(
            row_weights**2
        )  # Approximate degrees of freedom

        se = weighted_std / np.sqrt(df)
        t_stat = (weighted_mean - mu0) / se
        # t_stat = (weighted_mean - mu0) / (weighted_std / np.sqrt(np.sum(row_weights)))
        p_value = 2 * (1 - t.cdf(abs(t_stat), df))  # Two-tailed test

        return t_stat, p_value

    # Perform parallel t-tests for each row
    results = Parallel(n_jobs=n_jobs)(
        delayed(_single_row_t_test)(weights[i, :], data)
        for i in range(weights.shape[0])
    )

    t_stats = np.array([result[0] for result in results])
    p_values = np.array([result[1] for result in results])

    return t_stats, p_values


def fit_lme_random_effect(data, groups):
    """
    Estimates the random intercept (per group, e.g., hemi_ID) variance and the residual variance once,
    from the null model signal ~ 1 + (1 | group). These variance components are shared by all voxel pairs.

    Args:
        data: NumPy array of shape (R,) containing the data (recorded signals).
        groups: NumPy array of shape (R,) containing the group labels (random effect).

    Returns:
        A tuple (var_random, var_residual).
    """

    data = np.asarray(data, dtype=float)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = sm.MixedLM(
                data, np.ones((data.shape[0], 1)), groups=np.asarray(groups)
            ).fit(reml=True)
        var_random = float(np.asarray(result.cov_re)[0, 0])
        var_residual = float(result.scale)
    except Exception:
        var_random, var_residual = 0.0, float(np.var(data))

    if not np.isfinite(var_random) or var_random < 0.0:
        var_random = 0.0
    if not np.isfinite(var_residual) or var_residual <= 0.0:
        var_residual = max(float(np.var(data)), 1e-12)
    return var_random, var_residual


def lme_test_vectorized(data, weights, groups, var_random, var_residual):
    """
    Linear mixed effects test of signal ~ 1 + weight + (1 | group) for each row of weights.
    The random effect (variance components) is fixed across rows (see fit_lme_random_effect);
    only the fixed effects are estimated per row, via generalized least squares with
    V = var_residual * I + var_random * Z Z'. The statistic is the Wald z-value of the weight coefficient.

    Args:
        data: NumPy array of shape (R,) containing the data (recorded signals).
        weights: NumPy array of shape (N, R) containing the weights (fixed effect).
        groups: NumPy array of shape (R,) containing the group labels (random effect).
        var_random: random intercept variance.
        var_residual: residual variance.

    Returns:
        A tuple containing:
            - z_stats: NumPy array of shape (N,) containing the z-values of the fixed effect.
            - p_values: NumPy array of shape (N,) containing the p-values.
    """

    y = np.asarray(data, dtype=float)
    W = np.asarray(weights, dtype=float)
    _, group_idx = np.unique(np.asarray(groups), return_inverse=True)
    G = np.zeros((y.shape[0], group_idx.max() + 1))
    G[np.arange(y.shape[0]), group_idx] = 1.0

    n_g = G.sum(axis=0)
    c_g = var_random / (
        var_residual + n_g * var_random
    )  # V_g^-1 = (I - c_g 11') / var_residual
    y_g = y @ G
    Sw_g = W @ G

    s00 = (y.shape[0] - np.sum(c_g * n_g**2)) / var_residual
    s01 = (W.sum(axis=1) - Sw_g @ (c_g * n_g)) / var_residual
    s11 = (np.sum(W**2, axis=1) - (Sw_g**2) @ c_g) / var_residual
    t0 = (y.sum() - np.sum(c_g * n_g * y_g)) / var_residual
    t1 = (W @ y - Sw_g @ (c_g * y_g)) / var_residual

    det = s00 * s11 - s01**2
    valid = det > 1e-12 * np.maximum(s00 * s11, 1e-300)
    safe_det = np.where(valid, det, 1.0)
    beta1 = (s00 * t1 - s01 * t0) / safe_det
    se = np.sqrt(s00 / safe_det)

    z_stats = np.where(valid, beta1 / se, 0.0)
    p_values = np.where(valid, 2.0 * norm.sf(np.abs(z_stats)), 1.0)
    return z_stats, p_values


def correlation_random_effect_vectorized(
    data, weights, groups, var_random, var_residual, spearman=False, min_non_zeros=10
):
    """
    Row-wise correlation between weights and data that accounts for a random intercept per group
    (e.g., hemi_ID) with fixed variance components (see fit_lme_random_effect). It is the partial
    correlation of data and weight given an intercept under V = var_residual * I + var_random * Z Z',
    i.e. the correlation of the V^-1/2-whitened, GLS-centered variables. As in the plain correlation,
    zero weights are treated as missing, so each row uses its own subset of recordings.
    With var_random = 0 it reduces to the ordinary Pearson (or Spearman) correlation.

    Args:
        data: NumPy array of shape (R,) containing the data (recorded signals).
        weights: NumPy array of shape (N, R) containing the weights.
        groups: NumPy array of shape (R,) containing the group labels (random effect).
        var_random: random intercept variance.
        var_residual: residual variance.
        spearman: if True, correlate ranks (per row, over its valid entries) instead of values.
        min_non_zeros: minimal number of valid entries per row, otherwise r = NaN and p = 1.

    Returns:
        A tuple containing:
            - r_values: NumPy array of shape (N,) containing the correlations.
            - p_values: NumPy array of shape (N,) containing the two-sided p-values (t-approximation, df = n - 2).
    """

    y = np.asarray(data, dtype=float)
    W = np.asarray(weights, dtype=float)
    valid = W != 0
    n_valid = valid.sum(axis=1)

    if spearman:
        W = np.where(
            valid, rankdata(np.where(valid, W, np.nan), axis=1, nan_policy="omit"), 0.0
        )
        Y = np.where(
            valid,
            rankdata(np.where(valid, y[None, :], np.nan), axis=1, nan_policy="omit"),
            0.0,
        )
    else:
        Y = np.where(valid, y[None, :], 0.0)

    _, group_idx = np.unique(np.asarray(groups), return_inverse=True)
    G = np.zeros((y.shape[0], group_idx.max() + 1))
    G[np.arange(y.shape[0]), group_idx] = 1.0

    n_g = valid.astype(float) @ G
    c_g = var_random / (var_residual + n_g * var_random)
    Sw_g = W @ G
    Sy_g = Y @ G

    # inner products a' V^-1 b are computed up to the common 1/var_residual factor, which cancels in r
    s11 = n_valid - np.sum(c_g * n_g**2, axis=1)
    s1w = Sw_g.sum(axis=1) - np.sum(c_g * n_g * Sw_g, axis=1)
    s1y = Sy_g.sum(axis=1) - np.sum(c_g * n_g * Sy_g, axis=1)
    sww = np.sum(W**2, axis=1) - np.sum(c_g * Sw_g**2, axis=1)
    syy = np.sum(Y**2, axis=1) - np.sum(c_g * Sy_g**2, axis=1)
    swy = np.sum(W * Y, axis=1) - np.sum(c_g * Sw_g * Sy_g, axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        cww = sww - s1w**2 / s11
        cyy = syy - s1y**2 / s11
        cwy = swy - s1w * s1y / s11
        r = cwy / np.sqrt(cww * cyy)

    bad = (
        (n_valid < min_non_zeros)
        | ~np.isfinite(r)
        | (cww <= 1e-12 * np.abs(sww))
        | (cyy <= 1e-12 * np.abs(syy))
    )
    r = np.where(bad, np.nan, np.clip(r, -1.0, 1.0))

    p_values = np.ones_like(r)
    df = n_valid.astype(float) - 2.0
    ok = ~np.isnan(r) & (df > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = r[ok] * np.sqrt(df[ok] / (1.0 - r[ok] ** 2))
    p_values[ok] = 2.0 * stdtr(df[ok], -np.abs(t_stat))
    return r, p_values


def covariance_test(weights, signals, mu0, stat_correction, n_permutations: int = 1000):
    """CPU covariance test; see :func:`covariance_test_batched_vectorized`."""
    return covariance_test_batched_vectorized(
        weights, signals, mu0, False, stat_correction, n_permutations=n_permutations
    )


def weighted_one_sample_T_test_vectorized(data_gpu, weights_gpu, mu0=0):
    """
    Performs a weighted one-sample test for each row of data in parallel using CuPy.

    Args:
        data_gpu: CuPy array of shape (R, 1) containing the data.
        weights_gpu: CuPy array of shape (N, R) containing the weights.
        mu0: Hypothesized population mean (default: 0).

    Returns:
        A tuple containing:
            - t_stats: NumPy array of shape (N,) containing the t-statistics for each row (if T-test).
            - p_values: NumPy array of shape (N,) containing the p-values for each row (if T-test).
    """

    xp = cp

    # Ensure data_gpu is 1D for averaging with weights
    data_flat = data_gpu.flatten()

    weighted_means = xp.array([xp.average(data_flat, weights=w) for w in weights_gpu])
    weighted_variances = xp.array(
        [
            xp.average((data_flat - wm) ** 2, weights=w)
            for wm, w in zip(weighted_means, weights_gpu)
        ]
    )
    weighted_stds = xp.sqrt(weighted_variances)

    # Kish effective sample size, used both for the standard error and as the
    # approximate degrees of freedom (consistent with the CPU implementation).
    # NOTE: sum(w) is not a valid n here, since weights are normalized to sum to 1.
    df = xp.sum(weights_gpu, axis=1) ** 2 / xp.sum(weights_gpu**2, axis=1)
    t_stats_gpu = (weighted_means - mu0) / (weighted_stds / xp.sqrt(df))

    t_stats_cpu = t_stats_gpu.get()
    df_cpu = df.get()
    p_values_cpu = 2 * (1 - t.cdf(np.abs(t_stats_cpu), df_cpu))
    # p_values_cpu = np.ones(df_cpu.shape)

    return t_stats_cpu, p_values_cpu


def weighted_difference_test_gpu(data_gpu, weights_gpu, eps=1e-12):
    """
    Computes a weighted difference test for dependent weight partitions
    using simple weighted linear regression on GPU, ignoring zero-weight (uninformed) samples.

    Args:
        data_gpu: CuPy array of shape (R,) or (R, 1) - shared signal vector.
        weights_gpu: CuPy array of shape (N, R) - N sets of weights w_i.
        eps: Small stability constant to prevent division by zero.

    Returns:
        t_stats: NumPy array of shape (N,)
        p_values: NumPy array of shape (N,)
    """
    xp = cp
    y = data_gpu.flatten()  # Shape: (R,)
    W = weights_gpu  # Shape: (N, R)

    # 1. Calculate non-zero sample sizes / effective sample size per row
    # Count strictly non-zero weights per row for exact degrees of freedom
    nonzero_counts = xp.sum(W > eps, axis=1)  # Shape: (N,)

    # 2. Compute weighted means of x (weights w) and y for each of the N tests
    sum_w = xp.sum(W, axis=1)  # (N,)
    mean_w = xp.mean(W, axis=1)  # (N,)
    mean_y = xp.sum(W * y, axis=1) / xp.maximum(sum_w, eps)  # (N,)

    # 3. Compute slope (beta_1) for each row in parallel
    w_centered = W - mean_w[:, None]  # (N, R)
    y_centered = y - mean_y[:, None]  # (N, R)

    numerator = xp.sum(W * w_centered * y_centered, axis=1)
    denominator = xp.sum(W * (w_centered**2), axis=1)

    beta_1 = numerator / xp.maximum(denominator, eps)  # (N,)

    # 4. Residuals & Residual Variance
    beta_0 = mean_y - beta_1 * mean_w  # (N,)
    y_pred = beta_0[:, None] + beta_1[:, None] * W  # (N, R)
    residuals = y - y_pred  # (N, R)

    # Per-row degrees of freedom based on actual informed observations
    df_gpu = nonzero_counts - 2  # (N,)
    df_gpu = xp.maximum(df_gpu, 1)  # Clamp at 1 to prevent invalid df

    # Residual Variance (sigma^2) divided by effective degrees of freedom
    s_sq = xp.sum(W * (residuals**2), axis=1) / xp.maximum(sum_w - 2, eps)

    # Standard Error of beta_1
    se_beta_1 = xp.sqrt(s_sq / xp.maximum(denominator, eps))

    # 5. T-Statistic
    t_stats_gpu = beta_1 / xp.maximum(se_beta_1, eps)

    # 6. Move to CPU for per-row p-value calculation using dynamic df
    t_stats_cpu = t_stats_gpu.get()
    df_cpu = df_gpu.get()

    # Calculate p-value with array-valued degrees of freedom
    p_values_cpu = 2 * (1 - t.cdf(np.abs(t_stats_cpu), df_cpu))

    return t_stats_cpu, p_values_cpu


def sample_stat_maps(ROI, recording_range, stat_maps_M, W_RF_split_above_N, use_gpu):
    """
    Sample T-maps by recording fields

    Args:
        ROI: a RegionOfInterest instance
        recording_range: range, recordings to sample
        stat_maps_M: NumPy array of shape (M,M), 4-D statistical map.
        W_RF_split_above_N: NumPy array of shape (M,R,2) containing the recording fields in the truncated space across voxels, recordings and channel parts
        use_gpu (bool): If True, attempts to use CuPy for computations if available.
                        If CuPy is not available or use_gpu is False, NumPy is used.

    Returns:
        Tuple of 4D numpy arrays:
        (stat_map_full_4D_space_RFI_RFII, stat_map_full_4D_space_RFII_RFI,
         stat_map_full_4D_space_RFI, stat_map_full_4D_space_RFII)
    """

    num_voxels = ROI.number_of_voxels
    num_records = len(recording_range)
    vox_flat_above_N = ROI.vox_flat_above_N

    stat_map_full_4D_space_RFI_RFII = np.full((*num_voxels, num_records), np.nan)
    stat_map_full_4D_space_RFII_RFI = np.full((*num_voxels, num_records), np.nan)
    stat_map_full_4D_space_RFI = np.full((*num_voxels, num_records), np.nan)
    stat_map_full_4D_space_RFII = np.full((*num_voxels, num_records), np.nan)

    if use_gpu:

        def get_func(x):
            return x.get()

        xp = cp
    else:
        xp = np

        def get_func(x):
            return x

    stat_maps_M = xp.nan_to_num(
        stat_maps_M, 0.0
    )  # otherwise nan values in stat_maps_M will propagate to the final maps
    full_space_shape = ROI.number_of_voxels.prod()

    for loc_ind, record_i in enumerate(recording_range):
        stat_map_full_space_RFI = xp.full(full_space_shape, np.nan)
        stat_map_full_space_RFII = xp.full(full_space_shape, np.nan)
        stat_map_full_space_RFI_RFII = xp.full(full_space_shape, np.nan)
        stat_map_full_space_RFII_RFI = xp.full(full_space_shape, np.nan)

        stat_map_full_space_RFI[vox_flat_above_N] = xp.matmul(
            stat_maps_M.T, W_RF_split_above_N[:, record_i, 0]
        )
        stat_map_full_space_RFII[vox_flat_above_N] = xp.matmul(
            stat_maps_M.T, W_RF_split_above_N[:, record_i, 1]
        )

        WI_WII_on_T = xp.multiply(
            stat_map_full_space_RFI[vox_flat_above_N],
            W_RF_split_above_N[:, record_i, 1],
        )
        WII_WI_on_T = xp.multiply(
            stat_map_full_space_RFII[vox_flat_above_N],
            W_RF_split_above_N[:, record_i, 0],
        )

        stat_map_full_space_RFI_RFII[vox_flat_above_N] = WI_WII_on_T
        stat_map_full_space_RFII_RFI[vox_flat_above_N] = WII_WI_on_T

        stat_map_full_4D_space_RFI[:, :, :, loc_ind] = np.reshape(
            get_func(stat_map_full_space_RFI), num_voxels
        )
        stat_map_full_4D_space_RFII[:, :, :, loc_ind] = np.reshape(
            get_func(stat_map_full_space_RFII), num_voxels
        )
        stat_map_full_4D_space_RFI_RFII[:, :, :, loc_ind] = np.reshape(
            get_func(stat_map_full_space_RFI_RFII), num_voxels
        )
        stat_map_full_4D_space_RFII_RFI[:, :, :, loc_ind] = np.reshape(
            get_func(stat_map_full_space_RFII_RFI), num_voxels
        )

    return (
        stat_map_full_4D_space_RFI_RFII,
        stat_map_full_4D_space_RFII_RFI,
        stat_map_full_4D_space_RFI,
        stat_map_full_4D_space_RFII,
    )


def normalize_rows_0_1(arr, use_gpu=False):
    """
    Normalizes each row of a 2D NumPy or CuPy array to a range between 0 and 1 (inclusive).

    The normalization formula used is: (x - min) / (max - min).
    If max == min for a row, all elements in that row will become 0.

    Args:
        arr (np.ndarray | cp.ndarray): A 2D NumPy or CuPy array.
        use_gpu (bool): If True, attempts to use CuPy for computations if available.
                        If CuPy is not available or use_gpu is False, NumPy is used.

    Returns:
        np.ndarray | cp.ndarray: A new 2D array (NumPy or CuPy, matching input type)
                                  with each row normalized between 0 and 1.

    Raises:
        ValueError: If the input array is not 2-dimensional.
        TypeError: If the input array is neither a NumPy nor a CuPy array.
    """
    # Determine which library to use based on the input array type
    if use_gpu:
        xp = cp
    else:
        xp = np

    # Validate array dimensions
    if arr.ndim != 2:
        raise ValueError(
            f"Input array must be 2-dimensional, but got {arr.ndim}-dimensional array."
        )

    # Handle empty array case
    if arr.size == 0:
        # Return an empty 2D array specific to the determined library
        return xp.array([[]], dtype=arr.dtype)

    # Calculate the minimum value for each row
    min_vals = xp.min(arr, axis=1, keepdims=True)

    # Calculate the maximum value for each row
    max_vals = xp.max(arr, axis=1, keepdims=True)

    # Calculate the range (max - min) for each row
    ranges = max_vals - min_vals

    # Create a copy of the array to store normalized values
    # Ensure float type for division to avoid integer division issues
    normalized_arr = xp.copy(arr).astype(float)

    # Handle rows where max_val == min_val to avoid division by zero
    zero_range_rows = (ranges == 0).flatten()

    if xp.any(zero_range_rows):
        # Set all elements in these specific rows to 0.0
        normalized_arr[zero_range_rows, :] = 0.0
        # Temporarily set the range to 1.0 for these rows to avoid NaN during division
        # This only affects the division, but the numerator will be 0, so the result remains 0.
        ranges[zero_range_rows] = 1.0

    # Apply the min-max normalization formula
    normalized_arr = (arr - min_vals) / ranges

    return normalized_arr


def normalize_rows_by_sum(arr, use_gpu=False):
    """
    Normalizes each row of a 2D NumPy array by the sum of its elements.

    Parameters:
    arr (np.ndarray): A 2D NumPy array.
    use_gpu (bool): If True, attempts to use CuPy for computations if available.
                    If CuPy is not available or use_gpu is False, NumPy is used.

    Returns:
    np.ndarray: A new array with each row normalized. Rows with a sum of zero
                will remain unchanged to prevent division by zero errors.
    """

    if use_gpu:
        xp = cp
    else:
        xp = np

    # Calculate the sum of each row along axis 1.
    # The keepdims=True argument ensures the shape is (num_rows, 1),
    # which allows for correct broadcasting during division.
    row_sums = arr.sum(axis=1, keepdims=True)

    # To prevent division by zero errors, we replace any zero sums with 1.
    # This ensures that rows which already sum to zero are not altered.
    # The where clause is crucial here.
    row_sums_safe = xp.where(row_sums == 0, 1, row_sums)

    # Perform element-wise division. The NumPy broadcasting rules
    # automatically apply each row's sum to all elements in that row.
    normalized_arr = arr / row_sums_safe

    return normalized_arr


def count_unique_with_tolerance(arr, tolerance, use_gpu=False) -> int:
    """
    Counts the number of unique entries in a NumPy array with a given tolerance.

    The function first sorts the array to group similar values together.
    It then iterates through the sorted array, using np.isclose() to check
    if adjacent elements are within the specified tolerance of each other.
    If an element is not close to the previous one, it is counted as a
    new unique entry.

    Args:
        arr (np.ndarray): The input NumPy array.
        tolerance (float): The absolute tolerance for determining uniqueness.
                           Entries with a difference less than or equal to this
                           value will be considered the same.

    Returns:
        int: The number of unique entries with the given tolerance.
    """

    if use_gpu:
        xp = cp
    else:
        xp = np

    if len(arr) == 0:
        return 0

    # Sort the array to group similar values together
    sorted_arr = xp.sort(arr)

    # Initialize the count of unique entries. The first element is always unique.
    unique_count = 1

    # Iterate through the sorted array from the second element
    for i in range(1, len(sorted_arr)):
        # Check if the current element is close to the previous one with the given tolerance
        if not xp.isclose(sorted_arr[i], sorted_arr[i - 1], atol=tolerance):
            # If it's not close, it means we have a new unique entry
            unique_count += 1

    return unique_count


def _bh_threshold(p_values: np.ndarray, alpha: float) -> float:
    """Benjamini-Hochberg cut-off: reject H0 for all p <= returned value (-1 if none)."""
    m = p_values.size
    if m == 0:
        return -1.0
    p_sorted = np.sort(p_values)
    below = np.nonzero(p_sorted <= alpha * np.arange(1, m + 1) / m)[0]
    return float(p_sorted[below[-1]]) if below.size else -1.0


def _threshold_and_mirror_stat_maps(stat_maps_M, fill_value, alpha, fdr):
    """
    Finalize the (M, M) stat map in place.

    On input, the upper triangle (incl. diagonal) holds raw statistics and, if
    ``alpha`` is given, the strict lower triangle holds the p-values of the
    tested pairs (NaN for untested pairs). Pairs with p > threshold are set to
    ``fill_value``, where the threshold is ``alpha`` (uncorrected) or the
    Benjamini-Hochberg cut-off computed once over *all* tested voxel pairs
    (``fdr=True``). Untested pairs and the diagonal are set to ``fill_value``,
    and the upper triangle is mirrored to the lower one.
    """
    xp = cp if (_CUPY_AVAILABLE and isinstance(stat_maps_M, cp.ndarray)) else np
    M = stat_maps_M.shape[0]

    p_threshold = alpha
    if alpha is not None and fdr:
        p_all = []
        for i in range(M - 1):
            col = stat_maps_M[i + 1 :, i]
            p_col = col[~xp.isnan(col)]
            p_all.append(p_col.get() if xp is not np else p_col)
        p_all = np.concatenate(p_all) if p_all else np.empty(0)
        p_threshold = _bh_threshold(p_all, alpha)

    for i in range(M):
        row = stat_maps_M[i, i + 1 :]
        if alpha is not None:
            p_col = stat_maps_M[i + 1 :, i]
            # NaN p-values (untested) also fail the comparison
            row[~(p_col <= p_threshold)] = fill_value
        row[xp.isnan(row)] = fill_value
        stat_maps_M[i + 1 :, i] = row
        stat_maps_M[i, i] = fill_value


def compute_stat_maps(recordings, ROI, W_RFs, params):
    """
    Computes voxel-wise referenced stat. maps on a truncated space

    Args:
        recordings: pandas dataframe with R entries that describe recorded data.
        ROI: a RegionOfInterest instance
        W_RFs: NumPy array of shape (N,R,2) containing the recording fields across voxels, recordings and channel parts
        params: dict, input parameters

    Returns:
        A tuple containing:
            - NumPy array of shape (M,M), a 4-D statistical map.
    """

    if params["processing"]["GPU_processing"]:
        if not _CUPY_AVAILABLE:
            warnings.warn(
                "GPU_processing is enabled, but CuPy is not installed; "
                "GPU processing cannot run. Install a CuPy build compatible "
                "with your CUDA setup.",
                RuntimeWarning,
                stacklevel=2,
            )
            raise ImportError(
                "GPU_processing requires CuPy and a compatible CUDA setup."
            )
        xp = cp  # Replace cupy with numpy for testing, fix later
        W_RFs_M = xp.array(W_RFs[ROI.vox_flat_above_N, :, :])
    else:
        xp = np
        W_RFs_M = W_RFs[ROI.vox_flat_above_N, :, :]

    # Value for untested / non-significant voxel pairs. For odds ratios the null
    # is 1 (not 0), so these pairs are left undefined (NaN) instead.
    fill_value = np.nan if params["stat_params"]["test_type"] == "Odds Ratio" else 0.0
    stat_correction = params["stat_params"]["stat. correction"]
    p_thresholding = stat_correction in ("uncorrected", "FDR")

    # During the loop, the upper triangle holds the raw statistics of the tested
    # pairs and the lower triangle their p-values (NaN = untested). Thresholding
    # (map-wide FDR) and mirroring are done after the loop.
    stat_maps_M = xp.full([W_RFs_M.shape[0], W_RFs_M.shape[0]], np.nan, float)

    signal = xp.array(recordings["signal"])
    corr_random_effect = params["stat_params"]["test_type"] == "Correlation" and params[
        "stat_params"
    ].get("random_effect", False)
    if params["stat_params"]["test_type"] == "LME" or corr_random_effect:
        if "hemi_ID" in recordings.columns:
            lme_groups = np.asarray(recordings["hemi_ID"])
        else:
            lme_groups = recordings.groupby(["ID", "Hemi"]).ngroup().to_numpy()
        signal_cpu = np.asarray(recordings["signal"], dtype=float)
        # random effect is estimated once for all voxel pairs (on the rank scale for Spearman)
        if corr_random_effect and params["stat_params"]["test_against"] == "Spearman":
            lme_var_random, lme_var_residual = fit_lme_random_effect(
                rankdata(signal_cpu), lme_groups
            )
        else:
            lme_var_random, lme_var_residual = fit_lme_random_effect(
                signal_cpu, lme_groups
            )

    mu0 = (
        np.mean(recordings["signal"])
        if (
            params["stat_params"]["test_against"] == "Average"
            or params["stat_params"]["test_type"] == "Covariance"
        )
        else 0.0
    )

    tic = time.perf_counter()
    for vox_i in range(ROI.vox_flat_above_N.shape[0]):
        wI_WII = W_RFs_M[:, :, 1] * W_RFs_M[vox_i, :, 0]
        wII_WI = W_RFs_M[:, :, 0] * W_RFs_M[vox_i, :, 1]

        # these voxel pairs were already computed
        wI_WII[:vox_i, :] = 0.0
        wII_WI[:vox_i, :] = 0.0

        # only do tests on voxels with sufficiently high recordings fields
        w_W = xp.maximum(wI_WII, wII_WI)
        # Nmap = xp.sum(w_W != 0.0 ,axis=1)

        mask = (
            w_W
            >= params["Nmap_thresholding"]["weightThreshold"]
            * params["threshold_factor"]
        )
        Nmap = np.sum(mask, axis=1)

        w_W[params["Nmap_thresholding"]["NmapThreshold"] * w_W.shape[1] > Nmap, :] = 0.0
        nonempty = xp.nansum(w_W, axis=1) > 0
        idx_W_RF_qualified = xp.nonzero(nonempty)[0]

        # also drop voxels exposed only to low signal recordings
        signal_check = signal >= xp.max(signal) / 100.0
        masked_check = w_W[idx_W_RF_qualified, :] * signal_check

        mask = w_W[idx_W_RF_qualified, :] != 0

        # skip voxels with non-zero weights only for the same signal values (zero variance case)
        masked_signal = xp.where(mask, signal, xp.nan)
        var_raw = xp.nanvar(masked_signal, axis=1, keepdims=True)
        has_variance = var_raw.astype(bool)
        has_mask_match = xp.any(masked_check, axis=1, keepdims=True)
        signal_qualified = xp.logical_and(has_variance, has_mask_match)

        if signal_qualified.shape[1] > 0:
            signal_qualified = signal_qualified[
                :, 0
            ]  # This effectively squeezes axis 1 safely
        else:
            signal_qualified = signal_qualified.flatten()

        signal_qualified = signal_qualified.astype(bool)
        if signal_qualified.any():
            valsin = w_W[idx_W_RF_qualified[signal_qualified], :]
        else:
            # Handle the case where no signals are qualified to avoid indexing errors
            valsin = xp.array([]).reshape(0, w_W.shape[1])

        if valsin.size != 0:
            # normalize weights to avoid inflation of T-values
            # valsin = normalize_rows_0_1(valsin,use_gpu=params['processing']['GPU_processing'])
            valsin = normalize_rows_by_sum(
                valsin, use_gpu=params["processing"]["GPU_processing"]
            )
            ref_W_RF = xp.sum(valsin, 1)

            mu0_vector = (
                xp.ones(valsin.shape[0]) * mu0
                if params["stat_params"]["test_type"] == "T-test"
                else None
            )

            if params["stat_params"]["test_type"] == "Covariance":
                nonzero_mask = valsin != 0
                valsin_sum = xp.sum(valsin, axis=1)
                count_nonzero_valsin = xp.count_nonzero(nonzero_mask, axis=1)
                valsin_nonzero_averages = xp.true_divide(
                    valsin_sum, count_nonzero_valsin
                )

                signal_selected = nonzero_mask * signal
                sum_signal_selected = xp.sum(signal_selected, axis=1)
                signal_nonzero_averages = xp.true_divide(
                    sum_signal_selected, count_nonzero_valsin
                )
                mu0_vector = valsin_nonzero_averages * signal_nonzero_averages

            if params["stat_params"]["test_type"] == "Odds Ratio":
                stats, _, _, p_values = odds_ratios_vectorized(
                    valsin.T, signal, params["processing"]["GPU_processing"]
                )
            elif (
                params["stat_params"]["test_type"] == "Correlation"
                and corr_random_effect
            ):
                valsin_cpu = (
                    valsin.get() if params["processing"]["GPU_processing"] else valsin
                )
                stats, p_values = correlation_random_effect_vectorized(
                    signal_cpu,
                    valsin_cpu,
                    lme_groups,
                    lme_var_random,
                    lme_var_residual,
                    spearman=params["stat_params"]["test_against"] == "Spearman",
                )
            elif params["stat_params"]["test_type"] == "Correlation":
                if params["processing"]["GPU_processing"]:
                    from bss_mapper.stats.correlations_gpu import (
                        pearson_correlation_cupy,
                        spearman_correlation_cupy,
                    )

                    if params["stat_params"]["test_against"] == "Spearman":
                        r_values, p_values = spearman_correlation_cupy(valsin, signal)
                    else:
                        r_values, p_values = pearson_correlation_cupy(valsin, signal)

                    stats = np.array(r_values.get())
                    p_values = np.array(p_values.get())
                else:
                    from bss_mapper.stats.correlations_cpu import (
                        pearson_correlation_cpu,
                        spearman_correlation_cpu,
                    )

                    if params["stat_params"]["test_against"] == "Spearman":
                        r_values, p_values = spearman_correlation_cpu(valsin, signal)
                    else:
                        r_values, p_values = pearson_correlation_cpu(valsin, signal)
                    stats = r_values

            elif params["stat_params"]["test_type"] == "T-test":
                if params["processing"]["GPU_processing"]:
                    # stats, p_values = weighted_difference_test_gpu(signal,valsin)
                    stats, p_values = weighted_one_sample_T_test_vectorized(
                        signal, valsin, mu0_vector
                    )
                else:
                    stats, p_values = weighted_one_sample_T_test_parallel(
                        signal, valsin, mu0
                    )
            elif params["stat_params"]["test_type"] == "LME":
                valsin_cpu = (
                    valsin.get() if params["processing"]["GPU_processing"] else valsin
                )
                stats, p_values = lme_test_vectorized(
                    signal_cpu, valsin_cpu, lme_groups, lme_var_random, lme_var_residual
                )
            elif params["stat_params"]["test_type"] == "Covariance":
                if params["processing"]["GPU_processing"]:
                    stats, p_values = covariance_test_batched_vectorized(
                        valsin,
                        signal,
                        mu0_vector,
                        params["processing"]["GPU_processing"],
                        params["stat_params"]["stat. correction"],
                        n_permutations=1000,
                        batch_size=100,
                    )
                    stats = stats / ref_W_RF.get()
                else:
                    stats, p_values = covariance_test(
                        valsin,
                        signal,
                        mu0_vector,
                        params["stat_params"]["stat. correction"],
                        n_permutations=1000,
                    )
                    stats = stats / ref_W_RF
            else:
                print(params["stat_params"]["test_type"], "is currently not supported")
                raise SystemExit()

            stats = xp.asarray(stats, dtype=float)
            if isinstance(stat_correction, float):
                stats[(stats < stat_correction) & (stats > -1 * stat_correction)] = (
                    fill_value
                )
            elif stat_correction and not p_thresholding:
                print("Unrecognized stat. correction")
                raise SystemExit

            tested = idx_W_RF_qualified[signal_qualified]
            stat_maps_M[vox_i, tested] = stats
            if p_thresholding:
                p_values = xp.asarray(p_values, dtype=float)
                off_diag = tested != vox_i
                stat_maps_M[tested[off_diag], vox_i] = p_values[off_diag]

        if (
            params["stat_params"]["test_type"] in ("Covariance", "T-test", "LME")
            and vox_i % 5000 == 0
            and vox_i != 0
        ):
            toc = time.perf_counter()
            print(f"Batch of 5000 in {toc - tic:0.4f} seconds")
            tic = time.perf_counter()

    _threshold_and_mirror_stat_maps(
        stat_maps_M,
        fill_value,
        params["stat_params"]["alpha"] if p_thresholding else None,
        fdr=stat_correction == "FDR",
    )

    if params["recording_fields"]["export_weighted_maps"]:
        export_weighted_stat_maps(ROI, stat_maps_M, W_RFs_M, params)

    if params["recording_fields"]["export_stat_maps"]:
        export_stat_maps(ROI, stat_maps_M, params)

    return stat_maps_M


def export_weighted_stat_maps(ROI, stat_maps_M, W_RF_split_above_N, params):

    tic = time.perf_counter()

    if params["recording_fields"]["recording_range"] is None:
        # export all recordings if no specific range is provided
        recording_range = range(W_RF_split_above_N.shape[1])
    else:
        recording_range = params["recording_fields"]["recording_range"]

    # sample the T-maps
    (
        stat_map_full_4D_space_RFI_RFII,
        stat_map_full_4D_space_RFII_RFI,
        stat_map_full_4D_space_RFI,
        stat_map_full_4D_space_RFII,
    ) = sample_stat_maps(
        ROI,
        recording_range,
        stat_maps_M,
        W_RF_split_above_N,
        params["processing"]["GPU_processing"],
    )

    img = nib.nifti1.Nifti1Image(stat_map_full_4D_space_RFI_RFII, ROI.affine)
    nib.save(
        img,
        params["stat_params"]["test_type"]
        + "_map_weighted_RFI_RFII_r_"
        + str(recording_range[0])
        + "_"
        + str(recording_range[-1])
        + ".nii",
    )

    img = nib.nifti1.Nifti1Image(stat_map_full_4D_space_RFII_RFI, ROI.affine)
    nib.save(
        img,
        params["stat_params"]["test_type"]
        + "_map_weighted_RFII_RFI_r_"
        + str(recording_range[0])
        + "_"
        + str(recording_range[-1])
        + ".nii",
    )

    img = nib.nifti1.Nifti1Image(stat_map_full_4D_space_RFI, ROI.affine)
    nib.save(
        img,
        params["stat_params"]["test_type"]
        + "_map_weighted_RFI_r_"
        + str(recording_range[0])
        + "_"
        + str(recording_range[-1])
        + ".nii",
    )

    img = nib.nifti1.Nifti1Image(stat_map_full_4D_space_RFII, ROI.affine)
    nib.save(
        img,
        params["stat_params"]["test_type"]
        + "_map_weighted_RFII_r_"
        + str(recording_range[0])
        + "_"
        + str(recording_range[-1])
        + ".nii",
    )

    toc = time.perf_counter()
    print(f"Exported weighted maps in {toc - tic:0.4f} seconds")

    # if params['processing']['GPU_processing']:
    #     truncated_space_Cmap = truncated_space_Cmap.get()
    # Cmap_full_space = np.full([ROI.number_of_voxels.prod()],np.nan)
    # Cmap_full_space[ROI.vox_flat_above_N] = truncated_space_Cmap
    # Cmap_full_3D_space = np.reshape(Cmap_full_space,[ROI.number_of_voxels[0],ROI.number_of_voxels[1],ROI.number_of_voxels[2]])
    # img = nib.nifti1.Nifti1Image(Cmap_full_3D_space, ROI.affine)
    # nib.save(img, params['recording_type'] + '_' + params['stat_params']['test_type'] + '_Cmap.nii')


def _reference_voxel_range(ROI):
    """Reference voxels (indices into ``ROI.vox_flat_above_N``) for the stat. map export.

    The subset lies in the sagittal slice with the most analyzed voxels and spans
    the y-z bounding box of the analyzed voxels in that slice. It is derived from
    the ROI's own voxel grid, so it is valid for configured, automatically defined
    (``auto_ROI``) and imported (``template_RF_nii``) ROIs alike.

    Returns:
        range over the positions in ``ROI.vox_flat_above_N`` (sorted flat indices)
    """
    vox_flat = np.asarray(ROI.vox_flat_above_N)
    ix, iy, iz = np.unravel_index(vox_flat, ROI.number_of_voxels)

    # sagittal slice covering most of the analyzed voxels
    x_values, counts = np.unique(ix, return_counts=True)
    x0 = x_values[np.argmax(counts)]
    in_slice = ix == x0

    corner_1 = (x0, iy[in_slice].min(), iz[in_slice].min())
    corner_2 = (x0, iy[in_slice].max(), iz[in_slice].max())
    flat_vx1 = np.ravel_multi_index(corner_1, ROI.number_of_voxels)
    flat_vx2 = np.ravel_multi_index(corner_2, ROI.number_of_voxels)

    # analyzed voxels between the two corners in flat (C) order
    min_index = np.searchsorted(vox_flat, flat_vx1, side="left")
    max_index = np.searchsorted(vox_flat, flat_vx2, side="right") - 1
    return range(min_index, max_index + 1)


def export_stat_maps(ROI, stat_maps_M, params):

    if params["processing"]["GPU_processing"]:
        xp = cp  # Replace cupy with numpy for testing, fix later
    else:
        xp = np

    tic = time.perf_counter()

    ref_vox_range = _reference_voxel_range(ROI)

    stat_maps_M_cutout = stat_maps_M.copy()
    np.fill_diagonal(
        stat_maps_M_cutout, np.nan
    )  # no reference for the voxel onto itself

    stat_map_full_space = xp.full(
        [len(ref_vox_range), ROI.number_of_voxels.prod()], xp.nan
    )

    if params["processing"]["GPU_processing"]:
        stat_map_full_space[:, ROI.vox_flat_above_N] = stat_maps_M_cutout[
            ref_vox_range, :
        ]
        stat_map_full_4D_space = np.reshape(
            stat_map_full_space.get(),
            [
                len(ref_vox_range),
                ROI.number_of_voxels[0],
                ROI.number_of_voxels[1],
                ROI.number_of_voxels[2],
            ],
        )
    else:
        stat_map_full_space[:, ROI.vox_flat_above_N] = stat_maps_M_cutout[
            ref_vox_range, :
        ]
        stat_map_full_4D_space = np.reshape(
            stat_map_full_space,
            [
                len(ref_vox_range),
                ROI.number_of_voxels[0],
                ROI.number_of_voxels[1],
                ROI.number_of_voxels[2],
            ],
        )

    print(np.nanmin(stat_map_full_4D_space))
    img = nib.nifti1.Nifti1Image(np.moveaxis(stat_map_full_4D_space, 0, -1), ROI.affine)
    nib.save(
        img,
        params["recording_type"]
        + "_"
        + params["stat_params"]["test_type"]
        + "_map_ref_vox_"
        + str(ref_vox_range[0])
        + "_"
        + str(ref_vox_range[-1])
        + ".nii",
    )

    toc = time.perf_counter()

    # export the full 4-D stat map in a binary format (npy)
    if params["processing"]["GPU_processing"]:
        stat_map_full_M_space = cp.full(
            [len(ROI.vox_flat_above_N), ROI.number_of_voxels.prod()], cp.nan
        )
        stat_map_full_M_space[:, ROI.vox_flat_above_N] = stat_maps_M_cutout
        stat_map_full_4D_M_space = np.reshape(
            stat_map_full_M_space.get(),
            [
                len(ROI.vox_flat_above_N),
                ROI.number_of_voxels[0],
                ROI.number_of_voxels[1],
                ROI.number_of_voxels[2],
            ],
        )
    else:
        stat_map_full_M_space = np.full(
            [len(ROI.vox_flat_above_N), ROI.number_of_voxels.prod()], np.nan
        )
        stat_map_full_M_space[:, ROI.vox_flat_above_N] = stat_maps_M_cutout

        # stat_map_full_M_space = np.nan_to_num(stat_map_full_M_space)
        # all_indices = np.arange(stat_map_full_M_space.shape[1])
        # not_in_M = ~np.isin(all_indices,ROI.vox_flat_above_N)
        # print(np.sum(stat_map_full_M_space[:,not_in_M]))

        stat_map_full_4D_M_space = np.reshape(
            stat_map_full_M_space,
            [
                len(ROI.vox_flat_above_N),
                ROI.number_of_voxels[0],
                ROI.number_of_voxels[1],
                ROI.number_of_voxels[2],
            ],
        )

    np.savez_compressed(
        params["recording_type"]
        + "_"
        + params["stat_params"]["test_type"]
        + "_"
        + str(params["Nmap_thresholding"]["NmapThreshold"])
        + "_"
        + str(params["threshold_factor"])
        + "_map_full_4D.npz",
        stat_map=np.moveaxis(stat_map_full_4D_M_space, 0, -1),
    )

    print(f"Exported stat maps in {toc - tic:0.4f} seconds")
