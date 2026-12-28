"""Pearson and Spearman correlations of matrix rows against a vector on the GPU (CuPy)."""

import numpy as np
from scipy.stats import t

try:
    import cupy as cp
except ImportError:  # the row-ranking helper also runs on NumPy arrays
    cp = None


def _array_module(arr):
    """CuPy for CuPy arrays, NumPy otherwise."""
    return cp.get_array_module(arr) if cp is not None else np


def _compute_p_value_cupy(t_statistic, df):
    """
    Computes the two-tailed p-value for a given t-statistic and degrees of freedom.
    This version circumvents the lack of `cp.special.betainc` by transferring
    data to the CPU, using `scipy.stats.t.sf`, and then transferring results back.

    Args:
        t_statistic (cupy.ndarray): A CuPy array of t-statistics.
        df (int or cupy.ndarray): Degrees of freedom. Must be > 0.

    Returns:
        cupy.ndarray: A CuPy array of p-values. Returns NaN if t_statistic is NaN.
                      This function assumes df > 0.
    """
    # Initialize p_values with NaN. Valid p-values will overwrite these.
    p_values = cp.full_like(t_statistic, cp.nan, dtype=cp.float32)

    # Create a mask for valid (non-NaN) t-statistics
    valid_t_mask = ~cp.isnan(t_statistic)

    if cp.any(valid_t_mask):
        # Extract valid t-statistics and transfer to CPU
        t_stat_np = t_statistic[valid_t_mask].get()

        # Handle df: if it's a CuPy array, extract valid df and transfer to CPU
        if isinstance(df, cp.ndarray):
            df_np = df[valid_t_mask].get()
        else:  # df is an int, just use it directly for scipy
            df_np = df

        # Compute p-values on CPU using scipy's survival function (1 - CDF)
        # For a two-tailed test, we multiply by 2
        p_values_np = t.sf(np.abs(t_stat_np), df_np) * 2

        # Transfer computed p-values back to GPU
        p_values[valid_t_mask] = cp.asarray(p_values_np)

    return p_values


def pearson_correlation_cupy(matrix, vector, min_non_zeros=10):
    r"""
    Computes the Pearson correlation coefficient and its corresponding p-value
    for each row of a 2D CuPy array with a provided 1D CuPy vector,
    excluding zero elements from the calculation and requiring a minimum
    number of non-zero entries.

    For each row, only non-zero elements in that row and the corresponding
    elements in the vector are considered if the row has at least
    `min_non_zeros` non-zero elements. Otherwise, the results are NaN.

    The Pearson correlation coefficient (r) between two variables X and Y is:
    $$ r = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2 \sum (y_i - \bar{y})^2}} $$
    where the sums and means are taken over the non-zero elements.

    The t-statistic for the correlation is:
    $$ t = r \sqrt{\frac{n-2}{1-r^2}} $$
    where $n$ is the number of valid samples (non-zero elements) for each row.
    The p-value is computed from the Student's t-distribution with $n-2$ degrees of freedom.

    Args:
        matrix (cupy.ndarray): A 2D CuPy array (N_rows, N_cols).
        vector (cupy.ndarray): A 1D CuPy array (N_cols,).
        min_non_zeros (int): The minimum number of non-zero entries required
                             in a row to compute the correlation. Default is 10.

    Returns:
        tuple: A tuple containing:
            - cupy.ndarray: A 1D CuPy array of Pearson correlation coefficients.
                            Returns NaN for rows with insufficient non-zero data
                            or zero standard deviation.
            - cupy.ndarray: A 1D CuPy array of corresponding p-values.
                            Returns NaN if correlation is NaN or degrees of freedom <= 0.
    """
    # Validate input dimensions
    if matrix.ndim != 2:
        raise ValueError("Input 'matrix' must be a 2D CuPy array.")
    if vector.ndim != 1:
        raise ValueError("Input 'vector' must be a 1D CuPy array.")
    if matrix.shape[1] != vector.shape[0]:
        raise ValueError(
            "Number of columns in 'matrix' must match the length of 'vector'."
        )
    if not isinstance(min_non_zeros, int) or min_non_zeros < 1:
        raise ValueError("min_non_zeros must be an integer >= 1.")

    return _pearson_rows_cupy(
        matrix, cp.broadcast_to(vector, matrix.shape), min_non_zeros
    )


def _pearson_rows_cupy(matrix, vector_rows, min_non_zeros):
    """
    Row-wise Pearson correlation of ``matrix`` with ``vector_rows`` (both N x R),
    using only the entries where ``matrix`` is non-zero. See
    pearson_correlation_cupy for the outputs.
    """
    n_rows = matrix.shape[0]
    correlation = cp.full(n_rows, cp.nan, dtype=cp.float32)
    # p_values = cp.full(n_rows, cp.nan, dtype=cp.float32)
    p_values = cp.full(n_rows, 1.0, dtype=cp.float32)

    # Create a mask for non-zero elements
    non_zero_mask = matrix != 0
    n_non_zeros_per_row = cp.sum(non_zero_mask, axis=1)

    # Identify rows that meet the minimum non-zero requirement
    valid_rows_mask = n_non_zeros_per_row >= min_non_zeros

    if cp.any(valid_rows_mask):
        masked_matrix = matrix * non_zero_mask
        masked_vector_full = vector_rows
        masked_vector = masked_vector_full * non_zero_mask

        # Calculate sums of non-zero elements
        sum_x = cp.sum(masked_matrix, axis=1)
        sum_y = cp.sum(masked_vector, axis=1)

        # Calculate means of non-zero elements
        mean_x = sum_x / n_non_zeros_per_row
        mean_y = sum_y / n_non_zeros_per_row

        # Center the non-zero elements
        centered_x = (matrix - mean_x[:, cp.newaxis]) * non_zero_mask
        centered_y = (masked_vector_full - mean_y[:, cp.newaxis]) * non_zero_mask

        # Calculate numerator of Pearson correlation
        numerator = cp.sum(centered_x * centered_y, axis=1)

        # Calculate denominators
        std_dev_x_sq = cp.sum(centered_x**2, axis=1)
        std_dev_y_sq = cp.sum(centered_y**2, axis=1)
        denominator = cp.sqrt(std_dev_x_sq * std_dev_y_sq)

        # Compute correlation for valid rows
        valid_denominator_mask = (denominator != 0) & valid_rows_mask
        correlation_temp = cp.full(n_rows, cp.nan, dtype=cp.float32)
        correlation_temp[valid_denominator_mask] = (
            numerator[valid_denominator_mask] / denominator[valid_denominator_mask]
        )
        correlation[valid_rows_mask] = correlation_temp[valid_rows_mask]

        # Calculate p-values for valid correlations
        valid_correlation_mask = ~cp.isnan(correlation) & valid_rows_mask
        n_valid_samples = n_non_zeros_per_row[valid_correlation_mask]
        df = n_valid_samples - 2

        valid_df_mask = df > 0
        if cp.any(valid_df_mask):
            t_statistic = correlation[valid_correlation_mask][valid_df_mask] * cp.sqrt(
                df[valid_df_mask]
                / (1 - correlation[valid_correlation_mask][valid_df_mask] ** 2)
            )
            p_values_temp = cp.full(
                cp.sum(valid_correlation_mask).item(), cp.nan, dtype=cp.float32
            )
            p_values_temp[valid_df_mask] = _compute_p_value_cupy(
                t_statistic, df[valid_df_mask]
            )
            p_values[valid_correlation_mask] = p_values_temp

        # Handle cases with n_valid_samples == 2
        n_equal_2_mask = (n_non_zeros_per_row == 2) & valid_rows_mask
        if cp.any(n_equal_2_mask):
            corr_n2 = correlation[n_equal_2_mask]
            p_val_n2 = cp.where(cp.abs(corr_n2) == 1.0, 0.0, cp.nan)
            p_values[n_equal_2_mask] = p_val_n2

    return correlation, p_values


def _rank_rows_masked(arr, valid_mask):
    """
    Average ranks (1-based, ties averaged as in scipy.stats.rankdata) computed
    per row over the valid entries only. Invalid entries get rank 0, the
    "missing" sentinel of pearson_correlation_cupy.

    Works on CuPy and NumPy arrays.

    Args:
        arr: (N, R) array of values.
        valid_mask: (N, R) boolean array, True for entries to rank.

    Returns:
        (N, R) float64 array of ranks.
    """
    xp = _array_module(arr)
    n_rows, n_cols = arr.shape
    if n_rows == 0 or n_cols == 0:
        return xp.zeros(arr.shape, dtype=xp.float64)

    # invalid entries sort last and form their own trailing tie group(s)
    work = xp.where(valid_mask, arr, xp.inf).astype(xp.float64)
    order = xp.argsort(work, axis=1)
    sorted_vals = xp.take_along_axis(work, order, axis=1)

    # tie groups along each sorted row, numbered globally across rows
    new_group = xp.ones((n_rows, n_cols), dtype=xp.int64)
    new_group[:, 1:] = sorted_vals[:, 1:] != sorted_vals[:, :-1]
    group_in_row = xp.cumsum(new_group, axis=1) - 1  # 0 .. n_cols-1
    group = group_in_row + n_cols * xp.arange(n_rows, dtype=xp.int64)[:, None]

    counts = xp.bincount(group.ravel(), minlength=n_rows * n_cols)
    counts = counts.reshape(n_rows, n_cols)
    first = xp.cumsum(counts, axis=1) - counts  # 0-based start of each group
    avg_rank = first + (counts + 1) / 2.0  # 1-based average rank of each group

    sorted_ranks = xp.take_along_axis(avg_rank, group_in_row, axis=1)
    inverse = xp.argsort(order, axis=1)
    ranks = xp.take_along_axis(sorted_ranks, inverse, axis=1)
    return xp.where(valid_mask, ranks, 0.0)


def spearman_correlation_cupy(matrix, vector, min_non_zeros=10):
    """
    Computes the Spearman correlation coefficient and its corresponding p-value
    for each row of a 2D CuPy array with a provided 1D CuPy vector.

    Spearman correlation is the Pearson correlation coefficient between the rank
    variables of the two datasets. The p-value is computed by applying the
    Pearson correlation's t-test approximation to the ranks.

    Args:
        matrix (cupy.ndarray): A 2D CuPy array (N_rows, N_cols).
        vector (cupy.ndarray): A 1D CuPy array (N_cols,).
        min_non_zeros (int): Minimum number of non-zero entries per row,
                             otherwise r = NaN and p = 1. Default is 10.

    Returns:
        tuple: A tuple containing:
            - cupy.ndarray: A 1D CuPy array of Spearman correlation coefficients.
                            Returns NaN for rows/vectors with zero standard deviation of ranks.
            - cupy.ndarray: A 1D CuPy array of corresponding p-values.
                            Returns NaN if correlation is NaN or degrees of freedom <= 0.
    """
    # Validate input dimensions
    if matrix.ndim != 2:
        raise ValueError("Input 'matrix' must be a 2D CuPy array.")
    if vector.ndim != 1:
        raise ValueError("Input 'vector' must be a 1D CuPy array.")
    if matrix.shape[1] != vector.shape[0]:
        raise ValueError(
            "Number of columns in 'matrix' must match the length of 'vector'."
        )

    # zero (and NaN) weights are missing; both the weights and the vector are
    # ranked per row over that row's valid entries only, with average ranks for
    # ties, which equals scipy.stats.spearmanr on the valid subset
    matrix_valid = (matrix != 0) & ~cp.isnan(matrix)
    ranked_matrix = _rank_rows_masked(matrix, matrix_valid)
    vector_rows = cp.broadcast_to(vector, matrix.shape)
    ranked_vector = _rank_rows_masked(vector_rows, matrix_valid)

    # Pearson correlation of the ranks is the Spearman correlation. Rank 0 marks
    # missing entries; since the vector differs per row, correlate row by row.
    spearman_corr, p_values = _pearson_rows_cupy(
        ranked_matrix, ranked_vector, min_non_zeros
    )

    return spearman_corr, p_values
