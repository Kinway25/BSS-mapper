"""
CPU-parallel counterpart of correlations_gpu.py (CuPy version).

Design (why it differs from the GPU code)
-----------------------------------------
The GPU version is written in "whole-matrix tensor" style: it builds several
N x M temporaries (mask, tiled vector, centered x, centered y, ...) and relies
on massive memory bandwidth. On a CPU that style is the wrong one: every
temporary is a full pass through RAM and the work is memory-bound.

The CPU-efficient formulation is the opposite:

  * one fused, allocation-free loop per row (data is read twice, stays in L1/L2),
  * rows are independent -> `prange` spreads them over all cores (no GIL,
    no process pickling, no data copies),
  * float64 accumulation (the GPU code used float32),
  * the p-value is computed with `scipy.special.stdtr` (vectorised, in-process)
    instead of the GPU -> CPU -> GPU round trip through `scipy.stats.t.sf`.

Spearman is implemented per row with proper *average* ranks for ties
(identical to scipy.stats.spearmanr) rather than argsort().argsort().

Behavioural notes vs. the GPU script
------------------------------------
  * Zero (and NaN) entries in `matrix` are treated as missing, as before.
  * Rows with < min_non_zeros valid entries -> r = NaN, p = `fill_p` (1.0, as before).
  * Rows with zero variance -> r = NaN, p = `fill_p`.
  * Spearman: ties get average ranks (as on the GPU).
  * Spearman: by default the vector is RE-RANKED on the subset of columns that
    are valid for each row. That is the statistically correct Spearman for the
    row's data, and what the GPU code does. Pass `rerank_vector_per_row=False`
    to rank the vector once over all columns instead (legacy behaviour).

Requires: numpy, scipy, numba
"""

import time

import numba as nb
import numpy as np
from numba import njit, prange
from scipy import stats
from scipy.special import stdtr


# --------------------------------------------------------------------------- #
# Numba kernels
# --------------------------------------------------------------------------- #
@njit(cache=True)
def _average_ranks(a):
    """1-based ranks with ties replaced by their average (like scipy.rankdata)."""
    n = a.shape[0]
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and a[order[j + 1]] == a[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


@njit(cache=True)
def _pearson_dense(x, y):
    """Pearson r of two equal-length 1-D float arrays (two-pass, stable)."""
    n = x.shape[0]
    mx = 0.0
    my = 0.0
    for k in range(n):
        mx += x[k]
        my += y[k]
    mx /= n
    my /= n
    sxy = 0.0
    sxx = 0.0
    syy = 0.0
    for k in range(n):
        dx = x[k] - mx
        dy = y[k] - my
        sxy += dx * dy
        sxx += dx * dx
        syy += dy * dy
    den = np.sqrt(sxx * syy)
    if den == 0.0:
        return np.nan
    r = sxy / den
    return min(1.0, max(-1.0, r))


@njit(parallel=True, cache=True)
def _pearson_kernel(matrix, vector, min_nz, corr, n_valid):
    n_rows, n_cols = matrix.shape
    for i in prange(n_rows):
        # pass 1: count + sums over valid entries
        n = 0
        sx = 0.0
        sy = 0.0
        for j in range(n_cols):
            x = matrix[i, j]
            if x != 0 and x == x:  # non-zero and not NaN
                n += 1
                sx += x
                sy += vector[j]
        n_valid[i] = n
        if n < min_nz:
            corr[i] = np.nan
            continue
        mx = sx / n
        my = sy / n

        # pass 2: centred cross-products
        sxy = 0.0
        sxx = 0.0
        syy = 0.0
        for j in range(n_cols):
            x = matrix[i, j]
            if x != 0 and x == x:
                dx = x - mx
                dy = vector[j] - my
                sxy += dx * dy
                sxx += dx * dx
                syy += dy * dy
        den = np.sqrt(sxx * syy)
        if den == 0.0:
            corr[i] = np.nan
        else:
            r = sxy / den
            corr[i] = min(1.0, max(-1.0, r))


@njit(parallel=True, cache=True)
def _spearman_kernel(
    matrix, vector, vector_ranks_global, rerank, min_nz, corr, n_valid
):
    n_rows, n_cols = matrix.shape
    for i in prange(n_rows):
        n = 0
        for j in range(n_cols):
            x = matrix[i, j]
            if x != 0 and x == x:
                n += 1
        n_valid[i] = n
        if n < min_nz:
            corr[i] = np.nan
            continue

        xs = np.empty(n, dtype=np.float64)
        ys = np.empty(n, dtype=np.float64)
        k = 0
        for j in range(n_cols):
            x = matrix[i, j]
            if x != 0 and x == x:
                xs[k] = x
                ys[k] = vector[j] if rerank else vector_ranks_global[j]
                k += 1

        rx = _average_ranks(xs)
        ry = _average_ranks(ys) if rerank else ys
        corr[i] = _pearson_dense(rx, ry)


# --------------------------------------------------------------------------- #
# p-values (vectorised on CPU, no device round trip)
# --------------------------------------------------------------------------- #
def _p_values(corr, n_valid, fill_p=1.0):
    """Two-sided p-values from r and per-row sample sizes (t-test, df = n-2)."""
    p = np.full(corr.shape, fill_p, dtype=np.float64)
    df = n_valid.astype(np.float64) - 2.0
    ok = ~np.isnan(corr) & (df > 0)
    if ok.any():
        r = corr[ok]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = r * np.sqrt(df[ok] / (1.0 - r * r))  # |r|==1 -> inf -> p=0
        p[ok] = 2.0 * stdtr(df[ok], -np.abs(t))

    # n == 2: r is +-1 by construction; mirrors the GPU code (p=0, else NaN)
    n2 = (n_valid == 2) & ~np.isnan(corr)
    if n2.any():
        p[n2] = np.where(np.abs(corr[n2]) == 1.0, 0.0, np.nan)
    return p


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def _validate(matrix, vector, min_non_zeros):
    if matrix.ndim != 2:
        raise ValueError("Input 'matrix' must be a 2D array.")
    if vector.ndim != 1:
        raise ValueError("Input 'vector' must be a 1D array.")
    if matrix.shape[1] != vector.shape[0]:
        raise ValueError(
            "Number of columns in 'matrix' must match the length of 'vector'."
        )
    if not isinstance(min_non_zeros, (int, np.integer)) or min_non_zeros < 1:
        raise ValueError("min_non_zeros must be an integer >= 1.")


def _prepare(matrix, vector):
    # C-contiguous rows => each thread streams through its own row
    matrix = np.ascontiguousarray(matrix)
    if matrix.dtype not in (np.float32, np.float64):
        matrix = matrix.astype(np.float64)
    vector = np.ascontiguousarray(vector, dtype=np.float64)
    return matrix, vector


def pearson_correlation_cpu(matrix, vector, min_non_zeros=10, n_jobs=None, fill_p=1.0):
    """
    Row-wise Pearson correlation (+ two-sided p-value) of `matrix` rows with
    `vector`, using only the non-zero entries of each row.

    Parameters
    ----------
    matrix : (N, M) ndarray
    vector : (M,) ndarray
    min_non_zeros : int   minimum valid entries per row, else r=NaN, p=fill_p
    n_jobs : int | None   number of threads (None = leave Numba default = all cores)
    fill_p : float        p-value reported for rows where r is undefined

    Returns
    -------
    corr, p_values : (N,) float64 arrays
    """
    _validate(matrix, vector, min_non_zeros)
    matrix, vector = _prepare(matrix, vector)
    if n_jobs is not None:
        nb.set_num_threads(int(n_jobs))

    n_rows = matrix.shape[0]
    corr = np.empty(n_rows, dtype=np.float64)
    n_valid = np.empty(n_rows, dtype=np.int64)
    _pearson_kernel(matrix, vector, int(min_non_zeros), corr, n_valid)
    return corr, _p_values(corr, n_valid, fill_p)


def spearman_correlation_cpu(
    matrix,
    vector,
    min_non_zeros=10,
    n_jobs=None,
    fill_p=1.0,
    rerank_vector_per_row=True,
):
    """
    Row-wise Spearman correlation (+ t-approximation p-value), ignoring zero
    entries of each row. Ties receive average ranks.

    rerank_vector_per_row=True  : vector re-ranked on each row's valid columns
                                  (equals scipy.stats.spearmanr on that subset).
    rerank_vector_per_row=False : vector ranked once over all columns
                                  (legacy behaviour).
    """
    _validate(matrix, vector, min_non_zeros)
    matrix, vector = _prepare(matrix, vector)
    if n_jobs is not None:
        nb.set_num_threads(int(n_jobs))

    n_rows = matrix.shape[0]
    corr = np.empty(n_rows, dtype=np.float64)
    n_valid = np.empty(n_rows, dtype=np.int64)
    global_ranks = _average_ranks(vector)  # tiny: computed once
    _spearman_kernel(
        matrix,
        vector,
        global_ranks,
        bool(rerank_vector_per_row),
        int(min_non_zeros),
        corr,
        n_valid,
    )
    return corr, _p_values(corr, n_valid, fill_p)


# --------------------------------------------------------------------------- #
# Self-test / benchmark
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N, M = 2000, 300
    X = rng.normal(size=(N, M)).astype(np.float32)
    X[rng.random((N, M)) < 0.6] = 0.0  # sparsify
    X[5, :] = 0.0  # all-missing row
    X[6, :] = 0.0
    X[6, :12] = 1.0  # zero-variance row
    X[7, :] = np.round(X[7, :], 1)  # many ties
    y = rng.normal(size=M)
    X[10] += 0.5 * y * (X[10] != 0)  # a genuinely correlated row

    # warm-up (JIT compile)
    pearson_correlation_cpu(X[:20], y)
    spearman_correlation_cpu(X[:20], y)

    t0 = time.perf_counter()
    rp, pp = pearson_correlation_cpu(X, y)
    t1 = time.perf_counter()
    rs, ps = spearman_correlation_cpu(X, y)
    t2 = time.perf_counter()
    print(f"pearson {t1 - t0:.4f}s  spearman {t2 - t1:.4f}s  ({N}x{M})")

    # validate against SciPy on the valid subset of each row
    max_dr = max_dp = max_drs = max_dps = 0.0
    for i in range(N):
        m = X[i] != 0
        if m.sum() < 10:
            assert np.isnan(rp[i]) and pp[i] == 1.0
            continue
        if np.std(X[i, m]) == 0:
            assert np.isnan(rp[i])
            continue
        r, p = stats.pearsonr(X[i, m].astype(np.float64), y[m])
        max_dr, max_dp = max(max_dr, abs(r - rp[i])), max(max_dp, abs(p - pp[i]))
        r, p = stats.spearmanr(X[i, m], y[m])
        max_drs, max_dps = max(max_drs, abs(r - rs[i])), max(max_dps, abs(p - ps[i]))
    print(
        f"max |diff| vs scipy  pearson r={max_dr:.2e} p={max_dp:.2e} | "
        f"spearman r={max_drs:.2e} p={max_dps:.2e}"
    )
