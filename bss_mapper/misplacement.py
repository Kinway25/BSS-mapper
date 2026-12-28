"""
External-probe scoring for the spatial outlier detector.

Replaces the earlier pairwise-swap / bootstrap-null / leave-one-out design.

  Training
  --------
  The (S, S_hat) probe set is used ONLY for training. X and Y are built over
  all training-probe pairs:

      X_ij = Pearson(S_hat_i, S_hat_j)      Y_ij = Pearson(S_i, S_hat_j)

  and ONE plain (unweighted) OLS line  Y = intercept + slope * X  is fitted
  on all of those pairs (no leave-one-out; there is nothing to leave out
  because the external probes are not in the training set). As before,
  predictions (not residuals) are clipped to [-1, 1], and the residual SD
  uses ddof=2.

  Scoring
  -------
  For every external probe k (a row of S_ext / S_hat_ext), compared against
  every training probe j:

      X_kj = Pearson(S_hat_ext_k, S_hat_j)  Y_kj = Pearson(S_ext_k, S_hat_j)

  score_k = sqrt( mean_j ( (Y_kj - pred(X_kj)) / residual_sd )^2 )

  i.e. the same RMS standardised residual as the old probe_score_raw, but
  with the fit frozen on the training set.

  Bootstrap null (p-values)
  -------------------------
  A channel-level model  S = a + B @ S_hat + eps  is fitted ONCE on the
  training probes (S, S_hat). For each bootstrap replicate, a null S*_ext is
  generated for every external probe as

      S*_ext_k = a + B @ S_hat_ext_k + (a residual drawn at random, with
                                       replacement, from the training residuals)

  Y* = Pearson(S*_ext_k, S_hat_j) is rebuilt against the training probes, X is
  the TRUE X_ext (unchanged), and the same frozen training line scores it.
  p_k = (#{null_k >= observed_k} + 1) / (n_boot + 1). No leave-one-out is
  needed: the external probes are never part of the training fit, so there is
  nothing for the model to have "seen".

  The training probes' own in-sample scores under the same fit are also
  written out as a reference.

  Inputs (in the working directory): S.csv, S_hat.csv, S_ext.csv,
  S_hat_ext.csv. S_ext / S_hat_ext must share the training channel layout.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
EPS = 1e-12

N_BOOT = 5000  # bootstrap replicates for the external null
SEED = 0
ALPHA = 0.05

# Exclusion filter on the TRAINING set only, on diag(Y) = Pearson(S_i, S_hat_i).
MIN_DIAG = 0.01

# Original script left self-comparisons (X_ii = 1, Y_ii) in the training pairs.
# Set False to drop the diagonal from the fit.
INCLUDE_DIAG_IN_TRAIN = True


# --------------------------------------------------------------------------
# Similarity / correlation
# --------------------------------------------------------------------------


def read_signal_csv(path: Path):
    """Read S/S_hat CSV: first row = probe labels, first col = channel labels."""
    df = pd.read_csv(path, header=None)
    probe_labels = df.iloc[0, 1:].astype(str).to_numpy()
    channel_labels = df.iloc[1:, 0].astype(str).to_numpy()
    values = df.iloc[1:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(float)

    if values.shape[0] != 6:
        raise ValueError(f"{path}: expected 6 channels, found {values.shape[0]}")
    return probe_labels, channel_labels, values.T  # probes x 6


def pearson_cross(a, b):
    """Row-wise Pearson correlation between every row of a and every row of b."""
    a_c = a - a.mean(axis=1, keepdims=True)
    b_c = b - b.mean(axis=1, keepdims=True)
    a_norm = np.linalg.norm(a_c, axis=1, keepdims=True)
    b_norm = np.linalg.norm(b_c, axis=1, keepdims=True)
    a_norm = np.where(a_norm < EPS, 1.0, a_norm)
    b_norm = np.where(b_norm < EPS, 1.0, b_norm)
    return np.clip((a_c / a_norm) @ (b_c / b_norm).T, -1.0, 1.0)


# --------------------------------------------------------------------------
# Training: one plain OLS fit on all training pairs
# --------------------------------------------------------------------------
def fit_training_line(x, y, include_diag=INCLUDE_DIAG_IN_TRAIN):
    """Fit Y = intercept + slope * X on the (n x n) training matrices.
    Returns dict(slope, intercept, residual_sd)."""
    n = x.shape[0]
    mask = np.ones((n, n), dtype=bool)
    if not include_diag:
        np.fill_diagonal(mask, False)
    x_tr, y_tr = x[mask], y[mask]
    finite = np.isfinite(x_tr) & np.isfinite(y_tr)
    x_tr, y_tr = x_tr[finite], y_tr[finite]
    if len(x_tr) < 3 or np.std(x_tr) < EPS:
        raise ValueError("Training X has too little variation / too few points to fit.")

    x_bar, y_bar = x_tr.mean(), y_tr.mean()
    dx, dy = x_tr - x_bar, y_tr - y_bar
    denom = np.sum(dx**2)
    if not np.isfinite(denom) or denom < EPS:
        raise ValueError("Degenerate training X (zero variance).")
    slope = np.sum(dx * dy) / denom
    intercept = y_bar - slope * x_bar

    pred = np.clip(intercept + slope * x_tr, -1.0, 1.0)  # clip PREDICTIONS
    residual_sd = np.std(y_tr - pred, ddof=2)
    if not np.isfinite(residual_sd) or residual_sd < EPS:
        raise ValueError("Degenerate training residual SD.")
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "residual_sd": float(residual_sd),
    }


# --------------------------------------------------------------------------
# Scoring with a frozen fit
# --------------------------------------------------------------------------
def score_rows(x, y, fit):
    """RMS standardised residual for each row of x / y (rows = probes to
    score, columns = training probes)."""
    scores = np.full(x.shape[0], np.nan)
    for k in range(x.shape[0]):
        ok = np.isfinite(x[k]) & np.isfinite(y[k])
        if not ok.any():
            continue
        pred = np.clip(fit["intercept"] + fit["slope"] * x[k, ok], -1.0, 1.0)
        z = (y[k, ok] - pred) / fit["residual_sd"]
        scores[k] = float(np.sqrt(np.mean(z**2)))
    return scores


def pval(obs, null_col):
    if not np.isfinite(obs):
        return np.nan
    nn = null_col[np.isfinite(null_col)]
    if len(nn) == 0:
        return np.nan
    return (np.count_nonzero(nn >= obs) + 1) / (len(nn) + 1)


# --------------------------------------------------------------------------
# Bootstrap null for external probes
# --------------------------------------------------------------------------
def fit_conditional_model(s, s_hat):
    """Channel-level model S = a + B @ S_hat + eps fitted on the training
    probes. Returns beta and the (n_train x channels) residuals."""
    design = np.column_stack([np.ones(len(s_hat)), s_hat])
    beta, *_ = np.linalg.lstsq(design, s, rcond=None)
    return beta, s - design @ beta


def bootstrap_null_ext(
    s_hat_ext, s_hat_tr, x_ext, beta, residuals, fit, n_boot=N_BOOT, seed=SEED
):
    """Null scores, shape (n_boot, n_ext). Residuals are resampled (with
    replacement) from the training pool independently for each external
    probe in each replicate."""
    rng = np.random.default_rng(seed)
    n_ext, n_tr = s_hat_ext.shape[0], residuals.shape[0]
    mean_ext = np.column_stack([np.ones(n_ext), s_hat_ext]) @ beta
    null = np.full((n_boot, n_ext), np.nan)
    for b in range(n_boot):
        s_star = mean_ext + residuals[rng.integers(0, n_tr, size=n_ext)]
        y_star = pearson_cross(s_star, s_hat_tr)
        null[b] = score_rows(x_ext, y_star, fit)
    return null


def filter_by_own_diag(s, s_hat, labels, min_diag=0.0):
    """Drop TRAINING probes whose own Y_ii = Pearson(S_i, S_hat_i) < min_diag."""
    y_diag = np.diag(pearson_cross(s, s_hat))
    keep = y_diag >= min_diag
    n_excluded = int((~keep).sum())
    if n_excluded:
        print(
            f"  Excluding {n_excluded} training probe(s) with own diag(Y) < {min_diag}: "
            f"{list(labels[~keep])} (diag values: {np.round(y_diag[~keep], 3)})"
        )
    return s[keep], s_hat[keep], labels[keep]


def check_misplacement(S_discovery, S_hat_discovery, S_external, S_hat_external):
    # ---- Load ----
    s_labels, s_channels, s = read_signal_csv(S_discovery)
    sh_labels, sh_channels, s_hat = read_signal_csv(S_hat_discovery)
    e_labels, e_channels, s_ext = read_signal_csv(S_external)
    eh_labels, eh_channels, s_hat_ext = read_signal_csv(S_hat_external)

    if not np.array_equal(s_labels, sh_labels):
        raise ValueError("S.csv and S_hat.csv have different probe ordering.")
    if not np.array_equal(s_channels, sh_channels):
        raise ValueError("S.csv and S_hat.csv have different channel labels.")
    if not np.array_equal(e_labels, eh_labels):
        raise ValueError("S_ext.csv and S_hat_ext.csv have different probe ordering.")
    if not np.array_equal(e_channels, eh_channels):
        raise ValueError("S_ext.csv and S_hat_ext.csv have different channel labels.")
    if s.shape[1] != s_ext.shape[1] or not np.array_equal(s_channels, e_channels):
        raise ValueError(
            "External and training data must share the same channel layout."
        )

    print(f"Training probes (before exclusion): {len(s_labels)}")
    print(f"External probes: {len(e_labels)}")
    print(f"Exclusion filter (training only): own diag(Y) >= {MIN_DIAG}\n")

    # ---- Train on S, S_hat ----
    s_tr, s_hat_tr, labels_tr = filter_by_own_diag(s, s_hat, s_labels, MIN_DIAG)
    n = len(labels_tr)
    x_train = pearson_cross(s_hat_tr, s_hat_tr)
    y_train = pearson_cross(s_tr, s_hat_tr)
    fit = fit_training_line(x_train, y_train)
    print(f"Training probes (after exclusion): {n}")
    print(
        f"Fit: Y = {fit['intercept']:.4f} + {fit['slope']:.4f} * X   "
        f"residual_sd = {fit['residual_sd']:.4f}\n"
    )

    # Reference: training probes' own (in-sample) scores under the same fit.
    train_scores = score_rows(x_train, y_train, fit)

    # ---- Score S_ext / S_hat_ext against the training probes ----
    x_ext = pearson_cross(s_hat_ext, s_hat_tr)  # X_kj = Pearson(S_hat_ext_k, S_hat_j)
    y_ext = pearson_cross(s_ext, s_hat_tr)  # Y_kj = Pearson(S_ext_k,     S_hat_j)
    ext_scores = score_rows(x_ext, y_ext, fit)

    # ---- Bootstrap null + p-values for the external probes ----
    n_ch = s_tr.shape[1]
    if n - 1 <= n_ch:
        print(
            f"  WARNING: only {n} training probes for {n_ch + 1} regression "
            f"coefficients per channel; residuals will be near zero and the "
            f"null will be too tight.\n"
        )
    beta, residuals = fit_conditional_model(s_tr, s_hat_tr)
    print(f"Bootstrap null: n_boot={N_BOOT:,}, seed={SEED}")
    t0 = time.time()
    null = bootstrap_null_ext(s_hat_ext, s_hat_tr, x_ext, beta, residuals, fit)
    print(f"  ({time.time() - t0:.0f}s)\n")
    p_vals = np.array([pval(ext_scores[k], null[:, k]) for k in range(len(e_labels))])

    ref = train_scores[np.isfinite(train_scores)]
    ext_df = pd.DataFrame(
        {
            "probe": e_labels,
            "score": ext_scores,
            "null_median": np.nanmedian(null, axis=0),
            "null_95th": np.nanpercentile(null, 95, axis=0),
            "p_value": p_vals,
            "significant": p_vals < ALPHA,
        }
    ).sort_values("p_value", ascending=True, na_position="last")
    train_df = pd.DataFrame({"probe": labels_tr, "score": train_scores})

    ext_df.to_csv("ext_probe_scores.csv", index=False)
    train_df.to_csv("train_probe_scores_reference.csv", index=False)

    print("=== External probe scores ===")
    print(ext_df.to_string(index=False))
    print(
        f"\nSignificant at ALPHA={ALPHA}: {int(ext_df['significant'].sum())}/{len(ext_df)}"
    )
    print(
        f"Training reference scores: median={np.median(ref):.3f}, "
        f"95th pct={np.percentile(ref, 95):.3f}, max={ref.max():.3f}"
    )
    print("\nSaved: ext_probe_scores.csv")
    print("Saved: train_probe_scores_reference.csv")

    return {
        "labels": e_labels,
        "scores": ext_scores,
        "null": null,
        "p_values": p_vals,
        "train_scores": ref,
    }


def plot_misplacement_null(result: dict, k: int, title: str = "") -> None:
    """Bar plot (histogram) of the bootstrap null of external probe ``k`` with its
    observed score, i.e. what its misplacement p-value is computed from.

    ``result`` is the dict returned by check_misplacement(). Draws into a new
    figure (added to the active HTML report by bss_mapper.report.show()).
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    from bss_mapper.plotting_light import FIGSIZE

    null = result["null"][:, k]
    null = null[np.isfinite(null)]
    score, p_value = result["scores"][k], result["p_values"][k]
    palette = sns.color_palette()

    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=300)  # high resolution in the report
    ax.hist(null, bins=50, color=palette[0], alpha=0.85, label=f"Bootstrap null (n = {len(null):,})")
    ax.axvline(
        np.percentile(null, 100 * (1 - ALPHA)),
        color="0.6",
        ls="--",
        lw=1.2,
        label=f"Null {100 * (1 - ALPHA):g}th percentile",
    )
    ax.axvline(score, color=palette[3], lw=2.5, label=f"External score = {score:.3f}")
    ax.set_xlabel("Misplacement score (RMS standardised residual)")
    ax.set_ylabel("Count")
    ax.set_title(title or f"Misplacement null, probe {result['labels'][k]}: p = {p_value:.3g}")
    ax.legend()
    fig.tight_layout()


def main():
    # ---- Load ----
    s_labels, s_channels, s = read_signal_csv("S.csv")
    sh_labels, sh_channels, s_hat = read_signal_csv("S_hat.csv")
    e_labels, e_channels, s_ext = read_signal_csv("S_ext.csv")
    eh_labels, eh_channels, s_hat_ext = read_signal_csv("S_hat_ext.csv")

    if not np.array_equal(s_labels, sh_labels):
        raise ValueError("S.csv and S_hat.csv have different probe ordering.")
    if not np.array_equal(s_channels, sh_channels):
        raise ValueError("S.csv and S_hat.csv have different channel labels.")
    if not np.array_equal(e_labels, eh_labels):
        raise ValueError("S_ext.csv and S_hat_ext.csv have different probe ordering.")
    if not np.array_equal(e_channels, eh_channels):
        raise ValueError("S_ext.csv and S_hat_ext.csv have different channel labels.")
    if s.shape[1] != s_ext.shape[1] or not np.array_equal(s_channels, e_channels):
        raise ValueError(
            "External and training data must share the same channel layout."
        )

    print(f"Training probes (before exclusion): {len(s_labels)}")
    print(f"External probes: {len(e_labels)}")
    print(f"Exclusion filter (training only): own diag(Y) >= {MIN_DIAG}\n")

    # ---- Train on S, S_hat ----
    s_tr, s_hat_tr, labels_tr = filter_by_own_diag(s, s_hat, s_labels, MIN_DIAG)
    n = len(labels_tr)
    x_train = pearson_cross(s_hat_tr, s_hat_tr)
    y_train = pearson_cross(s_tr, s_hat_tr)
    fit = fit_training_line(x_train, y_train)
    print(f"Training probes (after exclusion): {n}")
    print(
        f"Fit: Y = {fit['intercept']:.4f} + {fit['slope']:.4f} * X   "
        f"residual_sd = {fit['residual_sd']:.4f}\n"
    )

    # Reference: training probes' own (in-sample) scores under the same fit.
    train_scores = score_rows(x_train, y_train, fit)

    # ---- Score S_ext / S_hat_ext against the training probes ----
    x_ext = pearson_cross(s_hat_ext, s_hat_tr)  # X_kj = Pearson(S_hat_ext_k, S_hat_j)
    y_ext = pearson_cross(s_ext, s_hat_tr)  # Y_kj = Pearson(S_ext_k,     S_hat_j)
    ext_scores = score_rows(x_ext, y_ext, fit)

    # ---- Bootstrap null + p-values for the external probes ----
    n_ch = s_tr.shape[1]
    if n - 1 <= n_ch:
        print(
            f"  WARNING: only {n} training probes for {n_ch + 1} regression "
            f"coefficients per channel; residuals will be near zero and the "
            f"null will be too tight.\n"
        )
    beta, residuals = fit_conditional_model(s_tr, s_hat_tr)
    print(f"Bootstrap null: n_boot={N_BOOT:,}, seed={SEED}")
    t0 = time.time()
    null = bootstrap_null_ext(s_hat_ext, s_hat_tr, x_ext, beta, residuals, fit)
    print(f"  ({time.time() - t0:.0f}s)\n")
    p_vals = np.array([pval(ext_scores[k], null[:, k]) for k in range(len(e_labels))])

    ref = train_scores[np.isfinite(train_scores)]
    ext_df = pd.DataFrame(
        {
            "probe": e_labels,
            "score": ext_scores,
            "null_median": np.nanmedian(null, axis=0),
            "null_95th": np.nanpercentile(null, 95, axis=0),
            "p_value": p_vals,
            "significant": p_vals < ALPHA,
        }
    ).sort_values("p_value", ascending=True, na_position="last")
    train_df = pd.DataFrame({"probe": labels_tr, "score": train_scores})

    ext_df.to_csv("ext_probe_scores.csv", index=False)
    train_df.to_csv("train_probe_scores_reference.csv", index=False)

    print("=== External probe scores ===")
    print(ext_df.to_string(index=False))
    print(
        f"\nSignificant at ALPHA={ALPHA}: {int(ext_df['significant'].sum())}/{len(ext_df)}"
    )
    print(
        f"Training reference scores: median={np.median(ref):.3f}, "
        f"95th pct={np.percentile(ref, 95):.3f}, max={ref.max():.3f}"
    )
    print("\nSaved: ext_probe_scores.csv")
    print("Saved: train_probe_scores_reference.csv")


if __name__ == "__main__":
    main()
