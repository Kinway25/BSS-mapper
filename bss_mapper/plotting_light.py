"""Lightweight summary of mapping results, written to a single HTML report.

Computes

* whole-data Pearson and Spearman correlations between the signal estimate and
  the recorded signal (scatter plot), and
* per-hemisphere (``hemi_ID``) Spearman rank correlations (violin plot), if more
  than one hemisphere is available, and
* median absolute residuals and RMSE of the mapping vs a reference model with
  one intercept per pairType ("Channel Type"; fitted within CV if folds are
  present), if that model can predict every recording.

By default, ``scores_hat`` is first converted to ``signal_estimate`` by a linear
model ``signal ~ scores_hat``. With cross-validation results (``fold`` != -1), the
model for each fold is fitted on the *other* folds and applied to the held-out
fold, so the estimates stay out-of-sample.

Usage::

    from bss_mapper.plotting_light import plot_results_light
    recordings, lead_results = plot_results_light("all_T-test_..._recordings_results_0.1_0.5.csv")
"""

from collections.abc import Callable, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import norm, pearsonr, spearmanr, wilcoxon
from scipy.stats import t as t_dist

from bss_mapper.report import active_report, html_report, show
from bss_mapper.screenshot_links import (
    LIGHTBOX_HTML,
    add_screenshot_links,
    image_anchor,
    image_links,
)

ResultsInput = str | Path | pd.DataFrame

BRAINDEER_DOCS = "https://netstim.github.io/braindeer-docs"

# Dark theme of the report plots (black, like the report page and BrainDeer screenshots).
_FG = "#e6edf3"
_DARK_STYLE = {
    "figure.facecolor": "#000000",  # same as the report page: no frame around the plot
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#3d444d",
    "grid.color": "#30363d",
    "text.color": _FG,
    "axes.labelcolor": _FG,
    "xtick.color": _FG,
    "ytick.color": _FG,
    "legend.facecolor": "#161b22",
    "legend.edgecolor": "#3d444d",
}

# Shared size and fonts of the report plots, so that they look alike (in the
# report, figures are shown at their physical size, 96 px per inch).
FIGSIZE = (6.0, 3.8)  # width of the axes area of wide plots; height of all
FONT_RC = {
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.title_fontsize": 9,
}


def load_results(results: ResultsInput | Sequence[ResultsInput]) -> pd.DataFrame:
    """Load one or more result tables (CSV paths or DataFrames) into one DataFrame."""
    if isinstance(results, (str, Path, pd.DataFrame)):
        results = [results]
    frames = [
        item.copy() if isinstance(item, pd.DataFrame) else pd.read_csv(item)
        for item in results
    ]
    return pd.concat(frames, ignore_index=True)


def _fit_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Least-squares fit y = slope * x + intercept."""
    slope, intercept = np.polyfit(x, y, deg=1)
    return slope, intercept


def to_signal_estimate(recordings: pd.DataFrame) -> pd.Series:
    """
    Convert ``scores_hat`` to the signal scale with a linear model ``signal ~ scores_hat``.

    Without folds (no ``fold`` column, or all values -1) one model is fitted on all
    recordings. Otherwise, for each fold k the model is fitted on the recordings with
    fold != k and used to predict fold k.
    """
    scores = recordings["scores_hat"].to_numpy(float)
    signal = recordings["signal"].to_numpy(float)
    folds = recordings["fold"] if "fold" in recordings else None

    if folds is None or (folds == -1).all():
        slope, intercept = _fit_line(scores, signal)
        return pd.Series(slope * scores + intercept, index=recordings.index)

    unique_folds = np.sort(folds.unique())
    if unique_folds.size < 2:
        raise ValueError(
            "Fold-wise conversion needs at least two folds to train on held-out data."
        )
    estimate = pd.Series(np.nan, index=recordings.index)
    negative_slopes = []
    for fold in unique_folds:
        test = (folds == fold).to_numpy()
        slope, intercept = _fit_line(scores[~test], signal[~test])
        estimate[test] = slope * scores[test] + intercept
        if slope < 0:
            negative_slopes.append(fold)
    if negative_slopes:
        print(
            f"Warning: negative slope for fold(s) {negative_slopes}; "
            "their estimates are rank-inverted relative to scores_hat."
        )
    return estimate


def _spearman_ci(rho: float, n: int, level: float = 0.95) -> tuple[float, float]:
    """Fisher-z CI for Spearman's rho (Fieller et al. 1957 standard error)."""
    if n <= 3 or not np.isfinite(rho):
        return np.nan, np.nan
    z = np.arctanh(np.clip(rho, -0.999999, 0.999999))
    half_width = norm.ppf(0.5 + level / 2) * np.sqrt(1.06 / (n - 3))
    return float(np.tanh(z - half_width)), float(np.tanh(z + half_width))


def _regression_band(x, y, x_grid, level: float = 0.95):
    """OLS line and the CI of the mean response on ``x_grid``."""
    n = len(x)
    slope, intercept = _fit_line(x, y)
    residuals = y - (slope * x + intercept)
    s = np.sqrt(np.sum(residuals**2) / (n - 2))
    sxx = np.sum((x - x.mean()) ** 2)
    se = s * np.sqrt(1.0 / n + (x_grid - x.mean()) ** 2 / sxx)
    t_crit = t_dist.ppf(0.5 + level / 2, n - 2)
    fit = slope * x_grid + intercept
    return fit, fit - t_crit * se, fit + t_crit * se


def out_of_sample_r2(signal, estimate) -> float:
    """Coefficient of determination of held-out predictions: 1 - SS_res / SS_tot."""
    signal, estimate = np.asarray(signal, float), np.asarray(estimate, float)
    return 1.0 - np.sum((signal - estimate) ** 2) / np.sum(
        (signal - signal.mean()) ** 2
    )


def _plot_scatter(
    recordings: pd.DataFrame,
    estimate_column: str,
    xlabel: str,
    title: str,
    r2=None,
    urls=None,
):
    x = recordings[estimate_column].to_numpy(float)
    y = recordings["signal"].to_numpy(float)
    n = len(x)
    pearson = pearsonr(x, y)
    pearson_ci = pearson.confidence_interval(0.95)
    spearman = spearmanr(x, y)
    spearman_ci = _spearman_ci(spearman.statistic, n)

    # square axes (as tall as the other plots' axes), with legend and statistics
    # in a column to their right
    fig, ax = plt.subplots(figsize=(FIGSIZE[1] + 3.6, FIGSIZE[1] + 0.8))
    ax.set_box_aspect(1)
    hue = "pairType" if "pairType" in recordings else None
    sns.scatterplot(
        data=recordings,
        x=estimate_column,
        y="signal",
        hue=hue,
        s=20,
        alpha=0.7,
        edgecolor="none",
        ax=ax,
    )
    x_grid = np.linspace(x.min(), x.max(), 200)
    fit, low, high = _regression_band(x, y, x_grid)
    ax.fill_between(x_grid, low, high, color=_FG, alpha=0.15, lw=0, label="95% CI")
    ax.plot(x_grid, fit, color=_FG, lw=2, label="OLS fit")
    if urls is not None:
        add_screenshot_links(ax, x, y, urls)

    lines = [
        f"Pearson r = {pearson.statistic:.2f} "
        f"[{pearson_ci.low:.2f}, {pearson_ci.high:.2f}], p = {pearson.pvalue:.2g}",
        f"Spearman ρ = {spearman.statistic:.2f} "
        f"[{spearman_ci[0]:.2f}, {spearman_ci[1]:.2f}], p = {spearman.pvalue:.2g}",
    ]
    if r2 is not None:
        lines.append(f"Out-of-sample R² = {r2:.2f}")
    lines.append(f"n = {n}")
    ax.text(
        1.04,
        0.0,
        "\n".join(lines),
        transform=ax.transAxes,
        va="bottom",
        fontsize=FONT_RC["legend.fontsize"],
        bbox={"boxstyle": "round", "facecolor": "#161b22", "edgecolor": "#3d444d", "alpha": 0.85},
    )
    if estimate_column == "signal_estimate":
        # both axes on the signal scale: same limits, so the plot is not stretched
        low, high = min(x.min(), y.min()), max(x.max(), y.max())
        pad = 0.05 * (high - low)
        ax.set_xlim(low - pad, high + pad)
        ax.set_ylim(low - pad, high + pad)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Signal")
    ax.set_title(title)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        title="Channel Type" if hue else None,
    )
    fig.tight_layout()
    if urls is not None and active_report() is not None:
        active_report().add_html(LIGHTBOX_HTML)
        show(svg=True)
    else:
        show()
    return pearson, spearman


def hemi_rank_correlations(
    recordings: pd.DataFrame, estimate_column: str, min_records: int = 3
) -> pd.DataFrame:
    """Spearman correlation between ``estimate_column`` and signal within each hemi_ID."""
    rows = []
    for hemi_id, group in recordings.groupby("hemi_ID"):
        row = {"hemi_ID": hemi_id, "n": len(group), "rho": np.nan, "p_value": np.nan}
        for column in ("ID", "Hemi", "fold"):
            if column in group:
                row[column] = group[column].iloc[0]
        constant = group[estimate_column].nunique() < 2 or group["signal"].nunique() < 2
        if len(group) >= min_records and not constant:
            result = spearmanr(group[estimate_column], group["signal"])
            row["rho"], row["p_value"] = result.statistic, result.pvalue
        rows.append(row)
    return pd.DataFrame(rows)


def _plot_violin(lead_results: pd.DataFrame, title):
    rho = lead_results["rho"].dropna()
    skipped = lead_results["rho"].isna().sum()
    message = f"Per-hemi Spearman rho: median = {rho.median():.3f}, n = {rho.size}"
    if skipped:
        message += f" ({skipped} hemis skipped: too few recordings or constant values)"
    print(message)
    if rho.size >= 2 and (rho != 0).any():
        test = wilcoxon(rho)
        print(f"Wilcoxon signed-rank test vs 0: p = {test.pvalue:.3g}")

    fig, ax = plt.subplots(figsize=(2.8, FIGSIZE[1]))
    sns.violinplot(
        y=rho,
        ax=ax,
        inner=None,
        cut=0,
        color=sns.color_palette()[0],
        linewidth=1,
        alpha=0.5,
    )
    sns.stripplot(
        y=rho, ax=ax, color=sns.color_palette()[0], size=5, jitter=0.15, alpha=0.8
    )
    ax.axhline(0, color="0.6", lw=1, ls="--")
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("Spearman's rank correlation (per hemi)")
    ax.set_title(title)
    fig.tight_layout()
    show()


_CV_LABELS = {
    "LOPO": "Leave-One-Patient-Out",
    "LORO": "Leave-One-Recording-Out",
    "LOLO": "Leave-One-Lead-Out",
    "10-fold-subject": "10-fold cross-validation (by patient)",
    "circular": "Circular (no cross-validation)",
    "external": "Out-of-sample estimate",
}


def cv_label(cv_mode: str | None, has_folds: bool = False) -> str:
    """Readable name of a cross-validation mode (e.g. 'LOPO', '10-fold', 'circular')."""
    if cv_mode is None:
        return "Cross-validation" if has_folds else "Whole data"
    if cv_mode in _CV_LABELS:
        return _CV_LABELS[cv_mode]
    if cv_mode.endswith("-fold") and cv_mode[: -len("-fold")].isdigit():
        return f"{cv_mode} cross-validation"
    return cv_mode


def _has_folds(recordings: pd.DataFrame) -> bool:
    return "fold" in recordings and bool((recordings["fold"] != -1).any())


def pairtype_estimate(recordings: pd.DataFrame) -> tuple[pd.Series | None, str]:
    """
    Reference model: predict each recording by the mean signal of its pairType
    (an intercept per pairType). With folds, the means come from the other folds.

    Returns (estimate, "") or (None, reason) if the model cannot predict every
    recording (no pairType column, missing labels, a single pairType, or a held-out
    pairType that does not occur in the training folds).
    """
    if "pairType" not in recordings:
        return None, "no pairType column"
    if recordings["pairType"].isna().any():
        return None, "missing pairType labels"
    if recordings["pairType"].nunique() < 2:
        return None, "only one pairType"

    if not _has_folds(recordings):
        means = recordings.groupby("pairType")["signal"].mean()
        return recordings["pairType"].map(means), ""

    estimate = pd.Series(np.nan, index=recordings.index)
    for fold in recordings["fold"].unique():
        test = recordings["fold"] == fold
        means = recordings.loc[~test].groupby("pairType")["signal"].mean()
        missing = set(recordings.loc[test, "pairType"]) - set(means.index)
        if missing:
            return None, (
                f"pairType(s) {sorted(missing)} of fold {fold} not in its training folds"
            )
        estimate[test] = recordings.loc[test, "pairType"].map(means)
    return estimate, ""


def _compare_with_pairtype_model(recordings: pd.DataFrame) -> dict | None:
    """Median absolute residuals and RMSE of the mapping vs the pairType model."""
    reference, reason = pairtype_estimate(recordings)
    if reference is None:
        print(f"Channel Type model comparison skipped: {reason}.")
        return None

    recordings["signal_estimate_pairType"] = reference
    abs_model = (recordings["signal"] - recordings["signal_estimate"]).abs()
    abs_pairtype = (recordings["signal"] - reference).abs()
    difference = abs_pairtype - abs_model
    if not (difference != 0).any():
        print("Channel Type model comparison skipped: identical residuals.")
        return None

    setting = "held-out folds" if _has_folds(recordings) else "in-sample"
    result = {
        "median_abs_residual_model": float(abs_model.median()),
        "median_abs_residual_pairType": float(abs_pairtype.median()),
        "median_difference": float(difference.median()),
        "rmse_model": float(np.sqrt(np.mean(abs_model**2))),
        "rmse_pairType": float(np.sqrt(np.mean(abs_pairtype**2))),
    }
    print(f"Mapping vs Channel Type intercept model ({setting}), n = {len(abs_model)}:")
    print(
        f"  median |residual|: mapping = {result['median_abs_residual_model']:.4g}, "
        f"Channel Type = {result['median_abs_residual_pairType']:.4g}"
    )
    print(
        f"  RMSE: mapping = {result['rmse_model']:.4g}, "
        f"Channel Type = {result['rmse_pairType']:.4g}"
    )
    return result


def plot_results_light(
    results: ResultsInput | Sequence[ResultsInput],
    convert_to_signal: bool = False,
    report_file: str | Path = "results_light_report.html",
    title: str = "BSS mapping results (summary)",
    min_records_per_hemi: int = 3,
    images: Sequence[tuple[str | Path, str]] = (),
    extra_plots: Sequence[Callable[[], None]] = (),
    cv_mode: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Summarize mapping results in an HTML report.

    Args:
        results: result CSV path(s) or DataFrame(s) with columns ``scores_hat`` and
            ``signal`` (plus ``ID``/``Hemi`` or ``hemi_ID``, and optionally ``fold``).
            ``hemi_ID`` is rebuilt from ``ID``/``Hemi`` when these are present.
        convert_to_signal: if True, convert ``scores_hat`` to ``signal_estimate``
            with a linear model (fold-wise on held-out folds if folds are present).
        report_file: path of the HTML report.
        title: report title.
        min_records_per_hemi: minimum number of recordings for a per-hemi correlation.
        images: ``(png_path, caption)`` pairs appended to the report after the
            plots (e.g. BrainDeer screenshots). Points of the scatter plot whose
            recording-field screenshot is among them become clickable (see
            :mod:`bss_mapper.screenshot_links`).
        extra_plots: functions that each draw a figure (in the report's style);
            added after the analyses, before ``images``.
        cv_mode: cross-validation mode ('LOPO', 'LORO', 'LOLO', '10-fold',
            '10-fold-subject', 'circular', 'external', ...), used as the title of the scatter plot.
            If None, 'Cross-validation' or 'Whole data' is used depending on folds.

    Returns:
        (recordings, lead_results): the analysed recordings (with
        ``signal_estimate`` if converted) and the per-hemi correlations (empty if
        only one hemi_ID is available).
    """
    recordings = load_results(results)
    # (Re)build hemi_ID from ID/Hemi when available: tables of different recording
    # types may number their hemispheres independently.
    if {"ID", "Hemi"}.issubset(recordings.columns):
        recordings["hemi_ID"] = recordings.groupby(["ID", "Hemi"]).ngroup()
    elif "hemi_ID" not in recordings:
        raise ValueError("Results need either 'hemi_ID' or 'ID' and 'Hemi' columns.")

    with (
        html_report(
            report_file, title, black_background=True, show_captions=False
        ) as report,
        sns.axes_style("darkgrid", rc=_DARK_STYLE),
        sns.plotting_context("notebook", rc=FONT_RC),
        sns.color_palette("deep"),
    ):
        lead_results = pd.DataFrame()
        if "signal" not in recordings.columns:
            # e.g. an external cohort without recorded signals: images only
            print("No recorded signal: correlation analyses skipped.")
        else:
            values = recordings[["scores_hat", "signal"]].replace([np.inf, -np.inf], np.nan)
            valid = values.notna().all(axis=1)
            recordings = recordings[valid].reset_index(drop=True)

            if convert_to_signal:
                recordings["signal_estimate"] = to_signal_estimate(recordings)
                estimate_column, xlabel = "signal_estimate", "Signal estimate"
            else:
                estimate_column, xlabel = "scores_hat", "Score estimate (scores_hat)"

            # predictive R^2 is only meaningful for held-out (fold-wise) estimates
            # on the signal scale
            has_folds = _has_folds(recordings)
            r2 = None
            if has_folds and convert_to_signal:
                r2 = out_of_sample_r2(recordings["signal"], recordings["signal_estimate"])
            elif has_folds:
                print("R^2 not reported: scores_hat is not on the signal scale.")

            urls = image_links(recordings, images)
            _plot_scatter(
                recordings,
                estimate_column,
                xlabel,
                cv_label(cv_mode, has_folds),
                r2,
                urls,
            )

            lead_results = pd.DataFrame()
            if recordings["hemi_ID"].nunique() > 1:
                lead_results = hemi_rank_correlations(
                    recordings, estimate_column, min_records_per_hemi
                )
                _plot_violin(lead_results, "Within hemi_ID")
            else:
                print("Only one hemi_ID available: per-hemi correlations skipped.")

            if convert_to_signal:
                _compare_with_pairtype_model(recordings)
            else:
                print(
                    "Channel Type model comparison skipped: needs signal_estimate "
                    "(convert_to_signal=True)."
                )

        for draw in extra_plots:
            draw()
            show()

        if any(Path(path).is_file() for path, _ in images):
            report.add_note(
                "Screenshots made with BrainDeer: "
                f'<a href="{BRAINDEER_DOCS}" target="_blank" rel="noopener">'
                f"{BRAINDEER_DOCS}</a>"
            )
        for k, (path, caption) in enumerate(images):
            if Path(path).is_file():
                report.add_image(path, caption, anchor=image_anchor(k))

    return recordings, lead_results
