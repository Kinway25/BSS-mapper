"""Plots for bipolar LFP mapping results (collected into an HTML report)."""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm

# from sklearn.metrics import mean_squared_error
import statsmodels.formula.api as smf
from scipy.optimize import curve_fit
from scipy.stats import binomtest, pearsonr, spearmanr, wilcoxon
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split

from bss_mapper.dataframe_methods import compute_matched_difference
from bss_mapper.report import html_report
from bss_mapper.report import show as _show
from bss_mapper.roi import (
    compute_average_distance_to_averaged_channels,
    compute_averaged_channels,
    compute_interelectrode_distances,
    compute_third_level_distance,
)

sns.set()  # global seaborn style for all plots

RINGS = ["12", "13", "02", "03", "23", "01"]
INTERLEVEL_SEGMENTS = ["1A2A", "1B2B", "1C2C"]
WITHIN_SEGMENTS = [["1A1B", "1B1C", "1A1C"], ["2A2B", "2B2C", "2A2C"]]
SWEETSPOT_CAIRE = np.array([12.5575, -13.3805, -6.0563])

# MEDIAN_DISTANCE = 2.11554  # JBK92 (no prominent ECG-like artifact)
# MEDIAN_DISTANCE = 2.1905830005708395  # all Percept?


def _get_filename(params, recording_type, is_mono=False):
    suffix = "_mono" if is_mono else ""
    return (
        f"{recording_type}_{params['stat_params']['test_type']}_"
        f"{params['stat_params']['test_against']}_recordings_results{suffix}_"
        f"{params['Nmap_thresholding']['NmapThreshold']}_{params['threshold_factor']}.csv"
    )


def correct_for_record_direction(recordings, in_folds=True):
    """
    Apply a linear transformation of an abstract scores_hat to the signal estimate, accounting for directionality of the recording
    """
    if in_folds:
        recordings["signalOrig"] = recordings["signal"]
        recordings_copy = recordings.copy()

        for fold_i in recordings["fold"].unique():
            recordings_train = recordings[recordings["fold"] != fold_i]
            recordings_test = recordings_copy[recordings_copy["fold"] == fold_i]

            model, r_squared = linear_regression_with_fixed_effects(
                recordings_train, "signal", ["Direction"], covariates=["scores_hat"]
            )

            # this is a bit confusing because of the name re-use, but scores_hat is not actual scores_hat, now it is just a signal estimate
            recordings_copy.loc[recordings_copy["fold"] == fold_i, "scores_hat"] = (
                model.predict(recordings_test)
            )
            # print("Original Model R2: ", r_squared)
            # print(model.summary())
        recordings = recordings_copy
    else:
        model, r_squared = linear_regression_with_fixed_effects(
            recordings, "signal", ["Direction"], covariates=["scores_hat"]
        )
        recordings["scores_hat"] = model.predict(recordings)
        # print(model.summary())
        # print("Original Model R2: ", r_squared)

    return recordings


def perform_logistic_regression_and_evaluate(df, feature_col, target_col):
    """
    Fits a logistic regression model, plots a confusion matrix,
    and computes sensitivity and specificity based on two specified
    columns of a pandas DataFrame.

    Args:
        df (pd.DataFrame): The input pandas DataFrame.
        feature_col (str): The name of the column to use as the feature (X).
                           This column will be reshaped to (n_samples, 1).
        target_col (str): The name of the column to use as the target (y).
                          This column should contain binary values (e.g., 0/1).

    Returns:
        None: Prints metrics and displays plots directly.
    """
    # Ensure the target column is binary
    if not df[target_col].isin([0, 1]).all():
        print(
            f"Warning: Target column '{target_col}' contains non-binary values. "
            "Logistic Regression expects binary (0 or 1) targets."
        )
        # Attempt to convert to binary if possible, or raise an error
        try:
            df[target_col] = df[target_col].astype(int)
            if not df[target_col].isin([0, 1]).all():
                raise ValueError(
                    "Target column could not be converted to binary (0/1)."
                )
        except ValueError as e:
            print(f"Error: Could not convert target column to binary. {e}")
            return

    # Prepare the data
    # Reshape feature_col to a 2D array as scikit-learn expects
    X = df[[feature_col]].values
    y = df[target_col].values

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f"Training set size: {len(X_train)} samples")
    print(f"Testing set size: {len(X_test)} samples\n")

    # Initialize and train the Logistic Regression model
    print("Fitting Logistic Regression model...")
    model = LogisticRegression(random_state=42)
    model.fit(X_train, y_train)
    print("Model fitting complete.\n")

    # Make predictions on the test set
    y_pred = model.predict(X_test)

    # Compute the confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(cm)
    print("\n")

    # Plot the confusion matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted 0", "Predicted 1"],
        yticklabels=["Actual 0", "Actual 1"],
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(f"Confusion Matrix for {feature_col} vs {target_col}")
    _show()

    # Calculate Sensitivity (True Positive Rate) and Specificity (True Negative Rate)
    # cm[0,0] = True Negatives (TN)
    # cm[0,1] = False Positives (FP)
    # cm[1,0] = False Negatives (FN)
    # cm[1,1] = True Positives (TP)

    TN, FP, FN, TP = cm.ravel()

    # Sensitivity = TP / (TP + FN)
    sensitivity = TP / (TP + FN) if (TP + FN) != 0 else 0
    # Specificity = TN / (TN + FP)
    specificity = TN / (TN + FP) if (TN + FP) != 0 else 0

    print(f"Sensitivity: {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}\n")


def plot_scatter_regression(
    x_column,
    y_column,
    title="Model Score vs Signal",
    xlabel="Signal Estimate",
    ylabel="Signal",
):

    plt.figure(figsize=(5, 5))
    plt.scatter(
        x_column, y_column, alpha=1.0, color="orange", s=20
    )  # Add label for legend

    # add the total regression
    X = x_column
    y = y_column
    X = sm.add_constant(X)
    model = sm.OLS(y, X).fit()

    res_pears = pearsonr(x_column, y_column)
    res_spear = spearmanr(x_column, y_column)
    pearson_r = res_pears.statistic
    pearson_p = res_pears.pvalue
    spearman_rho = res_spear.statistic
    spearman_p = res_spear.pvalue

    plt.plot(
        x_column, model.predict(X), color="black", alpha=1.0, linewidth=4
    )  # Use seaborn palette for colors

    plt.text(
        0.05,
        0.90,
        f"Pearson's R = {pearson_r:.2f}, p = {pearson_p:.5f}",
        transform=plt.gca().transAxes,
        fontsize=10,
    )  # Positioning
    plt.text(
        0.05,
        0.85,
        f"Spearman's Rho = {spearman_rho:.2f}, p = {spearman_p:.5f}",
        transform=plt.gca().transAxes,
        fontsize=10,
    )  # Positioning

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    # plt.legend()  # Show the legend
    plt.legend([], [], frameon=False)
    plt.tight_layout()
    _show()


def plot_box_and_violin(df, variable, title=" ", label="Variable"):

    plt.figure(figsize=(3, 5))

    # Box Plot on the other half
    sns.boxplot(
        y=variable,
        data=df,
        width=0.2,
        boxprops={"zorder": 2},
        color="white",
        orient="v",
        ax=plt.gca(),
        whis=[0, 100],
        showfliers=False,
    )
    for box in plt.gca().artists:
        box.set_clip_path(
            plt.Rectangle((0.0, 0), width=0.5, height=1, transform=plt.gca().transAxes)
        )

    # Half Violin Plot
    sns.violinplot(
        y=variable,
        data=df,
        inner=None,
        color="lightgray",
        cut=0,
        scale="width",
        orient="v",
        ax=plt.gca(),
    )
    for violin in plt.gca().collections:
        violin.set_clip_path(
            plt.Rectangle((0.5, 0), width=0.5, height=1, transform=plt.gca().transAxes)
        )

    # Scatter plot for individual points
    sns.stripplot(y=variable, data=df, c=df["colors"], zorder=3, size=8, jitter=0.2)

    # if variable == 'distance_discrepancy':
    #     plt.ylim(0, 6)  # Set x-axis from 0 to 120

    plt.title(title)
    plt.ylabel(label)
    plt.tight_layout()
    _show()


def find_min_and_nearby_entries_ignore_nan(vector, percentage_increase):
    """
    Finds the index of the minimum entry in a NumPy vector (ignoring NaNs)
    and the indices of all other entries that are no more than X% larger than this minimal entry.

    Args:
        vector (np.array): The input NumPy vector, which may contain NaNs.
        percentage_increase (float): The maximum allowed percentage increase
                                     from the minimum entry (e.g., 10 for 10%).

    Returns:
        tuple: A tuple containing:
            - min_index (int or None): The index of the minimum entry (or None if no valid minimum).
            - min_value (float or None): The value of the minimum entry (or None if no valid minimum).
            - nearby_indices (np.array): An array of indices of entries that are
                                         no more than X% larger than the minimum, ignoring NaNs.
            - nearby_values (np.array): An array of values corresponding to nearby_indices.
    """
    if not isinstance(vector, np.ndarray):
        raise TypeError("Input must be a NumPy array.")
    if vector.size == 0:
        return None, None, np.array([]), np.array([])  # Handle empty vector
    if not isinstance(percentage_increase, (int, float)) or percentage_increase < 0:
        raise ValueError("percentage_increase must be a non-negative number.")

    # Find the minimum entry, ignoring NaNs
    # np.nanargmin returns the index of the minimum non-NaN value
    # If all values are NaN, it raises a ValueError, which we should handle.
    try:
        min_index = np.nanargmin(vector)
        min_value = vector[min_index]
    except ValueError:
        # This occurs if the array contains only NaNs or is empty after filtering NaNs
        return None, None, np.array([]), np.array([])

    # Calculate the threshold value
    threshold = min_value * (1 + percentage_increase / 100)

    # Find all non-NaN entries that meet the criteria
    # We also explicitly check for non-NaN values using ~np.isnan(vector)
    valid_indices = np.where(
        (~np.isnan(vector)) & (vector >= min_value) & (vector <= threshold)
    )[0]
    nearby_indices = valid_indices
    nearby_values = vector[nearby_indices]

    return min_index, min_value, nearby_indices, nearby_values


def plot_grouped_histograms(
    df: pd.DataFrame, numerical_column: str, categorical_column: str
):
    """
    Generates histogram plots for a numerical column, grouped by the categories
    in another categorical column of a pandas DataFrame.

    Args:
        df: The pandas DataFrame containing the data.
        numerical_column: The name of the column with numerical data for the histograms.
        categorical_column: The name of the column with categorical data for grouping.
    """
    if numerical_column not in df.columns:
        raise ValueError(
            f"Numerical column '{numerical_column}' not found in DataFrame."
        )
    if categorical_column not in df.columns:
        raise ValueError(
            f"Categorical column '{categorical_column}' not found in DataFrame."
        )
    if not pd.api.types.is_numeric_dtype(df[numerical_column]):
        raise ValueError(f"Column '{numerical_column}' must be numeric.")
    if not pd.api.types.is_categorical_dtype(
        df[categorical_column]
    ) and not pd.api.types.is_object_dtype(df[categorical_column]):
        raise ValueError(
            f"Column '{categorical_column}' must be categorical or object (string)."
        )

    categories = df[categorical_column].unique()
    num_categories = len(categories)

    # Determine the number of rows and columns for the subplot grid
    n_cols = min(3, num_categories)
    n_rows = math.ceil(num_categories / n_cols)

    fig, axes = plt.subplots(
        nrows=n_rows, ncols=n_cols, figsize=(6 * n_cols, 4 * n_rows)
    )
    axes = axes.flatten()  # Flatten the axes array for easy indexing

    for i, category in enumerate(categories):
        subset = df[df[categorical_column] == category][numerical_column]
        sns.histplot(
            subset, ax=axes[i], kde=True
        )  # You can remove kde=True if you don't want the kernel density estimate
        axes[i].set_title(f"Beta Power (el. norm) for {category}")
        axes[i].set_xlabel(numerical_column)
        axes[i].set_ylabel("Frequency")
        # axes[i].set_xlim([0.0,50.0])
        axes[i].set_xlim([0.0, 1.0])

    # Remove any unused subplots
    if num_categories < len(axes):
        for j in range(num_categories, len(axes)):
            fig.delaxes(axes[j])

    plt.tight_layout()
    _show()


def fit_linear_model_and_compute_rmse(X, y, in_folds=False):
    """
    Fits a linear regression model and computes the root mean squared error (RMSE).

    Args:
        X (array-like): Input features (independent variables).
        y (array-like): Target values (dependent variable).

    Returns:
        tuple: A tuple containing the fitted model and the RMSE.
    """

    # Reshape X if it's a 1D array (single feature)
    if len(X.shape) == 1:
        X = X.reshape(-1, 1)

    # Reshape y if it's a 1D array
    if len(y.shape) == 1:
        y = y.reshape(-1, 1)

    # Create and fit the linear regression model
    model = LinearRegression()
    model.fit(X, y)

    # Make predictions
    y_pred = model.predict(X)

    # Compute the RMSE
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    abs_err = abs(y - y_pred)
    resid = y - y_pred

    return model, rmse, abs_err, resid


def fit_logarithmic_model_and_compute_rmse(X, y):
    """
    Fits a logarithmic regression model (y = a + b*ln(X)) and computes RMSE.

    Args:
        X (array-like): Input features. Must be positive (> 0).
        y (array-like): Target values.

    Returns:
        tuple: (fitted_model, rmse, absolute_error, residuals)
    """
    # Ensure X and y are numpy arrays
    X = np.array(X)
    y = np.array(y)

    # Check for non-positive values which would break np.log
    if np.any(X <= 0):
        raise ValueError(
            "Logarithmic models require all X values to be greater than 0."
        )

    # Reshape X if it's a 1D array
    if X.ndim == 1:
        X = X.reshape(-1, 1)

    # Reshape y if it's a 1D array
    if y.ndim == 1:
        y = y.reshape(-1, 1)

    # Transform X to ln(X)
    X_log = np.log(X)

    # Create and fit the linear regression model on the transformed data
    model = LinearRegression()
    model.fit(X_log, y)

    # Make predictions using the log-transformed input
    y_pred = model.predict(X_log)

    # Compute metrics
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    abs_err = np.abs(y - y_pred)
    resid = y - y_pred

    return model, rmse, abs_err, resid, y_pred


# def fit_exponential_model_safe(X, y, epsilon=1e-9):
#     """
#     Fits an exponential model with a fix for zero or negative y-values.

#     Args:
#         X (array-like): Input features.
#         y (array-like): Target values (may contain zeros).
#         epsilon (float): Small constant to add to y to allow log transformation.
#     """
#     X = np.array(X)
#     y = np.array(y)

#     # Reshape
#     if X.ndim == 1: X = X.reshape(-1, 1)
#     if y.ndim == 1: y = y.reshape(-1, 1)

#     # Shift y-values if any are non-positive
#     # Alternatively, you can always add epsilon for consistency
#     y_adjusted = y + epsilon

#     # Linearize: log(y + eps) = log(a) + bX
#     y_log = np.log(y + epsilon)

#     model = LinearRegression()
#     model.fit(X, y_log)
#     # Extract b and c for clarity
#     # model.coef_ is [c], model.intercept_ is ln(b)
#     c_param = model.coef_[0]
#     b_param = np.exp(model.intercept_)

#     c_param = 0.5
#     # Predict: y = b * exp(cx) - epsilon (to correct for the shift)
#     y_pred = b_param * np.exp(c_param * X) - epsilon
#     print(b_param,c_param)

#     # Compute metrics
#     rmse = np.sqrt(mean_squared_error(y, y_pred))
#     abs_err = np.abs(y - y_pred)
#     resid = y - y_pred

#     return model, rmse, abs_err, resid, y_pred


def fit_simple_exponential_model(X, y, epsilon=1e-9):
    """
    Fits y = b * exp(cx) by linearizing to ln(y) = ln(b) + cx.

    Args:
        X (array-like): Independent variable.
        y (array-like): Dependent variable (handles zeros via epsilon).
        epsilon (float): Offset to prevent log(0).
    """
    X = np.array(X)
    y = np.array(y)

    # Reshape for sklearn compatibility
    X_fit = X.reshape(-1, 1) if X.ndim == 1 else X

    # Apply epsilon and log transform
    # ln(y) = ln(b) + cx
    y_log = np.log(y + epsilon)

    model = LinearRegression()
    model.fit(X_fit, y_log)

    # Extract b and c for clarity
    # model.coef_ is [c], model.intercept_ is ln(b)
    c_param = model.coef_[0]
    b_param = np.exp(model.intercept_)

    # Predict: y = b * exp(cx) - epsilon (to correct for the shift)
    y_pred = b_param * np.exp(c_param * X) - epsilon

    # Compute metrics
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    abs_err = np.abs(y - y_pred)
    resid = y - y_pred

    return model, rmse, abs_err, resid


def simple_exp_func(x, b, c):
    return b * np.exp(c * x)


def fit_exponential_for_rmse(X, y):
    X = np.array(X).flatten()
    y = np.array(y).flatten()

    # We use the linearized log-fit as a 'starting guess' (p0)
    # This gives the optimizer a massive head start
    log_model, _, _, _ = fit_simple_exponential_model(X, y)  # From previous code
    initial_guess = [np.exp(log_model.intercept_), log_model.coef_[0]]

    # curve_fit minimizes (y - f(x))^2 directly (Minimizes RMSE)
    popt, _ = curve_fit(simple_exp_func, X, y, p0=initial_guess)

    b_fit, c_fit = popt
    y_pred = simple_exp_func(X, b_fit, c_fit)

    rmse = np.sqrt(mean_squared_error(y, y_pred))
    return popt, rmse, y_pred


def intercept_regression(
    dataframe, dependent_variable, categorical_variables, covariates=None
):
    """
    Fits a linear regression model with fixed effects based on categorical variables.

    Args:
        dataframe (pd.DataFrame): The input DataFrame.
        dependent_variable (str): The name of the dependent variable.
        categorical_variables (list of str): List of column names representing categorical variables for fixed effects.
        covariates (list of str, optional): List of column names representing continuous covariates. Defaults to None.

    Returns:
        tuple: A tuple containing the fitted regression model and the R-squared value.
    """

    formula = f"{dependent_variable} ~ 1"  # Start with an intercept

    if covariates:
        formula += " + " + " + ".join(covariates)

    for cat_var in categorical_variables:
        formula += f" + C({cat_var})"  # Add categorical variables as fixed effects

    try:
        model = smf.ols(formula, data=dataframe).fit()
        r_squared = r2_score(dataframe[dependent_variable], model.predict(dataframe))
        return model, r_squared
    except Exception as e:
        print(f"An error occurred: {e}")
        return None, None


def linear_regression_with_fixed_effects(
    dataframe, dependent_variable, categorical_variables, covariates=None
):
    """
    Fits a linear regression model with fixed effects based on categorical variables.

    Args:
        dataframe (pd.DataFrame): The input DataFrame.
        dependent_variable (str): The name of the dependent variable.
        categorical_variables (list of str): List of column names representing categorical variables for fixed effects.
        covariates (list of str, optional): List of column names representing continuous covariates. Defaults to None.

    Returns:
        tuple: A tuple containing the fitted regression model and the R-squared value.
    """

    formula = f"{dependent_variable} ~ 1"  # Start with an intercept

    if covariates:
        formula += " + " + " + ".join(covariates)

    for cat_var in categorical_variables:
        formula += f" + C({cat_var}) + C({cat_var}):scores_hat"  # Add categorical variables as fixed effects

    try:
        model = smf.ols(formula, data=dataframe).fit()
        r_squared = r2_score(dataframe[dependent_variable], model.predict(dataframe))
        return model, r_squared
    except Exception as e:
        print(f"An error occurred: {e}")
        return None, None


def plot_results(
    params,
    recording_types,
    trasparency_threshold=0.5,
    color_by_channel=False,
    find_match=False,
    DBS_cohort=True,
    mapping_mode="bi",
    report_file=None,
):
    """
    Visualization of bipolar LFP mapping results, saved as a single HTML report.

    Same arguments and return values as :func:`_plot_results`. ``report_file``
    defaults to the results file name with an ``_report.html`` suffix.
    """
    if report_file is None:
        stem = _get_filename(
            params, "_".join(recording_types), is_mono=(mapping_mode == "mono")
        ).removesuffix(".csv")
        report_file = f"{stem}_report.html"
    title = (
        f"BSS mapping results: {', '.join(recording_types)} "
        f"({params['stat_params']['test_type']}, {mapping_mode}polar)"
    )
    with html_report(report_file, title, params):
        return _plot_results(
            params,
            recording_types,
            trasparency_threshold=trasparency_threshold,
            color_by_channel=color_by_channel,
            find_match=find_match,
            DBS_cohort=DBS_cohort,
            mapping_mode=mapping_mode,
        )


def _plot_results(
    params,
    recording_types,
    trasparency_threshold=0.5,
    color_by_channel=False,
    find_match=False,
    DBS_cohort=True,
    mapping_mode="bi",
):
    """
    Visualization of bipolar LFP mapping results

    Args:
        params: dict, input parameters
        recording_types: list, recording directions, e.g. ['axial','transversal']
        trasparency_threshold: float, optional, correlation threshold above which datapoints have lower alpha
        color_by_channel: bool, optional, if true, datapoints are colored by channel type (instead of electrode ID)
        find_match: bool, optional, if true, matches electrodes based on signals and signal estimates to compute identification error in mm
        DBS_cohort: bool
        mapping_mode: str.

    Returns:
        str, full path to the result table containing lead-wise results
        str, full path to the result table containing channel-wise results
    """

    # 1. Load and Prepare Data
    data_frames = []
    for r_type in recording_types:
        fname = _get_filename(params, r_type, is_mono=(mapping_mode == "mono"))
        tmp_df = pd.read_csv(fname)
        print(fname)
        tmp_df["Direction"] = "Axial" if r_type == "axial" else "Transversal"
        data_frames.append(tmp_df)

    recordings = pd.concat(data_frames, axis=0, ignore_index=True)

    # visualize signal distribution
    # plot_grouped_histograms(recordings, 'signal', 'Direction')

    # missing to zero
    # recordings['scores_hat'] = recordings['scores_hat'].fillna(0)

    # drop nans
    recordings.replace([np.inf, -np.inf], np.nan, inplace=True)
    recordings_only_predicted = recordings.dropna()
    recordings_only_predicted = recordings_only_predicted.reset_index(drop=True)
    print(
        "N of predicted recordings: ",
        recordings_only_predicted.shape[0],
        "/",
        recordings.shape[0],
    )

    if params["stat_params"]["test_type"] == "Odds Ratio":
        return perform_logistic_regression_and_evaluate(
            recordings_only_predicted, "scores_hat", "signal"
        )

    # Get unique hemi_ID values
    recordings_only_predicted["hemi_ID"] = recordings_only_predicted.groupby(
        ["ID", "Hemi"]
    ).ngroup()

    # recordings_only_predicted['hemi_ID'] = recordings_only_predicted.groupby(['channel', 'Hemi']).ngroup()
    # recordings_only_predicted['fold'] = recordings_only_predicted['hemi_ID']

    recordings_only_predicted = recordings_only_predicted.sort_values(
        by="hemi_ID", ascending=True
    )
    hemi_ids = recordings_only_predicted["hemi_ID"].unique()

    if len(recording_types) == 2:
        recordings_only_predicted = correct_for_record_direction(
            recordings_only_predicted
        )

    # # compute average signal and scores_hat per channel
    # from utilities import compute_average_signal_and_estimate
    # average_signals, average_scores_hat = compute_average_signal_and_estimate(recordings_only_predicted)

    # # # compute model errors and residuals
    # if recordings['fold'][0] != -1:
    #     recordings_only_predicted['signalOrig'] = recordings_only_predicted['signal']
    #     recordings_only_predicted_copy = recordings_only_predicted.copy()

    #     for fold_i in recordings_only_predicted['fold'].unique():
    #         recordings_train = recordings_only_predicted[recordings_only_predicted['fold'] != fold_i]
    #         recordings_test = recordings_only_predicted_copy[recordings_only_predicted_copy['fold'] == fold_i]

    #         # this is a bit confusing because of the name re-use, but scores_hat is not actual scores_hat, now it is just a signal estimate
    #         # model, _, _, _ = fit_linear_model_and_compute_rmse(recordings_train['scores_hat'].values,recordings_train['signal'].values)
    #         # recordings_only_predicted_copy.loc[recordings_only_predicted_copy['fold'] == fold_i,'scores_hat'] = model.predict(recordings_test['scores_hat'].values.reshape(-1, 1))

    #         #model,  _, _, _, _ = fit_exponential_model_safe(recordings_train['scores_hat'].values, recordings_train['signal'].values)

    #         popt, _, _ = fit_exponential_for_rmse(recordings_train['scores_hat'].values, recordings_train['signal'].values)
    #         b_fit, c_fit = popt
    #         recordings_only_predicted_copy.loc[recordings_only_predicted_copy['fold'] == fold_i,'scores_hat'] = simple_exp_func(recordings_test['scores_hat'].values.reshape(-1, 1), b_fit, c_fit)

    #         #print("Original Model R2: ", r_squared)
    #         #print(model.summary())
    #     recordings_only_predicted = recordings_only_predicted_copy
    #     rmse = np.sqrt(mean_squared_error(recordings_only_predicted['signal'].values, recordings_only_predicted['scores_hat'].values))
    # else:
    #     # model, rmse, abs_err, resid = fit_linear_model_and_compute_rmse(recordings_only_predicted['scores_hat'].values, recordings_only_predicted['signal'].values)
    #     # recordings_only_predicted['scores_hat'] = model.predict(recordings['scores_hat'].values)

    #     #model, rmse, abs_err, resid, scores_hat_log = fit_exponential_model_safe(recordings_only_predicted['scores_hat'].values, recordings_only_predicted['signal'].values)

    #     popt, rmse, scores_hat_log = fit_exponential_for_rmse(recordings_only_predicted['scores_hat'].values, recordings_only_predicted['signal'].values)
    #     recordings_only_predicted['scores_hat'] = scores_hat_log

    # # th
    # model, rmse, abs_err, resid, scores_hat_log = fit_exponential_model_safe(recordings_only_predicted['scores_hat'].values, recordings_only_predicted['signal'].values)
    # recordings_only_predicted['scores_hat'] = scores_hat_log

    # store combined and corrected
    channel_results_file = (
        "Combined_"
        + params["stat_params"]["test_type"]
        + "_"
        + params["stat_params"]["test_against"]
        + "_recordings_results_"
        + str(params["Nmap_thresholding"]["NmapThreshold"])
        + "_"
        + str(params["threshold_factor"])
        + ".csv"
    )
    recordings_only_predicted.to_csv(channel_results_file, index=False)

    # correlation over all datapoints
    res_pears = pearsonr(
        recordings_only_predicted["scores_hat"], recordings_only_predicted["signal"]
    )
    res_spear = spearmanr(
        recordings_only_predicted["scores_hat"], recordings_only_predicted["signal"]
    )

    print("Pearson's r': ", res_pears.statistic, "  p: ", res_pears.pvalue)
    print("Spearman's r': ", res_spear.statistic, "  p: ", res_spear.pvalue)

    # print("RMSE: ", rmse)
    # return True

    # # compute R2 for post-hoc corrected models
    # model, r_squared = linear_regression_with_fixed_effects(recordings_only_predicted, 'signal', ['pairType'], covariates=['scores_hat'])
    # print("Channel type corrected R2: ", r_squared)

    # model, r_squared = linear_regression_with_fixed_effects(recordings_only_predicted, 'signal', ['hemi_ID'], covariates=['scores_hat'])
    # print("Hemi ID corrected R2: ", r_squared)

    # model, r_squared = linear_regression_with_fixed_effects(recordings_only_predicted, 'signal', ['hemi_ID','pairType'], covariates=['scores_hat'])
    # print("Hemi ID and channel type corrected R2: ", r_squared)

    if DBS_cohort:
        pass

    if find_match:
        average_channel_coords = compute_averaged_channels(recordings_only_predicted)

        # compute distances between all electrodes
        interelectrode_distances, average_distance, median_distance = (
            compute_interelectrode_distances(
                recordings_only_predicted, RINGS, INTERLEVEL_SEGMENTS, WITHIN_SEGMENTS
            )
        )

        distance_discrepancy = np.full(len(hemi_ids), np.nan)
        min_mean_abs_diffs = np.full(len(hemi_ids), np.nan)
        own_mean_abs_diffs = np.full(len(hemi_ids), np.nan)

    """ plot correlation over all datapoints """
    plt.figure(figsize=(5, 5))
    colors = sns.color_palette("Set2", n_colors=20)  # Or tab20b, tab20c
    repeated_colors = [colors[i % 20] for i in range(len(hemi_ids))]

    # recreate lead results
    lead_results = pd.DataFrame(index=range(len(hemi_ids)))
    lead_results["colors"] = repeated_colors

    channels = recordings_only_predicted["channel"].unique()

    # 1. Calculate correlations and store them with hemi_ids
    for counter, hemi_id in enumerate(hemi_ids):
        subset = recordings_only_predicted[
            recordings_only_predicted["hemi_ID"] == hemi_id
        ]

        if (
            subset["scores_hat"].isnull().any()
            or subset["signal"].isnull().any()
            or np.isinf(subset["scores_hat"]).any()
            or np.isinf(subset["signal"]).any()
        ):
            print(f"Skipping hemi_ID {hemi_id} due to NaN or Inf values.")
            continue
        elif len(subset["scores_hat"]) < 6:
            # print(f"Skipping hemi_ID {hemi_id} due to low number of estimated recordings.")
            continue  # Skip to the next iteration

        if find_match:
            # check which electrode has the most similar actual signals across the channels

            mean_abs_diffs = np.zeros(len(hemi_ids), float)
            matches = 0

            for i, hemi_id_inner in enumerate(hemi_ids):
                subset_2 = recordings_only_predicted[
                    recordings_only_predicted["hemi_ID"] == hemi_id_inner
                ]
                if len(subset_2["scores_hat"]) < 6:
                    mean_abs_diffs[i] = np.nan
                    continue

                # at least match for 6 channels!
                mean_abs_diffs[i] = compute_matched_difference(
                    subset, subset_2, "channel", "scores_hat", "signal"
                )
                matches += 1

            if matches < 10:
                print("Too few electrodes tested!")

            perc_threshold = 20
            min_index, min_value, nearby_indices, nearby_values = (
                find_min_and_nearby_entries_ignore_nan(mean_abs_diffs, perc_threshold)
            )

            min_mean_abs_diffs[counter] = mean_abs_diffs[min_index]

            # check
            subset_matched = recordings_only_predicted[
                recordings_only_predicted["hemi_ID"] == hemi_ids[min_index]
            ]

            # correlation check: the match is discarded if corr < threshold
            merged_df = pd.merge(
                subset[["channel", "scores_hat"]],
                subset_matched[["channel", "signal"]],
                on="channel",
                how="inner",
            )
            corr, _ = spearmanr(merged_df["scores_hat"], merged_df["signal"])

            total_el_channel_dist = 0
            computed_dist = 0

            # compute distances between each ring channel
            for ring_channel in RINGS:
                channel_subset = subset[subset["channel"] == ring_channel]
                channel_subset_matched = subset_matched[
                    subset_matched["channel"] == ring_channel
                ]

                if (not channel_subset.empty) and not (channel_subset_matched.empty):
                    total_el_channel_dist = total_el_channel_dist + np.sqrt(
                        (
                            channel_subset["MidPoint_X"].values[0]
                            - channel_subset_matched["MidPoint_X"].values[0]
                        )
                        ** 2
                        + (
                            channel_subset["MidPoint_Y"].values[0]
                            - channel_subset_matched["MidPoint_Y"].values[0]
                        )
                        ** 2
                        + (
                            channel_subset["MidPoint_Z"].values[0]
                            - channel_subset_matched["MidPoint_Z"].values[0]
                        )
                        ** 2
                    )

                    computed_dist += 1

            # averaged midpoints of segments
            channel_subset = subset[subset["channel"].isin(INTERLEVEL_SEGMENTS)]
            channel_subset_matched = subset_matched[
                subset_matched["channel"].isin(INTERLEVEL_SEGMENTS)
            ]
            if channel_subset.shape[0] == 3 and channel_subset_matched.shape[0] == 3:
                # all three channels found, averaging
                channel_X = np.sum(channel_subset["MidPoint_X"]) / 3
                channel_Y = np.sum(channel_subset["MidPoint_Y"]) / 3
                channel_Z = np.sum(channel_subset["MidPoint_Z"]) / 3

                channel_matched_X = np.sum(channel_subset_matched["MidPoint_X"]) / 3
                channel_matched_Y = np.sum(channel_subset_matched["MidPoint_Y"]) / 3
                channel_matched_Z = np.sum(channel_subset_matched["MidPoint_Z"]) / 3

                total_el_channel_dist = total_el_channel_dist + np.sqrt(
                    (channel_X - channel_matched_X) ** 2
                    + (channel_Y - channel_matched_Y) ** 2
                    + (channel_Z - channel_matched_Z) ** 2
                )

                computed_dist += 1

            # within segments, check both levels separately
            for level in range(2):
                channel_subset = subset[subset["channel"].isin(WITHIN_SEGMENTS[level])]
                channel_subset_matched = subset_matched[
                    subset_matched["channel"].isin(WITHIN_SEGMENTS[level])
                ]

                if (
                    channel_subset.shape[0] == 3
                    and channel_subset_matched.shape[0] == 3
                ):
                    # all three channels found, averaging
                    channel_X = np.sum(channel_subset["MidPoint_X"]) / 3
                    channel_Y = np.sum(channel_subset["MidPoint_Y"]) / 3
                    channel_Z = np.sum(channel_subset["MidPoint_Z"]) / 3

                    channel_matched_X = np.sum(channel_subset_matched["MidPoint_X"]) / 3
                    channel_matched_Y = np.sum(channel_subset_matched["MidPoint_Y"]) / 3
                    channel_matched_Z = np.sum(channel_subset_matched["MidPoint_Z"]) / 3

                    total_el_channel_dist = total_el_channel_dist + np.sqrt(
                        (channel_X - channel_matched_X) ** 2
                        + (channel_Y - channel_matched_Y) ** 2
                        + (channel_Z - channel_matched_Z) ** 2
                    )

                    computed_dist += 1

            distance_discrepancy[counter] = total_el_channel_dist / computed_dist

        # 1. Calculate Spearman's correlation for the current group
        correlation, p_value = spearmanr(subset["scores_hat"], subset["signal"])

        lead_results.loc[hemi_id, "corr_coef"] = correlation
        lead_results.loc[hemi_id, "p-value"] = p_value
        lead_results.loc[hemi_id, "hemi_ID"] = hemi_id
        lead_results.loc[hemi_id, "Hemi"] = subset.iloc[0]["Hemi"]
        lead_results.loc[hemi_id, "ID"] = subset.iloc[0]["ID"]

        if DBS_cohort:
            lead_results.loc[hemi_id, "distance_3rd_level_to_sweetspot"] = (
                compute_third_level_distance(SWEETSPOT_CAIRE, subset)
            )
            lead_results.loc[hemi_id, "distance_to_average"] = (
                compute_average_distance_to_averaged_channels(
                    average_channel_coords, subset
                )
            )

        if find_match:
            own_mean_abs_diffs[counter] = (
                np.linalg.norm(np.abs(subset["signal"] - subset["scores_hat"]), ord=6)
                / subset.shape[0]
            )

            lead_results.loc[hemi_id, "distance_discrepancy"] = distance_discrepancy[
                counter
            ]
            lead_results.loc[hemi_id, "min_mean_abs_diffs"] = min_mean_abs_diffs[
                counter
            ]  # this is for outlier detection
            lead_results.loc[hemi_id, "own_mean_abs_diffs"] = own_mean_abs_diffs[
                counter
            ]  # this is an alternative to rank corr. coefficient

        N_instances = 0
        for i, channel in enumerate(channels):
            channel_subset = subset[subset["channel"] == channel]
            if not channel_subset.empty:
                N_instances += 1

        lead_results.loc[hemi_id, "channels_used"] = N_instances

        if correlation > trasparency_threshold:
            scatter_alpha = 0.1
            line_alpha = 0.15
            line_width = 1
        else:
            scatter_alpha = 1.0
            line_alpha = 1.0
            line_width = 2

        # 3. Calculate linear regression (still needed for the line)
        X = subset["scores_hat"]
        y = subset["signal"]
        X = sm.add_constant(X)
        model = sm.OLS(y, X).fit()

        # 3. Plot the current group using matplotlib
        if not color_by_channel:
            plt.scatter(
                subset["scores_hat"],
                subset["signal"],
                alpha=scatter_alpha,
                color=repeated_colors[hemi_id],
                s=20,
            )  # Add label for legend
            plt.plot(
                subset["scores_hat"],
                model.predict(X),
                color=repeated_colors[hemi_id],
                alpha=line_alpha,
                linewidth=line_width,
            )  # Use seaborn palette for colors

    if color_by_channel:
        # Get unique color values
        unique_colors = recordings_only_predicted["pairType"].unique()
        for i, color_value in enumerate(unique_colors):
            subset = recordings_only_predicted[
                recordings_only_predicted["pairType"] == color_value
            ]
            sns.scatterplot(x="scores_hat", y="signal", data=subset, label=color_value)

    # add the total regression
    X = recordings_only_predicted["scores_hat"]
    y = recordings_only_predicted["signal"]
    X = sm.add_constant(X)
    model = sm.OLS(y, X).fit()

    pearson_r = res_pears.statistic
    pearson_p = res_pears.pvalue
    spearman_rho = res_spear.statistic
    spearman_p = res_spear.pvalue
    plt.plot(
        recordings_only_predicted["scores_hat"],
        model.predict(X),
        color="black",
        alpha=1.0,
        linewidth=4,
    )  # Use seaborn palette for colors

    plt.text(
        0.05,
        0.90,
        f"Pearson's R = {pearson_r:.2f}, p = {pearson_p:.5f}",
        transform=plt.gca().transAxes,
        fontsize=10,
    )  # Positioning
    plt.text(
        0.05,
        0.85,
        f"Spearman's Rho = {spearman_rho:.2f}, p = {spearman_p:.5f}",
        transform=plt.gca().transAxes,
        fontsize=10,
    )  # Positioning

    plt.xlabel("Signal Estimate")
    plt.ylabel("Signal")
    plt.title(
        params["stat_params"]["test_type"]
        + " "
        + params["stat_params"]["test_against"]
        + " overall correlation"
    )
    plt.legend()  # Show the legend
    # plt.legend([],[], frameon=False)
    plt.tight_layout()
    _show()

    """ plot lead-wise rank correlations """

    if lead_results.isna().any().any():
        print("For some leads, rank correlations were not computed")
        lead_results = lead_results.dropna()
        lead_results = lead_results.reset_index(drop=True)

    print("Number of leads predicted: ", lead_results.shape[0])
    print("Median lead-wise rank corr: ", np.median(lead_results["corr_coef"].values))

    lead_results_file = (
        "Combined_"
        + params["stat_params"]["test_type"]
        + "_"
        + params["stat_params"]["test_against"]
        + "_lead_results_"
        + str(params["Nmap_thresholding"]["NmapThreshold"])
        + "_"
        + str(params["threshold_factor"])
        + ".csv"
    )
    lead_results.to_csv(lead_results_file, index=False)

    if find_match:
        print(
            "Average identification error: ",
            np.average(lead_results["distance_discrepancy"]),
        )
        print(
            "Median identification error: ",
            np.median(lead_results["distance_discrepancy"]),
        )
        print(
            "Max identification error: ", np.max(lead_results["distance_discrepancy"])
        )

        # remove rows with 0.0 discrepancy (compute their N and percentage)
        lead_results_miss = lead_results.loc[
            lead_results["distance_discrepancy"] != 0.0
        ]
        print(
            "Correctly identified ",
            lead_results.shape[0] - lead_results_miss.shape[0],
            " (",
            (lead_results.shape[0] - lead_results_miss.shape[0])
            * 100
            / lead_results.shape[0],
            "%) of electrodes",
        )
        # print(np.min(lead_results_miss['distance_discrepancy']),np.max(lead_results_miss['distance_discrepancy']),np.median(lead_results_miss['distance_discrepancy']))

        greater_than = np.sum(lead_results["distance_discrepancy"] > median_distance)
        less_than = np.sum(lead_results["distance_discrepancy"] < median_distance)
        n = greater_than + less_than  # We ignore values exactly equal to the median
        result = binomtest(k=greater_than, n=n, p=0.5, alternative="less")
        print(f"Values < {median_distance}: {less_than}")
        print(f"Total non-zero differences: {n}")
        print(
            "One-sided single-sample sign test against Median Distance: ", result.pvalue
        )

        stat, p_value = wilcoxon(
            lead_results_miss["distance_discrepancy"].values - median_distance,
            alternative="less",
        )
        print("Signed-Rank (on missed) against Median Distance: ", stat, p_value)

    # Create violin plots of leadwise rank corr
    plt.figure(figsize=(3, 5))

    # Box Plot on the other half
    sns.boxplot(
        y="corr_coef",
        data=lead_results,
        width=0.2,
        boxprops={"zorder": 2},
        color="white",
        orient="v",
        ax=plt.gca(),
        whis=[0, 100],
        showfliers=False,
    )
    for box in plt.gca().artists:
        box.set_clip_path(
            plt.Rectangle((0.0, 0), width=0.5, height=1, transform=plt.gca().transAxes)
        )

    # Half Violin Plot
    sns.violinplot(
        y="corr_coef",
        data=lead_results,
        inner=None,
        color="lightgray",
        cut=0,
        scale="width",
        orient="v",
        ax=plt.gca(),
    )
    for violin in plt.gca().collections:
        violin.set_clip_path(
            plt.Rectangle((0.5, 0), width=0.5, height=1, transform=plt.gca().transAxes)
        )

    # Scatter plot for individual points
    sns.stripplot(
        y="corr_coef",
        data=lead_results,
        c=lead_results["colors"],
        zorder=3,
        size=8,
        jitter=0.2,
    )

    plt.title(
        params["stat_params"]["test_type"] + "_" + params["stat_params"]["test_against"]
    )
    plt.ylabel("Spearman's Rank Correlation")
    plt.ylim(-1, 1)
    plt.tight_layout()
    _show()

    # compute model errors and residuals
    model, rmse, abs_err, resid = fit_linear_model_and_compute_rmse(
        recordings_only_predicted["scores_hat"].values,
        recordings_only_predicted["signal"].values,
    )
    abs_err = abs_err.flatten()

    plt.scatter(recordings_only_predicted["signal"].values, resid.flatten(), s=20)
    # plt.scatter(recordings_only_predicted['scores_hat'].values, resid.flatten(), s=20)

    plt.xlabel("Signal")
    plt.ylabel("Residuals")
    # plt.legend()  # Show the legend
    plt.legend([], [], frameon=False)
    plt.tight_layout()
    _show()

    recordings_only_predicted["abs_error"] = abs_err

    # averaging
    if mapping_mode == "bi":
        # compute coverage metrics
        recordings_only_predicted["T-map_proportion_min"] = np.minimum(
            recordings_only_predicted["T-map_proportion_RFI"],
            recordings_only_predicted["T-map_proportion_RFII"],
        )
        recordings_only_predicted["T-map_proportion_av"] = (
            recordings_only_predicted["T-map_proportion_RFI"]
            + recordings_only_predicted["T-map_proportion_RFII"]
        )
        recordings_only_predicted["W_sum_coverage_min"] = np.minimum(
            recordings_only_predicted["W_sum_coverage_RFI"],
            recordings_only_predicted["W_sum_coverage_RFII"],
        )
        recordings_only_predicted["W_sum_coverage_av"] = (
            recordings_only_predicted["W_sum_coverage_RFI"]
            + recordings_only_predicted["W_sum_coverage_RFII"]
        )
        recordings_only_predicted["T-map_coverage_av"] = (
            recordings_only_predicted["T-map_coverage_RFI"]
            + recordings_only_predicted["T-map_coverage_RFII"]
        )
        recordings_only_predicted["T-map_coverage_min"] = np.minimum(
            recordings_only_predicted["T-map_coverage_RFI"],
            recordings_only_predicted["T-map_coverage_RFII"],
        )

        res_pears_Tmap_cover_av = spearmanr(
            recordings_only_predicted["T-map_coverage_av"], abs_err
        )
        res_pears_Wsum_cover_av = spearmanr(
            recordings_only_predicted["W_sum_coverage_av"], abs_err
        )
        res_pears_Tmap_prop_av = spearmanr(
            recordings_only_predicted["T-map_proportion_av"], abs_err
        )

        # minimum
        res_pears_Tmap_cover_min = spearmanr(
            recordings_only_predicted["T-map_coverage_min"], abs_err
        )
        res_pears_Wsum_cover_min = spearmanr(
            recordings_only_predicted["W_sum_coverage_min"], abs_err
        )
        res_pears_Tmap_prop_min = spearmanr(
            recordings_only_predicted["T-map_proportion_min"], abs_err
        )

        print("----------------------")

        print(
            "Mean T-map Coverage vs RMSE: ",
            res_pears_Tmap_cover_av.statistic,
            "  p: ",
            res_pears_Tmap_cover_av.pvalue,
        )
        print(
            "Mean Wsum Coverage vs RMSE: ",
            res_pears_Wsum_cover_av.statistic,
            "  p: ",
            res_pears_Wsum_cover_av.pvalue,
        )
        print(
            "Mean T-map proportion: ",
            res_pears_Tmap_prop_av.statistic,
            "  p: ",
            res_pears_Tmap_prop_av.pvalue,
        )

        print("----------------------")

        print(
            "Min T-map Coverage vs RMSE: ",
            res_pears_Tmap_cover_min.statistic,
            "  p: ",
            res_pears_Tmap_cover_min.pvalue,
        )
        print(
            "Min Wsum Coverage vs RMSE: ",
            res_pears_Wsum_cover_min.statistic,
            "  p: ",
            res_pears_Wsum_cover_min.pvalue,
        )
        print(
            "Min T-map proportion: ",
            res_pears_Tmap_prop_min.statistic,
            "  p: ",
            res_pears_Tmap_prop_min.pvalue,
        )

    if DBS_cohort:
        print("--------- Electrode Level ----------")

        # performance vs distance to the average lead
        res_pearson_DA_DD = pearsonr(
            lead_results["distance_to_average"], lead_results["distance_discrepancy"]
        )
        res_spearman_DA_DD = spearmanr(
            lead_results["distance_to_average"], lead_results["distance_discrepancy"]
        )

        print(
            "Pearson IE vs DA: ",
            res_pearson_DA_DD.statistic,
            "  p: ",
            res_pearson_DA_DD.pvalue,
        )
        print(
            "Spearman IE vs DA: ",
            res_spearman_DA_DD.statistic,
            "  p: ",
            res_spearman_DA_DD.pvalue,
        )

        res_pearson_Rho_DD = pearsonr(
            lead_results["distance_to_average"], lead_results["corr_coef"]
        )
        res_spearman_Rho_DD = spearmanr(
            lead_results["distance_to_average"], lead_results["corr_coef"]
        )

        print(
            "Pearson Channel Ranking vs DA: ",
            res_pearson_Rho_DD.statistic,
            "  p: ",
            res_pearson_Rho_DD.pvalue,
        )
        print(
            "Spearman Channel Ranking vs DA: ",
            res_spearman_Rho_DD.statistic,
            "  p: ",
            res_spearman_Rho_DD.pvalue,
        )

        # res_pearson_SHD_DD = pearsonr(lead_results['distance_to_average'],lead_results['scores_hat_discrepancy'])
        # res_spearman_SHD_DD = spearmanr(lead_results['distance_to_average'],lead_results['scores_hat_discrepancy'])

        # print("Pearson Channel SHD vs DA: ", res_pearson_SHD_DD.statistic, "  p: ", res_pearson_SHD_DD.pvalue)
        # print("Spearman Channel SHD vs DA: ", res_spearman_SHD_DD.statistic, "  p: ", res_spearman_SHD_DD.pvalue)

        # res_spearman_T_map_min = spearmanr(lead_results['corr_coef'],lead_results['Avg_Min_Tmap_propotion'])
        # res_spearman_T_map_mean = spearmanr(lead_results['corr_coef'],lead_results['Avg_Mean_Tmap_propotion'])

        # res_spearman_W_sum_mean = spearmanr(lead_results['corr_coef'],lead_results['Avg_Mean_Wsum_coverage'])
        # res_spearman_W_sum_min = spearmanr(lead_results['corr_coef'],lead_results['Avg_Min_Wsum_coverage'])

        # print("Min Wsum Coverage vs RMSE: ", res_spearman_W_sum_min.statistic, "  p: ", res_spearman_W_sum_min.pvalue)
        # print("Mean Wsum Coverage vs RMSE: ", res_spearman_W_sum_mean.statistic, "  p: ", res_spearman_W_sum_mean.pvalue)

        # print("Min T-map proportion: ", res_spearman_T_map_min.statistic, "  p: ", res_spearman_T_map_min.pvalue)
        # print("Mean T-map proportion: ", res_spearman_T_map_mean.statistic, "  p: ", res_spearman_T_map_mean.pvalue)

    if find_match:
        plot_box_and_violin(
            lead_results,
            "distance_discrepancy",
            title=params["stat_params"]["test_type"]
            + "_"
            + params["stat_params"]["test_against"],
            label="Distance Discrepancy, mm",
        )

        plot_scatter_regression(
            lead_results["distance_to_average"],
            lead_results["own_mean_abs_diffs"],
            title=" ",
            xlabel="Distance to average channels, mm",
            ylabel="Lead Norm Error",
        )
        plot_scatter_regression(
            lead_results["distance_discrepancy"],
            lead_results["own_mean_abs_diffs"],
            title=" ",
            ylabel="Lead Norm Error",
            xlabel="Distance Discrepancy, mm",
        )
        plot_scatter_regression(
            lead_results["distance_to_average"],
            lead_results["distance_discrepancy"],
            title=" ",
            xlabel="Distance to average channels, mm",
            ylabel="Distance Discrepancy, mm",
        )

        # return True

    return lead_results_file, channel_results_file


def plot_clinical_results(lead_results_file, clinical_results_file, report_file=None):
    """
    Plot results in relation to the clinical data, saved as a single HTML report.

    ``report_file`` defaults to ``<lead_results_file>_clinical_report.html``.
    """
    if report_file is None:
        report_file = f"{Path(lead_results_file).with_suffix('')}_clinical_report.html"
    with html_report(report_file, "BSS mapping results vs clinical data"):
        return _plot_clinical_results(lead_results_file, clinical_results_file)


def _plot_clinical_results(lead_results_file, clinical_results_file):
    """
    Plot results in realtion to the clinical data (JBK-DBS Percept dataset).

    Args:
        lead_results_file: str, full path to the result table containing lead-wise results
        clinical_results_file: str, full path to the table containing lead-wise clinical results

    """

    # the hemiscores are added to this file separately based on Extract_scores_UPDRS_DUS_Percept.m
    clinical_results = pd.read_csv(clinical_results_file, sep=",")
    lead_results = pd.read_csv(lead_results_file, sep=",")

    lead_results["total_hemi_score_perc_imp"] = clinical_results[
        "total_hemi_score_perc_imp"
    ]
    lead_results["BL"] = (
        clinical_results["bradykinesia_BL"]
        + clinical_results["rigidity_BL"]
        + clinical_results["tremor_BL"]
    )

    # regress out distance to average
    # model, r_squared = linear_regression_with_fixed_effects(lead_results, 'corr_coef', ['distance_to_average'])
    # lead_results['corr_coef'] = model.resid

    averge_distance_discrepancy = []
    averge_corr_coef = []
    UPDRS_perc_impr = []
    average_distance_to_average_lead = []

    """Hemiscores"""
    total_hemi_perc_impr = []
    total_hemi_BL = []
    brady_BL5_hemi_perc_impr = []

    lead_model_error = []
    averge_distance_discrepancy = []
    averge_corr_coef = []
    average_distance_to_average_lead = []

    third_level_to_sweetspot = []

    channels_used = []
    channel_types = []

    for lead_i in range(lead_results.shape[0]):
        # if lead_results['bradykinesia_BL'][lead_i] <5:
        #     continue

        if ~np.isnan(lead_results["total_hemi_score_perc_imp"][lead_i]):
            lead_model_error.append(lead_results["own_mean_abs_diffs"][lead_i])
            averge_distance_discrepancy.append(
                lead_results["distance_discrepancy"][lead_i]
            )

            # averge_corr_coef.append(lead_results['corr_coef'][lead_i])

            if lead_results["corr_coef"][lead_i] == 1.0:
                lead_results["corr_coef"][lead_i] = 0.99
            elif lead_results["corr_coef"][lead_i] == -1.0:
                lead_results["corr_coef"][lead_i] = -0.99

            # Fisher Z
            averge_corr_coef.append(np.arctanh((lead_results["corr_coef"][lead_i])))

            average_distance_to_average_lead.append(
                lead_results["distance_to_average"][lead_i]
            )

            total_hemi_perc_impr.append(
                lead_results["total_hemi_score_perc_imp"][lead_i] * 100.0
            )

            total_hemi_BL.append(lead_results["BL"][lead_i])

            # brady_BL5_hemi_perc_impr.append(lead_results['bradykinesia_perc_imp'][lead_i])

            third_level_to_sweetspot.append(
                lead_results["distance_3rd_level_to_sweetspot"][lead_i]
            )

            channels_used.append(lead_results["channels_used"][lead_i])

            # channel_types.append(lead_results['channels'][lead_i])

        # Fisher_Z_corr_coefs = []
        # for index, row in lead_results.iterrows():
        #     Fisher_Z_corr_coefs.append(np.arctanh(row['corr_coef']))
        # averge_corr_coef.append(np.sum(Fisher_Z_corr_coefs) / lead_results.shape[0])

    # behavioural

    print("Hemibody UPDRS-III")

    corr, pval = pearsonr(third_level_to_sweetspot, total_hemi_perc_impr)
    print("Correlation with Distance to Sweetspot: ", corr, pval)

    plot_scatter_regression(
        third_level_to_sweetspot,
        total_hemi_perc_impr,
        title="Distance to Sweetspot vs Hemiscore Impr",
        xlabel="Distance to Sweetspot, mm",
        ylabel="Hemiscore Improvement, %",
    )

    corr, pval = pearsonr(averge_distance_discrepancy, total_hemi_perc_impr)
    print("Correlation with Identification Error: ", corr, pval)

    corr, pval = pearsonr(average_distance_to_average_lead, total_hemi_perc_impr)
    print("Correlation with Distance to Average: ", corr, pval)

    corr, pval = pearsonr(channels_used, total_hemi_perc_impr)
    print("Correlation with channel N: ", corr, pval)

    corr, pval = pearsonr(lead_model_error, total_hemi_perc_impr)
    print("Correlation with Model Error: ", corr, pval)

    corr, pval = pearsonr(averge_corr_coef, total_hemi_perc_impr)
    print("Correlation with Rank Prediction: ", corr, pval)

    corr, pval = pearsonr(averge_corr_coef, total_hemi_BL)
    print("Correlation of Rank Prediction with Baseline: ", corr, pval)

    plot_scatter_regression(
        averge_corr_coef,
        total_hemi_perc_impr,
        title="Model Rank Performance vs Hemiscore Impr",
        xlabel="Fisher Z-scored Lead-wise Ranks",
        ylabel="Hemiscore Improvement, %",
    )
    # plot_scatter_regression_categorized(averge_corr_coef, total_hemi_perc_impr, channel_types, title = 'Model Rank Performance vs Hemiscore Impr',xlabel='Fisher Z-scored Lead-wise Ranks',ylabel='Hemiscore Improvement, %')

    plot_scatter_regression(
        lead_model_error,
        total_hemi_perc_impr,
        title="Lead Norm Error vs Hemiscore Impr",
        xlabel="Lead Norm Error",
        ylabel="Hemiscore Improvement, %",
    )
    # plot_scatter_regression(average_distance_to_average_lead, total_hemi_perc_impr,title = 'Distance to Average vs Hemiscore Impr',xlabel='Distance to the Average Electrode, mm',ylabel='Hemiscore Improvement, %')
