# Generates all visualisation charts 
# Charts are split into four sections:
#
#   SECTION 1 — Data Analysis 
#     1. hourly_profile.png          — avg ridership by hour per line
#     2. heatmap_red_line.png        — ridership heatmap (dow(day of week) × hour, Red Line)
#     3. heatmap_green_line.png      — ridership heatmap (dow × hour, Green Line)
#     4. monthly_trend.png           — monthly ridership trend 2024–2025
#
#   SECTION 2 — Forecast Model Comparison
#     5. forecast_model_comparison.png — bar chart: MAE/RMSE/R² across all models
#     6. forecast_vs_actual.png        — predicted vs actual ridership overlay
#     7. residual_distribution.png     — histogram of forecast errors
#     8. error_by_hour.png             — MAE broken down by hour of day
#
#   SECTION 3 — Classifier Model Comparison 
#     9.  classifier_comparison.png    — bar chart: accuracy/F1/ROC-AUC per model
#     10. confusion_matrix_best.png    — confusion matrix for best classifier
#     11. roc_curves.png               — ROC curve per crowd level (one vs rest)
#
#   SECTION 4 — RL Agent Analysis
#     12. rl_training_curve.png        — episode reward over 500 episodes
#     13. rl_policy_heatmap.png        — heatmap of recommended actions per state
#
# Requires train-all to have been run first so all result CSVs and model
# bundles exist before this script is called.

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

from config import (
    FEATURE_FILE,
    FORECAST_PREDICTIONS_FILE,
    FORECAST_RESULTS_FILE,
    CLASSIFIER_RESULTS_FILE,
    CLASSIFICATION_PREDICTIONS_FILE,
    CLASSIFIER_MODEL_FILE,
    OUTPUTS_DIR,
    PLOTS_DIR,
    TEST_YEAR,
)
from utils import align_feature_columns, build_feature_matrix

# Apply consistent visual styling across all plots
sns.set_theme(style="whitegrid")



# SECTION 1 — Data Analysis Plots


def plot_hourly_profile(df):
    """
    Line chart showing average ridership per hour of day, split by metro line.
    The bimodal peaks (morning 7–9am, evening 4–7pm) confirm the classic
    commuter demand pattern for urban metro systems.
    """
    hourly = df.groupby(["line_name", "hour"])["ridership"].mean().reset_index()

    plt.figure(figsize=(10, 5))
    sns.lineplot(data=hourly, x="hour", y="ridership", hue="line_name", marker="o")
    plt.title("Average Hourly Ridership by Metro Line")
    plt.xlabel("Hour of Day")
    plt.ylabel("Average Ridership")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "hourly_profile.png", dpi=300)
    plt.close()
    print("Saved: hourly_profile.png")


def plot_heatmap(df, line_name):
    """
    Heatmap of ridership intensity across day of week (rows) and hour (columns).
    Darker colour = higher ridership. Helps identify which day/hour combinations
    consistently have the highest demand for proactive train deployment planning.
    """
    temp = df[df["line_name"] == line_name].copy()

    if temp.empty:
        print(f"Skipping heatmap for {line_name} — no data found.")
        return

    heat = temp.groupby(["dow", "hour"])["ridership"].mean().unstack()
    heat = heat.reindex(index=range(7), columns=range(24), fill_value=0)

    plt.figure(figsize=(12, 4))
    sns.heatmap(heat, cmap="YlOrRd", linewidths=0.3)
    plt.title(f"{line_name} — Ridership Heatmap (Day of Week × Hour)")
    plt.xlabel("Hour of Day")
    plt.ylabel("Day of Week (0=Mon, 6=Sun)")
    plt.tight_layout()

    file_name = f"heatmap_{line_name.lower().replace(' ', '_')}.png"
    plt.savefig(PLOTS_DIR / file_name, dpi=300)
    plt.close()
    print(f"Saved: {file_name}")


def plot_monthly_trend(df):
    """
    Line chart of average monthly ridership from 2024 to 2025 per metro line.
    Reveals seasonal patterns, Ramadan dips, holiday surges, and yearly
    growth or decline between the Red and Green Lines.
    """
    monthly = df.groupby(["year", "month", "line_name"])["ridership"].mean().reset_index()
    monthly["ym"] = monthly["year"].astype(str) + "-" + monthly["month"].astype(str).str.zfill(2)

    plt.figure(figsize=(12, 5))
    sns.lineplot(data=monthly, x="ym", y="ridership", hue="line_name", marker="o")
    plt.xticks(rotation=45)
    plt.title("Monthly Average Ridership Trend (2024–2025)")
    plt.xlabel("Year-Month")
    plt.ylabel("Average Ridership")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "monthly_trend.png", dpi=300)
    plt.close()
    print("Saved: monthly_trend.png")


# SECTION 2 — Forecast Model Comparison Plots

def plot_forecast_model_comparison(results_df):
    """
    Side by side horizontal bar charts comparing all forecasting models on:
      - MAE  (Mean Absolute Error)         — lower is better
      - RMSE (Root Mean Squared Error)     — lower is better
      - R²   (coefficient of determination) — higher is better, max = 1.0

    Naive baselines are included to show that ML models meaningfully outperform
    simply repeating yesterday's values. This is the key justification
    for choosing one model over another.
    """
    df = results_df.copy().sort_values("test_mae")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Forecasting Model Comparison (2025 Test Set)", fontsize=14, fontweight="bold")

    metrics = [
        ("test_mae",  "MAE (lower is better)"),
        ("test_rmse", "RMSE (lower is better)"),
        ("test_r2",   "R² (higher is better)"),
    ]

    for ax, (col, label) in zip(axes, metrics):
        bars = ax.barh(df["model"], df[col], color="#4C72B0", alpha=0.85)

        # Annotate each bar with its exact value
        for bar, val in zip(bars, df[col]):
            ax.text(
                bar.get_width() * 1.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8
            )

        ax.set_title(label)
        ax.invert_yaxis()  # best model at top

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "forecast_model_comparison.png", dpi=300)
    plt.close()
    print("Saved: forecast_model_comparison.png")


def plot_forecast_vs_actual(pred_df):
    """
    Overlay of predicted vs actual ridership for a sample of the 2025 test set.
    A well-fitted model's predicted line closely follows the actual line,
    capturing the daily peaks (morning/evening rush) and overnight troughs.
    """
    sample = pred_df.head(300).copy()

    plt.figure(figsize=(12, 5))
    plt.plot(sample["ridership"].values,           label="Actual",    linewidth=2)
    plt.plot(sample["predicted_ridership"].values, label="Predicted", linewidth=1.5, linestyle="--")
    plt.title("Forecast vs Actual Ridership (First 300 Test Rows)")
    plt.xlabel("Sample Index")
    plt.ylabel("Ridership")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "forecast_vs_actual.png", dpi=300)
    plt.close()
    print("Saved: forecast_vs_actual.png")


def plot_residual_distribution(pred_df):
    """
    Histogram of forecast residuals (actual − predicted) with a KDE curve.
    A good model produces errors that are:
      - Centred on 0  so no systematic bias
      - Bell-shaped   , errors are random, not structured
    A skewed distribution means the model consistently over or under predicts.
    """
    temp = pred_df.copy()
    temp["residual"] = temp["ridership"] - temp["predicted_ridership"]

    plt.figure(figsize=(9, 4))
    sns.histplot(temp["residual"], bins=50, kde=True)
    plt.axvline(0, color="red", linestyle="--", linewidth=1, label="Zero error")
    plt.title("Forecast Residual Distribution (actual − predicted)")
    plt.xlabel("Residual")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "residual_distribution.png", dpi=300)
    plt.close()
    print("Saved: residual_distribution.png")


def plot_error_by_hour(pred_df):
    """
    Bar chart of Mean Absolute Error grouped by hour of day.
    Peak hours (7–9am, 4–7pm) typically show higher absolute error because
    ridership volumes are much larger, even a 5% relative error becomes a
    large absolute number at 70,000+ passengers per hour.
    """
    temp = pred_df.copy()
    temp["abs_error"] = (temp["ridership"] - temp["predicted_ridership"]).abs()
    err_by_hour = temp.groupby("hour")["abs_error"].mean().reset_index()

    plt.figure(figsize=(10, 4))
    sns.barplot(data=err_by_hour, x="hour", y="abs_error", color="#4C72B0")
    plt.title("Mean Absolute Error by Hour of Day")
    plt.xlabel("Hour of Day")
    plt.ylabel("Mean Absolute Error")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "error_by_hour.png", dpi=300)
    plt.close()
    print("Saved: error_by_hour.png")


# SECTION 3 — Classifier Model Comparison Plots

def plot_classifier_comparison(results_df):
    """
    Grouped bar chart comparing all classifiers across four metrics.
    Train (blue) and test (orange) bars are shown side by side for each model —
    a large gap between train and test means the model has overfit.

    Metrics:
      - Accuracy          — overall correct predictions
      - Balanced Accuracy — accuracy adjusted for class imbalance
      - F1 Macro          — F1 averaged equally across Low/Medium/High classes
      - ROC-AUC           — area under ROC curve, 1.0 = perfect

    """
    df = results_df.copy().sort_values("test_f1_macro", ascending=False)
    models = df["model"].tolist()
    x = np.arange(len(models))
    width = 0.35  # width of each bar in the grouped pair

    metrics = [
        ("train_accuracy",          "test_accuracy",          "Accuracy"),
        ("train_balanced_accuracy", "test_balanced_accuracy", "Balanced Accuracy"),
        ("train_f1_macro",          "test_f1_macro",          "F1 Macro"),
        ("train_roc_auc",           "test_roc_auc",           "ROC-AUC"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Classifier Model Comparison — Train vs Test (2025 Test Set)",
                 fontsize=14, fontweight="bold")
    axes = axes.flatten()

    for ax, (train_col, test_col, title) in zip(axes, metrics):
        ax.bar(x - width/2, df[train_col], width, label="Train", alpha=0.6, color="#4C72B0")
        ax.bar(x + width/2, df[test_col],  width, label="Test",  alpha=0.9, color="#DD8452")

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=20, ha="right", fontsize=8)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Score")
        ax.legend()

        # Annotate test bars with values
        for i, val in enumerate(df[test_col]):
            ax.text(i + width/2, val + 0.01, f"{val:.3f}", ha="center", fontsize=7)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "classifier_comparison.png", dpi=300)
    plt.close()
    print("Saved: classifier_comparison.png")


def plot_confusion_matrix_best(clf_pred_df):
    """
    Confusion matrix for the best classifier on the 2025 test set.
    Rows = actual class, columns = predicted class.
    Diagonal = correct predictions. Off-diagonal = misclassifications.

    For example, confusing Medium with High means deploying unnecessary
    extra trains, wasteful but not dangerous. Confusing High with Low means
    underdeploying trains when the platform is overcrowded, much worse.
    The confusion matrix reveals these directional errors that accuracy hides.

    """
    label_names = ["Low", "Medium", "High"]
    actual = clf_pred_df["crowd_level"].values
    pred   = clf_pred_df["predicted_crowd_level"].values

    cm    = confusion_matrix(actual, pred, labels=[0, 1, 2])
    cm_df = pd.DataFrame(cm, index=label_names, columns=label_names)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", linewidths=0.5)
    plt.title("Confusion Matrix — Best Classifier (Test Set 2025)")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "confusion_matrix_best.png", dpi=300)
    plt.close()
    print("Saved: confusion_matrix_best.png")


def plot_roc_curves(clf_bundle, x_test_raw, y_test):
    """
    ROC (Receiver Operating Characteristic) curve for the best classifier.
    One curve is plotted per crowd level using a One vs Rest strategy:
      - Low crowd vs (Medium + High)
      - Medium crowd vs (Low + High)
      - High crowd vs (Low + Medium)

    AUC (Area Under Curve) is shown in the legend, closer to 1.0 = better.
    The dashed diagonal represents a random classifier with AUC = 0.5.
    Any model above this line is better than random guessing.

    """
    model   = clf_bundle["model"]
    columns = clf_bundle["feature_columns"]

    # Align feature matrix to match training column order
    x_test = align_feature_columns(x_test_raw, columns)

    if not hasattr(model, "predict_proba"):
        print("Skipping ROC curve — model does not support predict_proba.")
        return

    # Get probability scores for each class
    proba   = model.predict_proba(x_test)
    classes = [0, 1, 2]
    labels  = ["Low", "Medium", "High"]
    colours = ["#4C72B0", "#DD8452", "#55A868"]

    # Binarise labels for one vs rest ROC calculation
    y_bin = label_binarize(y_test, classes=classes)

    plt.figure(figsize=(8, 6))

    for i, (label, colour) in enumerate(zip(labels, colours)):
        # roc_curve computes (fpr, tpr) at every possible threshold
        fpr, tpr, _ = roc_curve(y_bin[:, i], proba[:, i])
        auc_score   = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{label} (AUC = {auc_score:.3f})",
                 color=colour, linewidth=2)

    # Diagonal reference,  a random classifier 
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random classifier (AUC = 0.50)")

    plt.title("ROC Curves — Best Classifier (One-vs-Rest per Crowd Level)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "roc_curves.png", dpi=300)
    plt.close()
    print("Saved: roc_curves.png")



# SECTION 4 — RL Agent Analysis Plots

def plot_rl_training_curve(curve_df):
    """
    Dual-axis chart showing how the Q-Learning agent improves over 500 episodes:

    Left axis (blue):
      - Raw episode reward (grey, faint), noisy but shows the overall trend
      - 100 episode rolling average (blue), smooth convergence line
        A rising rolling average means the agent is improving its policy.

    Right axis (red):
      - Epsilon decay, starts at 1.0 (fully random exploration) and decays
        to 0.05 (mostly exploitation). As epsilon drops, the agent uses its
        learned Q-values more and random actions less.

    Convergence is shown when the rolling reward stops rising 
    meaning the agent has found a stable policy.
    """
    fig, ax1 = plt.subplots(figsize=(12, 5))

    # Raw rewards — plotted in background to show noise level
    ax1.plot(curve_df["episode"], curve_df["total_reward"],
             alpha=0.2, color="grey", linewidth=0.8, label="Episode reward (raw)")

    # Smooth rolling average, the main convergence indicator
    ax1.plot(curve_df["episode"], curve_df["rolling_avg_100"],
             color="#4C72B0", linewidth=2, label="Rolling avg (100 episodes)")

    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Total Reward", color="#4C72B0")
    ax1.tick_params(axis="y", labelcolor="#4C72B0")

    # Second y-axis for epsilon (0–1 scale, different from reward scale)
    ax2 = ax1.twinx()
    ax2.plot(curve_df["episode"], curve_df["epsilon"],
             color="#C44E52", linewidth=1.5, linestyle="--", label="Epsilon (exploration rate)")
    ax2.set_ylabel("Epsilon", color="#C44E52")
    ax2.set_ylim(0, 1.1)
    ax2.tick_params(axis="y", labelcolor="#C44E52")

    # Merge legends from both axes into one
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    plt.title("Q-Learning Training Curve — Reward Convergence and Epsilon Decay (500 Episodes)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "rl_training_curve.png", dpi=300)
    plt.close()
    print("Saved: rl_training_curve.png")


def plot_rl_policy_heatmap(policy_df):
    """
    Heatmap showing which action the RL agent recommends for each
    (hour_bucket, crowd_level) state, split by metro line.

    A rational policy should show:
      - Green (Reduce Frequency) when crowd is Low
      - Blue  (Maintain Frequency) when crowd is Medium
      - Red   (Add Train) when crowd is High

    If the agent has learned correctly, the heatmap will show this clear
    pattern  confirming that Q-Learning converged to a policy
    rather than random actions.
    """
    ACTION_MAP = {"Reduce Frequency": 0, "Maintain Frequency": 1, "Add Train": 2}
    policy_df  = policy_df.copy()
    policy_df["action_num"] = policy_df["recommended_action"].map(ACTION_MAP)

    lines = policy_df["line"].unique()
    fig, axes = plt.subplots(1, len(lines), figsize=(12, 4))

    # If there is only one line, axes is a single object , wrap in a list
    if len(lines) == 1:
        axes = [axes]

    for ax, line in zip(axes, lines):
        subset = policy_df[policy_df["line"] == line]

        # Pivot to get a 2D matrix: hour_bucket (rows) × crowd_level (columns)
        pivot_num  = subset.pivot(index="hour_bucket", columns="crowd_level", values="action_num")
        pivot_text = subset.pivot(index="hour_bucket", columns="crowd_level", values="recommended_action")

        sns.heatmap(
            pivot_num, ax=ax,
            cmap=sns.color_palette(["#55A868", "#4C72B0", "#C44E52"], as_cmap=True),
            annot=pivot_text,   # show action name inside each cell
            fmt="",             # fmt="" tells seaborn the annotations are strings not numbers
            linewidths=0.5,
            cbar=False,
            vmin=0, vmax=2
        )
        ax.set_title(f"RL Policy — {line}")
        ax.set_xlabel("Crowd Level")
        ax.set_ylabel("Hour Bucket")

    # Manual colour legend since cbar is disabled
    legend_elements = [
        Patch(facecolor="#55A868", label="Reduce Frequency"),
        Patch(facecolor="#4C72B0", label="Maintain Frequency"),
        Patch(facecolor="#C44E52", label="Add Train"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05))

    plt.suptitle("Q-Learning Optimal Policy Heatmap by State", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "rl_policy_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved: rl_policy_heatmap.png")


# MAIN

def main():
    #Load shared datasets
    df      = pd.read_csv(FEATURE_FILE)
    pred_df = pd.read_csv(FORECAST_PREDICTIONS_FILE)

    #Section 1: Data Analysis
    print("\n--- Section 1: Data Analysis ---")
    plot_hourly_profile(df)
    plot_heatmap(df, "Red Line")
    plot_heatmap(df, "Green Line")
    plot_monthly_trend(df)

    #Section 2: Forecast Model Comparison
    print("\n--- Section 2: Forecast Model Comparison ---")
    forecast_results = pd.read_csv(FORECAST_RESULTS_FILE)
    plot_forecast_model_comparison(forecast_results)
    plot_forecast_vs_actual(pred_df)
    plot_residual_distribution(pred_df)
    plot_error_by_hour(pred_df)

    #Section 3: Classifier Comparison 
    print("\n--- Section 3: Classifier Comparison ---")
    classifier_results = pd.read_csv(CLASSIFIER_RESULTS_FILE)
    clf_pred_df        = pd.read_csv(CLASSIFICATION_PREDICTIONS_FILE)
    clf_bundle         = joblib.load(CLASSIFIER_MODEL_FILE)

    plot_classifier_comparison(classifier_results)
    plot_confusion_matrix_best(clf_pred_df)

    # Rebuild test feature matrix to pass into ROC curve function
    feat_df  = pd.read_csv(FEATURE_FILE)
    test_df  = feat_df[feat_df["year"] == TEST_YEAR].copy()
    x_test   = build_feature_matrix(test_df)

    # Rebuild crowd level labels using the saved thresholds
    thresholds = clf_bundle["thresholds"]
    test_df    = test_df.merge(thresholds, on="line_name", how="left")

    def assign_level(row):
        if row["ridership"] <= row["p33"]:   return 0
        elif row["ridership"] <= row["p67"]: return 1
        return 2

    y_test = test_df.apply(assign_level, axis=1).values
    plot_roc_curves(clf_bundle, x_test, y_test)

    #Section 4: RL Analysis 
    print("\n--- Section 4: RL Agent Analysis ---")
    curve_path  = OUTPUTS_DIR / "rl_training_curve.csv"
    policy_path = OUTPUTS_DIR / "rl_policy_summary.csv"

    if curve_path.exists():
        plot_rl_training_curve(pd.read_csv(curve_path))
    else:
        print("Skipping RL training curve — run train-rl first.")

    if policy_path.exists():
        plot_rl_policy_heatmap(pd.read_csv(policy_path))
    else:
        print("Skipping RL policy heatmap — run train-rl first.")

    print(f"\nAll plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()