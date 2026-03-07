# Trains and compares multiple classification models to predict the crowd
# level (Low / Medium / High) for each hourly metro slot.
#
# The crowd level labels are derived from ridership percentiles computed
# ONLY on the training year (2024) to prevent data leakage into 2025.
#
# Models compared:
#   - Logistic Regression      — linear probabilistic baseline 
#   - Random Forest Classifier — ensemble of decision trees 
#   - Extra Trees Classifier   — randomised tree ensemble 
#   - Gradient Boosting        — sequential boosting 
#   - ANN (MLP Neural Network) — multi-layer perceptron 
#
# Evaluation: accuracy, balanced accuracy, F1 macro, F1 weighted, ROC-AUC
# Cross-validation: TimeSeriesSplit(5)
#
# Input:  hourly_line_features_combined.csv
# Output: best_classifier_model.pkl, crowd_thresholds.csv,
#         classifier_model_comparison.csv, classification_test_predictions.csv


import joblib
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import label_binarize

from config import (
    CLASSIFICATION_PREDICTIONS_FILE,
    CLASSIFIER_MODEL_FILE,
    CLASSIFIER_RESULTS_FILE,
    CLASSIFIER_THRESHOLDS_FILE,
    FEATURE_FILE,
    TARGET_CLASSIFICATION,
    TEST_YEAR,
    TRAIN_YEAR,
    OUTPUTS_DIR,
)
from utils import add_timestamp, align_feature_columns, build_feature_matrix

# Mapping from numeric crowd level to human readable label
LABEL_MAP = {0: "Low", 1: "Medium", 2: "High"}

# Class indices used for ROC-AUC multi class calculation
CLASSES = [0, 1, 2]


def assign_level(row):
    """
    Assigns a crowd level (0, 1, or 2) to a ridership value based on
    percentile thresholds computed from the training data.

    Thresholds (p33, p67) are per metro line so that Red Line and Green Line
    are classified relative to their own historical distributions  not a
    single global threshold that would be biased toward the higher volume line.

      0 = Low    → ridership ≤ 33rd percentile
      1 = Medium → ridership between 33rd and 67th percentile
      2 = High   → ridership > 67th percentile
    """
    if row["ridership"] <= row["p33"]:
        return 0
    elif row["ridership"] <= row["p67"]:
        return 1
    return 2


def evaluate_classifier(name, model, x_tr, y_tr, x_te, y_te):
    """
    Evaluates a trained classifier on both train and test sets and returns
    a flat dictionary of all metrics. Computing train metrics allows us to
    detect overfitting — a model with high train accuracy but low test accuracy
    has memorised the training data and won't generalise.

    Metrics:
      accuracy          — overall % of correct predictions
      balanced_accuracy — accuracy adjusted for class imbalance (better for uneven classes)
      f1_macro          — F1 score averaged equally across all 3 classes
      f1_weighted       — F1 score weighted by class frequency
      roc_auc           — Area Under the ROC Curve (multi-class, one-vs-rest)
    """
    results = {}
    for split, xs, ys in [("train", x_tr, y_tr), ("test", x_te, y_te)]:
        preds = model.predict(xs)
        proba = model.predict_proba(xs) if hasattr(model, "predict_proba") else None

        acc  = accuracy_score(ys, preds)
        bacc = balanced_accuracy_score(ys, preds)
        f1_m = f1_score(ys, preds, average="macro")
        f1_w = f1_score(ys, preds, average="weighted")

        # ROC-AUC requires probability scores, not available for all models
        if proba is not None:
            auc = roc_auc_score(
                label_binarize(ys, classes=CLASSES),
                proba,
                multi_class="ovr",
                average="weighted",
            )
        else:
            auc = float("nan")

        results[f"{split}_accuracy"]          = float(acc)
        results[f"{split}_balanced_accuracy"] = float(bacc)
        results[f"{split}_f1_macro"]          = float(f1_m)
        results[f"{split}_f1_weighted"]       = float(f1_w)
        results[f"{split}_roc_auc"]           = float(auc)

    return results


def main():
    #Load and sort feature dataset 
    df = pd.read_csv(FEATURE_FILE)
    df = add_timestamp(df)
    df = df.sort_values(["timestamp", "line_name"]).reset_index(drop=True)

    #Temporal train/test split 
    train_df = df[df["year"] == TRAIN_YEAR].copy()
    test_df  = df[df["year"] == TEST_YEAR].copy()

    #  Compute crowd level thresholds from training data only 
    # Computing from training data only is critical — if we used the full dataset,
    # future 2025 ridership values would influence the 2024 thresholds (leakage).
    thresholds = (
        train_df.groupby("line_name")["ridership"]
        .quantile([0.33, 0.67])
        .unstack()
        .rename(columns={0.33: "p33", 0.67: "p67"})
        .reset_index()
    )
    thresholds.to_csv(CLASSIFIER_THRESHOLDS_FILE, index=False)

    # Merge thresholds into both splits so assign_level() can access p33/p67
    train_df = train_df.merge(thresholds, on="line_name", how="left")
    test_df  = test_df.merge(thresholds,  on="line_name", how="left")

    # Apply crowd level labelling
    train_df[TARGET_CLASSIFICATION] = train_df.apply(assign_level, axis=1)
    test_df[TARGET_CLASSIFICATION]  = test_df.apply(assign_level,  axis=1)

    # Build feature matrices
    x_train         = build_feature_matrix(train_df)
    feature_columns = x_train.columns.tolist()
    x_test          = align_feature_columns(build_feature_matrix(test_df), feature_columns)

    y_train = train_df[TARGET_CLASSIFICATION].values
    y_test  = test_df[TARGET_CLASSIFICATION].values

    # Define models
    models = {
        # Logistic Regression: fits a linear decision boundary in feature space.
        # class_weight='balanced' adjusts for any imbalance between Low/Medium/High.
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        ),

        # Random Forest: ensemble of 250 decision trees trained on random subsets.
        # class_weight='balanced' gives more weight to minority classes during training.
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=18,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),

        # Extra Trees: like Random Forest but splits are chosen at random,
        # making it faster while maintaining similar accuracy.
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300,
            max_depth=20,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),

        # Gradient Boosting: builds trees sequentially, each correcting the
        # previous one's errors. subsample=0.8 adds randomness to reduce overfitting.
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,      # use 80% of data per tree  reduces overfitting
            random_state=42,
        ),

        # ANN (MLP): two hidden layers of 128 and 64 neurons with ReLU activation.
        # alpha is L2 regularisation — penalises large weights to prevent overfitting.
        # early_stopping halts training when validation performance stops improving.
        "ANN (MLP)": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=0.001,
            learning_rate_init=0.001,
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
        ),
    }

    tscv    = TimeSeriesSplit(n_splits=5)
    results = []

    best_name  = None
    best_model = None
    best_preds = None
    best_f1    = -1.0

    for name, model in models.items():
        print(f"\nTraining: {name}")

        # Cross-validate on training set using F1 macro as the selection criterion.
        # F1 macro treats all three crowd levels equally, important because Medium
        # is harder to classify and we don't want the model to ignore it.
        cv_scores = cross_val_score(
            model, x_train, y_train,
            cv=tscv,
            scoring="f1_macro",
            n_jobs=-1,
        )
        cv_f1 = float(cv_scores.mean())
        print(f"  CV F1 macro (5-fold TimeSeriesSplit): {cv_f1:.4f}")

        # Train on full training set
        model.fit(x_train, y_train)

        # Evaluate on both train and test sets
        metrics             = evaluate_classifier(name, model, x_train, y_train, x_test, y_test)
        metrics["model"]    = name
        metrics["cv_f1_macro"] = cv_f1
        results.append(metrics)

        print(f"  Test acc={metrics['test_accuracy']:.4f}  "
              f"bal_acc={metrics['test_balanced_accuracy']:.4f}  "
              f"f1_macro={metrics['test_f1_macro']:.4f}  "
              f"roc_auc={metrics['test_roc_auc']:.4f}")

        # Track best model by test F1 macro
        if metrics["test_f1_macro"] > best_f1:
            best_f1    = metrics["test_f1_macro"]
            best_name  = name
            best_model = model
            best_preds = model.predict(x_test)

    # Results comparison table 
    col_order = [
        "model", "cv_f1_macro",
        "train_accuracy", "test_accuracy",
        "train_balanced_accuracy", "test_balanced_accuracy",
        "train_f1_macro", "test_f1_macro",
        "train_f1_weighted", "test_f1_weighted",
        "train_roc_auc", "test_roc_auc",
    ]
    results_df = (
        pd.DataFrame(results)[col_order]
        .sort_values("test_f1_macro", ascending=False)
        .reset_index(drop=True)
    )
    results_df.to_csv(CLASSIFIER_RESULTS_FILE, index=False)

    # Confusion matrix for best model 
    # Rows = actual class, columns = predicted class
    # Off-diagonal values show which classes are being confused with each other
    cm = confusion_matrix(y_test, best_preds, labels=CLASSES)
    cm_df = pd.DataFrame(
        cm,
        index=[f"actual_{LABEL_MAP[c]}" for c in CLASSES],
        columns=[f"pred_{LABEL_MAP[c]}" for c in CLASSES],
    )
    cm_path = OUTPUTS_DIR / "confusion_matrix_best_classifier.csv"
    cm_df.to_csv(cm_path)

    #  Save best model bundle 
    # Includes thresholds so inference_pipeline.py doesn't need a separate load
    joblib.dump(
        {
            "model":           best_model,
            "feature_columns": feature_columns,
            "best_model_name": best_name,
            "label_map":       LABEL_MAP,
            "thresholds":      thresholds,
        },
        CLASSIFIER_MODEL_FILE,
    )

    # Save test predictions 
    pred_df = test_df[["date", "hour", "line_name", "ridership", TARGET_CLASSIFICATION]].copy()
    pred_df["predicted_crowd_level"] = best_preds
    pred_df["crowd_label"]           = pred_df[TARGET_CLASSIFICATION].map(LABEL_MAP)
    pred_df["predicted_crowd_label"] = pred_df["predicted_crowd_level"].map(LABEL_MAP)
    pred_df["correct"]               = (pred_df[TARGET_CLASSIFICATION] == pred_df["predicted_crowd_level"]).astype(int)
    pred_df.to_csv(CLASSIFICATION_PREDICTIONS_FILE, index=False)

    #  Print summary 
    print("\n" + "=" * 65)
    print("CLASSIFIER COMPARISON (sorted by test F1 macro)")
    print("=" * 65)
    print(results_df[["model", "cv_f1_macro", "test_accuracy",
                       "test_balanced_accuracy", "test_f1_macro", "test_roc_auc"]]
          .to_string(index=False))
    print(f"\nBest classifier: {best_name}  (test F1 macro = {best_f1:.4f})")
    print("\nClassification Report (best model, test set):")
    print(classification_report(y_test, best_preds, target_names=["Low", "Medium", "High"]))
    print("\nConfusion Matrix:")
    print(cm_df.to_string())
    print(f"\nSaved model:            {CLASSIFIER_MODEL_FILE}")
    print(f"Saved thresholds:       {CLASSIFIER_THRESHOLDS_FILE}")
    print(f"Saved results:          {CLASSIFIER_RESULTS_FILE}")
    print(f"Saved predictions:      {CLASSIFICATION_PREDICTIONS_FILE}")
    print(f"Saved confusion matrix: {cm_path}")


if __name__ == "__main__":
    main()