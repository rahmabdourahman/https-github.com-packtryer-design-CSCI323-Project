# Trains and compares multiple regression models to forecast hourly ridership
# on the Dubai Metro Red and Green lines.
# Models compared:
#   - Naive baselines (previous hour, same hour yesterday) 
#   - Linear Regression   
#   - Random Forest       
#   - Extra Trees          
#   - Gradient Boosting    
#
# Evaluation metrics: MAE, RMSE, R², MAPE
# Cross-validation: TimeSeriesSplit(5) — respects temporal order, no leakage
#
# The best model (lowest test MAE) is saved and its predictions are
# used by inference_pipeline.py for live scheduling recommendations.
#
# Input:  hourly_line_features_combined.csv
# Output: best_forecast_model.pkl, forecast_model_comparison.csv,
#         forecast_test_predictions.csv


import joblib
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

from config import (
    FEATURE_FILE,
    TRAIN_YEAR,
    TEST_YEAR,
    TARGET_REGRESSION,
    FORECAST_MODEL_FILE,
    FORECAST_RESULTS_FILE,
    FORECAST_PREDICTIONS_FILE,
)
from utils import add_timestamp, align_feature_columns, build_feature_matrix, mape, rmse


def evaluate_regression(name, y_true, y_pred, cv_mae=None):
    """
    Computes and returns a dictionary of regression evaluation metrics
    for a single model's predictions on the test set.

    Metrics:
      cv_mae   — cross-validated MAE on training set (model selection criterion)
      test_mae  — Mean Absolute Error on 2025 test set
      test_rmse — Root Mean Squared Error on 2025 test set
      test_r2   — R² score (1.0 = perfect, 0 = predicts mean, <0 = worse than mean)
      test_mape — Mean Absolute Percentage Error (interpretable as % accuracy)
    """
    return {
        "model":     name,
        "cv_mae":    None if cv_mae is None else float(cv_mae),
        "test_mae":  float(mean_absolute_error(y_true, y_pred)),
        "test_rmse": float(rmse(y_true, y_pred)),
        "test_r2":   float(r2_score(y_true, y_pred)),
        "test_mape": float(mape(y_true, y_pred)),
    }


def main():
    #  Load feature dataset
    df = pd.read_csv(FEATURE_FILE)
    df = add_timestamp(df)  # adds 'timestamp' column for chronological sorting
    df = df.sort_values(["timestamp", "line_name"]).reset_index(drop=True)

    # Temporal train/test split 
    # Train on 2024, test on 2025 — no data from the future leaks into training
    train_df = df[df["year"] == TRAIN_YEAR].copy()
    test_df  = df[df["year"] == TEST_YEAR].copy()

    # Build feature matrices using the shared utility function
    x_train         = build_feature_matrix(train_df)
    feature_columns = x_train.columns.tolist()  # save column order for inference

    # align_feature_columns ensures test set has identical columns to training
    x_test  = align_feature_columns(build_feature_matrix(test_df), feature_columns)

    y_train = train_df[TARGET_REGRESSION].values
    y_test  = test_df[TARGET_REGRESSION].values

    results = []

    # Naive baselines 
    # These give us a floor, any ML model must beat these to be useful.
    # "Naive Previous Hour": predict that this hour = last hour's ridership
    # "Naive Same Hour Yesterday": predict that today = same hour yesterday
    naive_1h  = test_df["lag_1h"].values
    naive_24h = test_df["lag_24h"].values
    results.append(evaluate_regression("Naive Previous Hour",           y_test, naive_1h))
    results.append(evaluate_regression("Naive Same Hour Previous Day",  y_test, naive_24h))

    #  ML Models 
    models = {
        # Linear Regression: fits a single global hyperplane across all features.
        # Fast and interpretable but assumes a linear relationship, will
        # underfit the non-linear peak/holiday patterns in metro ridership.
        "Linear Regression": LinearRegression(),

        # Random Forest: builds 250 independent decision trees on random
        # subsets of data and features, then averages their predictions.
        # Captures non-linear interactions (e.g. peak hour × Ramadan × Red Line).
        "Random Forest": RandomForestRegressor(
            n_estimators=250,   # number of trees, more = more stable but slower
            max_depth=18,       # maximum tree depth, limits overfitting
            min_samples_leaf=2, # minimum samples per leaf, smooths predictions
            random_state=42,    # reproducibility
            n_jobs=-1           
        ),

        # Extra Trees: similar to Random Forest but splits are chosen randomly
        # rather than optimally. Slightly faster to train and often similar accuracy.
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=300,
            max_depth=20,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),

        # Gradient Boosting: builds trees sequentially, each tree corrects
        # the errors of the previous one.  achieves the best accuracy
        # but is slower to train than Random Forest/Extra Trees.
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=250,    # number of boosting rounds
            learning_rate=0.05,  # shrinkage, smaller = more conservative, less overfit
            max_depth=4,         # shallow trees are standard for boosting
            random_state=42
        ),
    }

    # TimeSeriesSplit: unlike random K-fold, this always trains on the past
    # and validates on the future, the only correct CV method for time series.
    tscv = TimeSeriesSplit(n_splits=5)

    # Track the best model for saving
    best_model_name = None
    best_model      = None
    best_preds      = None
    best_mae        = float("inf")

    for name, model in models.items():
        print(f"\nTraining: {name}")

        # Cross-validate on training set to get an unbiased performance estimate
        cv_scores = cross_val_score(
            model, x_train, y_train,
            cv=tscv,
            scoring="neg_mean_absolute_error",
            n_jobs=-1
        )
        cv_mae = -cv_scores.mean()  # neg_MAE → positive MAE
        print(f"  CV MAE (5-fold TimeSeriesSplit): {cv_mae:,.1f}")

        # Train on full training set, predict on 2025 test set
        model.fit(x_train, y_train)
        preds = model.predict(x_test)

        row = evaluate_regression(name, y_test, preds, cv_mae=cv_mae)
        results.append(row)
        print(f"  Test MAE={row['test_mae']:,.1f}  RMSE={row['test_rmse']:,.1f}  R²={row['test_r2']:.4f}")

        # Track the best model by test MAE
        if row["test_mae"] < best_mae:
            best_mae        = row["test_mae"]
            best_model_name = name
            best_model      = model
            best_preds      = preds

    #  Save results comparison table 
    results_df = pd.DataFrame(results).sort_values("test_mae").reset_index(drop=True)
    results_df.to_csv(FORECAST_RESULTS_FILE, index=False)

    # Save best model bundle 
    # The bundle includes the model, feature column list, and metadata
    # so inference_pipeline.py can reconstruct predictions correctly.
    joblib.dump(
        {
            "model":            best_model,
            "feature_columns":  feature_columns,  # must match exactly at inference time
            "best_model_name":  best_model_name,
            "target":           TARGET_REGRESSION,
        },
        FORECAST_MODEL_FILE
    )

    # Save test predictions
    pred_df = test_df[["date", "hour", "line_name", "ridership"]].copy()
    pred_df["predicted_ridership"] = best_preds
    pred_df["abs_error"] = (pred_df["ridership"] - pred_df["predicted_ridership"]).abs()
    pred_df.to_csv(FORECAST_PREDICTIONS_FILE, index=False)

    # Print summary 
    print("\nForecast Model Comparison:")
    print(results_df.to_string(index=False))
    print(f"\nBest forecast model: {best_model_name}  (MAE = {best_mae:,.1f})")
    print(f"Saved model:       {FORECAST_MODEL_FILE}")
    print(f"Saved comparison:  {FORECAST_RESULTS_FILE}")
    print(f"Saved predictions: {FORECAST_PREDICTIONS_FILE}")


if __name__ == "__main__":
    main()