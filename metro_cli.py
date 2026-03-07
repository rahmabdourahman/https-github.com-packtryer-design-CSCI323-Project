# Command line interface (CLI) for the RTA Dubai Metro AI scheduling system.
# Instead of running individual scripts manually, operators can use this single
# entry point to trigger any part of the pipeline with simple commands.
#
# Usage examples:
#   python metro_cli.py train-all
#   python metro_cli.py train-forecast
#   python metro_cli.py schedule-next-day --line "Red Line"
#   python metro_cli.py schedule-existing --line "Green Line" --date 2025-07-01
#   python metro_cli.py plots
#
# Built using Python's argparse module 
# Each subcommand maps to a function (cmd_*) which either runs a script as a
# subprocess or calls the inference pipeline directly.

import argparse
import subprocess
import sys

from config import SCHEDULE_OUTPUT_FILE
from inference_pipeline import forecast_next_day, schedule_from_existing_rows


def run_script(script_name: str):
    """
    Runs a Python script as a subprocess using the same Python interpreter
    that is currently running this CLI. This ensures the correct environment
    (virtual environment, conda env, etc.) is used consistently.

    sys.executable gives the full path to the current Python binary,
    e.g. /home/user/miniconda3/envs/metro/bin/python

    check=True means the CLI will raise an error and stop if the script fails,
    rather than silently continuing with a broken pipeline.
    """
    result = subprocess.run([sys.executable, script_name], check=True)
    return result.returncode

# Subcommand handler functions
# Each function corresponds to one CLI subcommand.
# The 'args' parameter holds any flags the user passed (--line, --date, etc.)

def cmd_train_all(_args):
    """
    Runs the full training pipeline from scratch in the correct order:
      1. feature_engineering.py  — adds ML features to the raw data
      2. 05_train_forecast_models.py — trains and saves the best forecasting model
      3. 06_train_classifiers.py     — trains and saves the best crowd classifier
      4. 07_train_rl_scheduler.py    — trains and saves the Q-Learning RL policy

    Use this when setting up the project for the first time, or when you have
    new data and want to retrain everything end to end.
    """
    run_script("feature_engineering.py")
    run_script("05_train_forecast_models.py")
    run_script("06_train_classifiers.py")
    run_script("07_train_rl_scheduler.py")
    print("Full training pipeline completed.")


def cmd_train_forecast(_args):
    """
    Retrains only the forecasting models (Linear Regression, Random Forest,
    Extra Trees, Gradient Boosting) without touching the classifier or RL policy.
    Use this if you want to experiment with forecasting hyperparameters
    without waiting for the full pipeline to run.
    """
    run_script("05_train_forecast_models.py")


def cmd_train_classifier(_args):
    """
    Retrains only the crowd classification models (Logistic Regression,
    Random Forest, Extra Trees, Gradient Boosting, ANN) without touching
    the forecasting model or RL policy.
    """
    run_script("06_train_classifiers.py")


def cmd_train_rl(_args):
    """
    Retrains only the Q-Learning RL scheduling agent without touching
    the forecasting or classification models. Use this to experiment with
    RL hyperparameters (learning rate, epsilon decay, episodes, reward matrix).
    """
    run_script("07_train_rl_scheduler.py")


def cmd_plots(_args):
    """
    Regenerates all analysis and evaluation charts and saves them to outputs/plots/.
    Requires both the feature dataset and forecast predictions to already exist
    (i.e. train-all or train-forecast must have been run first).
    """
    run_script("08_plot_analysis.py")


def cmd_schedule_existing(args):
    """
    Generates a scheduling recommendation table for a historical date
    that already exists in the feature dataset.

    Optional flags:
      --line  Filter to one metro line (e.g. "Red Line" or "Green Line")
      --date  Filter to one specific date (e.g. 2025-07-01)
      --export  Save output to a custom path instead of the default

    The result is printed to the terminal and also saved as a CSV.
    """
    df = schedule_from_existing_rows(
        line_name=args.line,
        target_date=args.date,
        export_path=args.export,
    )
    print(df.to_string(index=False))
    print(f"\nSaved to: {args.export}")


def cmd_schedule_next_day(args):
    """
    Forecasts ridership for tomorrow (the day after the latest date in the
    feature dataset) and generates hour by hour scheduling recommendations.

    This is the live operational mode — it builds a forecast
    for each hour of the next day, classifies the crowd level, and looks up
    the RL policy to recommend train frequency actions.

    Optional flags:
      --line  Forecast for one metro line only
      --export  Save output to a custom path instead of the default
    """
    df = forecast_next_day(
        line_name=args.line,
        export_path=args.export,
    )
    print(df.to_string(index=False))
    print(f"\nSaved to: {args.export}")


# CLI definition using argparse
# argparse parses the command-line arguments and routes to the correct handler.

def main():
    # Top level parser — describes the overall CLI tool
    parser = argparse.ArgumentParser(
        description="AI Dynamic Scheduling CLI for Dubai Metro / RTA"
    )

    # subparsers creates a set of sub commands (train-all, plots, schedule-next-day etc.)
    # required=True means the user must provide a subcommand — running metro_cli.py
    # alone without a subcommand will print the help message.
    subparsers = parser.add_subparsers(dest="command", required=True)

    #train-all
    p_train_all = subparsers.add_parser(
        "train-all",
        help="Run feature engineering + all training scripts (full pipeline)"
    )
    p_train_all.set_defaults(func=cmd_train_all)

    #train-forecast 
    p_train_forecast = subparsers.add_parser(
        "train-forecast",
        help="Train and compare forecasting models only"
    )
    p_train_forecast.set_defaults(func=cmd_train_forecast)

    #train-classifier
    p_train_classifier = subparsers.add_parser(
        "train-classifier",
        help="Train and compare crowd classification models only"
    )
    p_train_classifier.set_defaults(func=cmd_train_classifier)

    #train-rl 
    p_train_rl = subparsers.add_parser(
        "train-rl",
        help="Train the Q-Learning RL scheduling agent only"
    )
    p_train_rl.set_defaults(func=cmd_train_rl)

    #plots 
    p_plots = subparsers.add_parser(
        "plots",
        help="Generate all data analysis and evaluation charts"
    )
    p_plots.set_defaults(func=cmd_plots)

    #schedule-existing 
    p_existing = subparsers.add_parser(
        "schedule-existing",
        help="Generate schedule recommendations from a historical date in the dataset"
    )
    p_existing.add_argument(
        "--line", type=str, default=None,
        help='Metro line to filter to. Example: "Red Line"'
    )
    p_existing.add_argument(
        "--date", type=str, default=None,
        help="Date to generate schedule for. Example: 2025-07-01"
    )
    p_existing.add_argument(
        "--export", type=str, default=str(SCHEDULE_OUTPUT_FILE),
        help="Path to save the output CSV (default: outputs/schedule_recommendations.csv)"
    )
    p_existing.set_defaults(func=cmd_schedule_existing)

    #schedule-next-day 
    p_next = subparsers.add_parser(
        "schedule-next-day",
        help="Forecast tomorrow's ridership and generate scheduling recommendations"
    )
    p_next.add_argument(
        "--line", type=str, default=None,
        help='Metro line to forecast. Example: "Green Line"'
    )
    p_next.add_argument(
        "--export", type=str, default=str(SCHEDULE_OUTPUT_FILE),
        help="Path to save the output CSV (default: outputs/schedule_recommendations.csv)"
    )
    p_next.set_defaults(func=cmd_schedule_next_day)

    # Parse the arguments and call the appropriate handler function
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()