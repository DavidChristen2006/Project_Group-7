"""
Evaluate prediction models and hedge recommendations using walk-forward splits.

For each evaluation date, train on earlier decisions whose outcomes were
available strictly before that date. Compare historical-mean, Elastic Net,
and gradient boosting predictions for each configured target.

Report prediction accuracy and strategy-selection quality, and save
prediction records, recommendation evaluations, and fold statistics.

AI use:
    Generative AI (ChatGPT, Claude) was used in developing this code and its documentation.
    Tools, Extent and the team's own contribution are described in
    detail in docs/DECLARATION_of_AI_Use.txt.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import argparse

from sklearn.metrics import mean_absolute_error

from ml.ml_dataset_preparation import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    load_ml_dataset,
)

from ml.train_elastic_net import (
    build_elastic_net,
    historical_mean_baseline,
)

from ml.train_gradient_boosting import (
    build_gradient_boosting,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml_evaluations"
    / "aapl_2023_jul_dec"
)

TEST_START = pd.Timestamp("2023-07-03")

MIN_TRAINING_DATES = 6

MODEL_NAMES = [
    "Historical Mean",
    "Elastic Net",
    "Gradient Boosting",
]


def build_models():
    """Create fresh, unfitted regression pipelines.

    Args:
        None.

    Returns:
        dict: Model names mapped to unfitted Elastic Net and gradient
            boosting pipelines. The historical-mean baseline is
            calculated separately.
    """
    return {
        "Elastic Net": build_elastic_net(),
        "Gradient Boosting": build_gradient_boosting(),
    }


def get_walk_forward_split(df, test_date):
    """Split observations according to outcome availability at an evaluation date.

    Training rows must have both Decision Date and Outcome Date strictly
    before test_date. Test rows must have Decision Date equal to test_date.
    Excluded rows have earlier decisions but outcomes on or after test_date.

    Normalize test_date to midnight before applying the filters.

    Args:
        df (pd.DataFrame): Dataset containing datetime-like "Decision Date"
            and "Outcome Date" columns. Decision dates should be normalized
            to midnight for daily matching.
        test_date (str or datetime-like): Date to evaluate.

    Returns:
        tuple:
            train (pd.DataFrame): Copy of eligible historical observations.
            test (pd.DataFrame): Copy of observations for the evaluation date.
            excluded (pd.DataFrame): Copy of earlier decisions whose
                outcomes were not yet available.
    """
    test_date = pd.Timestamp(test_date).normalize()

    # Only completed historical outcomes are
    # eligible for training.
    train = df.loc[
        (df["Decision Date"] < test_date)
        & (df["Outcome Date"] < test_date)
    ].copy()

    # All completed strategy records initiated
    # on the current decision date.
    test = df.loc[
        df["Decision Date"] == test_date
    ].copy()

    # Earlier decisions with outcomes that
    # were not yet available.
    excluded = df.loc[
        (df["Decision Date"] < test_date)
        & (df["Outcome Date"] >= test_date)
    ].copy()

    if not train.empty:
        assert (
            train["Outcome Date"] < test_date
        ).all()

    assert (
        test["Decision Date"] == test_date
    ).all()

    return train, test, excluded


def predict_one_target(train, test, target):
    """Generate baseline and fitted-model predictions for one target.

    Calculate historical-mean predictions, then fit fresh Elastic Net
    and gradient boosting pipelines on the training observations and
    predict the test observations.

    Args:
        train (pd.DataFrame): Training data containing FEATURE_COLUMNS,
            the target column, and the baseline grouping columns
            "Hedge Horizon Days" and "Strategy".
        test (pd.DataFrame): Test data containing FEATURE_COLUMNS and
            the baseline grouping columns.
        target (str): Name of the numeric outcome column to predict.

    Returns:
        dict: Model names mapped to prediction arrays, with one value
            per test row in its original order. Includes "Historical Mean",
            "Elastic Net", and "Gradient Boosting".
    """
    X_train = train[FEATURE_COLUMNS]
    X_test = test[FEATURE_COLUMNS]

    y_train = train[target].to_numpy(dtype=float)

    predictions = {
        "Historical Mean": historical_mean_baseline(
            train,
            test,
            target,
        )
    }

    for name, model in build_models().items():
        model.fit(X_train, y_train)

        predictions[name] = model.predict(X_test)

    return predictions


def make_prediction_records(
    test,
    target,
    predictions,
):
    """Convert model predictions and observed outcomes into individual records.

    Create one record per model and test observation, preserving the
    observation's dates, hedge horizon, strategy, and target information.

    Args:
        test (pd.DataFrame): Test observations containing "Decision Date",
            "Outcome Date", "Hedge Horizon Days", "Strategy", and target.
        target (str): Name of the observed numeric outcome column.
        predictions (dict): Model names mapped to one-dimensional
            prediction arrays aligned with the test row order.

    Returns:
        list[dict]: Records containing "Decision Date", "Outcome Date",
            "Hedge Horizon Days", "Strategy", "Target", "Model",
            "Actual", and "Predicted".
    """
    records = []

    actual_values = test[target].to_numpy(dtype=float)

    for model_name, predicted_values in predictions.items():
        for position, (_, row) in enumerate(test.iterrows()):
            records.append({
                "Decision Date": row["Decision Date"],
                "Outcome Date": row["Outcome Date"],
                "Hedge Horizon Days": int(
                    row["Hedge Horizon Days"]
                ),
                "Strategy": row["Strategy"],
                "Target": target,
                "Model": model_name,
                "Actual": actual_values[position],
                "Predicted": float(
                    predicted_values[position]
                ),
            })

    return records


def evaluate_recommendations(predictions_df):
    """Evaluate strategy selections against the best realized outcomes.

    Group predictions by decision date, hedge horizon, target, and model.
    Within each group, select the strategy with the highest prediction
    and identify the strategy with the highest actual outcome.
    Larger target values are treated as better.

    Sort strategies before selection to resolve tied maxima by strategy
    order. Calculate regret as the nonnegative difference between the
    best actual outcome and the selected actual outcome.

    Mark a selection correct when its actual outcome matches the best
    actual outcome within an absolute tolerance of 1e-10.

    Args:
        predictions_df (pd.DataFrame): Prediction records containing
            "Decision Date", "Hedge Horizon Days", "Target", "Model",
            "Strategy", "Actual", and "Predicted".

    Returns:
        pd.DataFrame: One row per evaluated group containing identifying
            fields, selected and hindsight-best strategies, their actual
            outcomes, regret, selection correctness, and group size.
            Empty input produces an empty DataFrame without columns.
    """
    records = []

    group_columns = [
        "Decision Date",
        "Hedge Horizon Days",
        "Target",
        "Model",
    ]

    for keys, group in predictions_df.groupby(
        group_columns,
        sort=True,
    ):
        (
            decision_date,
            horizon,
            target,
            model_name,
        ) = keys

        # Strategies are sorted to provide
        # deterministic tie-breaking.
        group = group.sort_values(
            "Strategy"
        ).reset_index(drop=True)

        # Higher Hedge Improvement is better.
        # Higher Maximum Drawdown is also
        # better because it is less negative.
        selected_position = int(
            group["Predicted"].to_numpy().argmax()
        )

        best_position = int(
            group["Actual"].to_numpy().argmax()
        )

        selected = group.iloc[selected_position]
        best = group.iloc[best_position]

        realized_value = float(
            selected["Actual"]
        )

        hindsight_best = float(
            best["Actual"]
        )

        regret = max(
            0.0,
            hindsight_best - realized_value,
        )

        records.append({
            "Decision Date": decision_date,
            "Hedge Horizon Days": int(horizon),
            "Target": target,
            "Model": model_name,
            "Selected Strategy": selected["Strategy"],
            "Best Strategy": best["Strategy"],
            "Selected Actual": realized_value,
            "Best Actual": hindsight_best,
            "Regret": regret,
            "Correct Selection": bool(
                np.isclose(
                    realized_value,
                    hindsight_best,
                    rtol=0.0,
                    atol=1e-10,
                )
            ),
            "Available Strategies": len(group),
        })

    return pd.DataFrame(records)


def main():
    """Run walk-forward prediction and recommendation evaluation.

    Load the dataset and evaluate every available decision date on or
    after the requested start date. For each date, use only earlier
    decisions with outcomes available strictly before that date.

    Skip empty test folds and folds with fewer than MIN_TRAINING_DATES
    distinct training decision dates. Generate predictions for every
    configured target and evaluate the resulting strategy selections.

    Print prediction MAE, mean recommendation regret, correct-selection
    rates, and fold statistics. Display MAE and regret in percentage
    points, and correct-selection rates as percentages.

    Args:
        None. Inputs are supplied through command-line arguments.

    Command-line arguments:
        --dataset (str, optional): Dataset path passed to load_ml_dataset.
            Defaults to None, using the loader's default dataset.
        --test-start (str, optional): First eligible evaluation date.
            Defaults to "2023-07-03".
        --output-dir (str, optional): Destination for evaluation files.
            Defaults to PROJECT_ROOT/data/processed/ml_evaluations/
            walk_forward_YYYYMMDD, using the normalized start date.

    Returns:
        None: Prints evaluation summaries and saves:
            - walk_forward_predictions.parquet
            - walk_forward_recommendations.parquet
            - walk_forward_folds.parquet
    """

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default=None,
        help="Path to consolidated ML dataset",
    )

    parser.add_argument(
        "--test-start",
        default="2023-07-03",
        help="First walk-forward evaluation date",
    )

    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for evaluation results",
    )

    args = parser.parse_args()

    dataset = load_ml_dataset(args.dataset)

    test_start = pd.Timestamp(
        args.test_start
    ).normalize()

    if args.output_dir is not None:
        output_dir = Path(args.output_dir)
    else:
        output_dir = (
            PROJECT_ROOT
            / "data"
            / "processed"
            / "ml_evaluations"
            / f"walk_forward_{test_start:%Y%m%d}"
        )


    test_dates = sorted(
        dataset.loc[
            dataset["Decision Date"] >= test_start,
            "Decision Date"
        ].unique()
    )

    prediction_records = []
    fold_records = []

    print("\n--- WALK-FORWARD VALIDATION ---")

    for test_date in test_dates:
        test_date = pd.Timestamp(test_date)

        train, test, excluded = get_walk_forward_split(
            dataset,
            test_date,
        )

        n_dates = train["Decision Date"].nunique()

        if (
            test.empty
            or n_dates < MIN_TRAINING_DATES
        ):
            print(
                f"Skipping {test_date.date()}: "
                f"insufficient training history."
            )
            continue

        print(
            f"\nTest: {test_date.date()} | "
            f"Train: {len(train)} | "
            f"Test: {len(test)} | "
            f"Unfinished: {len(excluded)}"
        )

        fold_records.append({
            "Test Date": test_date,
            "Training Observations": len(train),
            "Training Decision Dates": n_dates,
            "Test Observations": len(test),
            "Unfinished Outcomes": len(excluded),
        })

        for target in TARGET_COLUMNS:
            predictions = predict_one_target(
                train,
                test,
                target,
            )

            prediction_records.extend(
                make_prediction_records(
                    test,
                    target,
                    predictions,
                )
            )

    if not prediction_records:
        raise ValueError(
            "No eligible walk-forward test folds."
        )

    predictions_df = pd.DataFrame(
        prediction_records
    )

    recommendations_df = evaluate_recommendations(
        predictions_df
    )

    folds_df = pd.DataFrame(fold_records)

    predictions_df["Absolute Error"] = (
        predictions_df["Actual"]
        - predictions_df["Predicted"]
    ).abs()

    print("\n--- PREDICTION ACCURACY ---")

    accuracy = (
        predictions_df.groupby(
            ["Target", "Model"]
        )["Absolute Error"]
        .agg(
            MAE="mean",
            Observations="count",
        )
        .reset_index()
    )

    accuracy_display = accuracy.copy()

    accuracy_display["MAE"] = (
        accuracy_display["MAE"] * 100
    )

    print(
        accuracy_display.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nMAE values above are percentage points.")

    print("\n--- STRATEGY RECOMMENDATION QUALITY ---")

    recommendation_summary = (
        recommendations_df.groupby(
            ["Target", "Model"]
        ).agg(
            Mean_Regret=("Regret", "mean"),
            Correct_Selection_Rate=(
                "Correct Selection",
                "mean",
            ),
            Decisions=("Regret", "count"),
        )
        .reset_index()
    )

    recommendation_display = (
        recommendation_summary.copy()
    )

    recommendation_display["Mean_Regret"] *= 100

    recommendation_display[
        "Correct_Selection_Rate"
    ] *= 100

    print(
        recommendation_display.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print(
        "\nMean Regret: percentage points; "
        "Correct Selection Rate: percent."
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions_df.to_parquet(
        output_dir
        / "walk_forward_predictions.parquet",
        index=False,
    )

    recommendations_df.to_parquet(
        output_dir
        / "walk_forward_recommendations.parquet",
        index=False,
    )

    folds_df.to_parquet(
        output_dir
        / "walk_forward_folds.parquet",
        index=False,
    )

    print("\n--- EVALUATION SUMMARY ---")

    print(f"Test dates: {len(folds_df)}")

    print(
        "Predicted strategy observations: "
        f"{len(predictions_df) // (
            len(TARGET_COLUMNS) * len(MODEL_NAMES)
        )}"
    )

    print(
        "Recommendation comparisons: "
        f"{len(recommendations_df)}"
    )

    print(f"Saved to: {output_dir}")

    print("\nWalk-forward validation completed.")


if __name__ == "__main__":
    main()
