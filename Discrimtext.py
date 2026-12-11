from __future__ import annotations
import argparse
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    confusion_matrix,
)

RANDOM_SEEDS = (42, 123, 456, 789, 2026)

ALPHA = 0.05
EPSILON = 1e-8

RIDGE_ALPHAS = np.logspace(-4, 4, 30)

SOURCE_COLUMN = "Source"

HUMAN_LABEL = "B"
MACHINE_LABEL = "A"

NATURALNESS_COLUMN = "Naturalness"
COMPLEXITY_COLUMN = "Flesch-Kincaid Score"
PERFORMANCE_COLUMN = "Token-level Accuracy"
SIMILARITY_COLUMN = "Cosine Similarity"

FEATURES = [
    NATURALNESS_COLUMN,
    COMPLEXITY_COLUMN,
]

OUTCOMES = [
    PERFORMANCE_COLUMN,
    SIMILARITY_COLUMN,
]

METRICS = [
    "Accuracy",
    "TPR",
    "FPR",
    "AUC",
]

def load_features(
    path,
    name,
    similarity_min,
    human_only=False
):

    data = pd.read_excel(path)

    required = [
        SOURCE_COLUMN,
        *FEATURES,
        *OUTCOMES,
    ]

    missing = [
        col for col in required
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"{name}: missing columns {missing}"
        )

    if not data[SOURCE_COLUMN].isin(
        [HUMAN_LABEL, MACHINE_LABEL]
    ).all():

        raise ValueError(
            f"{name}: Source must contain "
            "only A (MGT) and B (HCT)."
        )

    if human_only:

        data = data.loc[
            data[SOURCE_COLUMN].eq(HUMAN_LABEL)
        ].copy()

    if data.empty:

        raise ValueError(
            f"{name}: no usable rows."
        )

    for col in FEATURES + OUTCOMES:

        data[col] = pd.to_numeric(
            data[col],
            errors="raise"
        )

        if not np.isfinite(
            data[col].to_numpy(dtype=float)
        ).all():

            raise ValueError(
                f"{name}: nonfinite values in {col}."
            )

    bounds = [
        (PERFORMANCE_COLUMN, 0),
        (SIMILARITY_COLUMN, similarity_min),
    ]

    for col, lower in bounds:

        if not data[col].between(lower, 1).all():

            raise ValueError(
                f"{name}: {col} must be "
                f"within [{lower}, 1]."
            )

    if (
        not human_only
        and data[SOURCE_COLUMN].nunique() != 2
    ):

        raise ValueError(
            f"{name}: both HCT and MGT "
            "are required for AUC."
        )

    return data


def create_ridge_model():

    return Pipeline(
        [
            (
                "scaler",
                StandardScaler()
            ),
            (
                "ridge",
                RidgeCV(
                    alphas=RIDGE_ALPHAS
                )
            ),
        ]
    )


def train_reference_function(
    X,
    y,
    bounds,
    oof_seed
):

    model = create_ridge_model()

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=oof_seed
    )

    # Out-of-fold predictions.
    # Scaling and Ridge regularization are fitted
    # independently within each training fold.

    prediction = cross_val_predict(
        clone(model),
        X,
        y,
        cv=cv,
        n_jobs=1
    )

    # Restrict predictions to their valid range.

    prediction = np.clip(
        prediction,
        *bounds
    )

    # Human-reference residuals.

    residuals = (
        y.to_numpy() - prediction
    )

    # Sample residual standard deviation.

    sigma = float(
        np.std(
            residuals,
            ddof=1
        )
    )

    # Fit the final reference function
    # using the complete reference-fitting set.

    model.fit(X, y)

    return model, sigma



def compute_score(
    data,
    performance_model,
    similarity_model,
    sigma_p,
    sigma_s,
    similarity_min
):

    X = data[FEATURES]

    # Expected human DCP: F1(N, C)

    expected_p = np.clip(
        performance_model.predict(X),
        0,
        1
    )

    # Expected human BTS: F2(N, C)

    expected_s = np.clip(
        similarity_model.predict(X),
        similarity_min,
        1
    )

    # Standardized DCP deviation.

    z_p = (
        data[PERFORMANCE_COLUMN].to_numpy()
        - expected_p
    ) / (sigma_p + EPSILON)

    # Standardized BTS deviation.

    z_s = (
        data[SIMILARITY_COLUMN].to_numpy()
        - expected_s
    ) / (sigma_s + EPSILON)

    # Directional anomaly score.
    # Only positive deviations contribute.

    score = (
        np.maximum(z_p, 0)
        + np.maximum(z_s, 0)
    ) / 2.0

    return score


def evaluate(
    labels,
    predictions,
    scores
):

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "Accuracy": accuracy_score(
            labels,
            predictions
        ),

        "TPR": tp / (tp + fn),

        "FPR": fp / (fp + tn),

        "AUC": roc_auc_score(
            labels,
            scores
        ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }




def check_document_overlap(
    train,
    test,
    column
):

    for data in (train, test):

        if (
            column not in data.columns
            or data[column].isna().any()
        ):

            raise ValueError(
                f"Missing or incomplete "
                f"document ID column: {column}"
            )

    overlap = (
        set(train[column].astype(str))
        & set(test[column].astype(str))
    )

    if overlap:

        raise ValueError(
            f"{len(overlap)} document IDs "
            "overlap human training and test."
        )


def main(args):

    output = Path(args.output_excel)

    if output.resolve() in {
        Path(args.train_excel).resolve(),
        Path(args.test_excel).resolve(),
    }:

        raise ValueError(
            "Output must not overwrite input datasets."
        )


    human_train = load_features(
        args.train_excel,
        "Training",
        args.similarity_min,
        human_only=True
    )

    test = load_features(
        args.test_excel,
        "Testing",
        args.similarity_min
    )

    if len(human_train) < 8:

        raise ValueError(
            "At least 8 human training rows "
            "are required for the split and "
            "five-fold out-of-fold estimation."
        )

    if args.document_id_column:

        check_document_overlap(
            human_train,
            test,
            args.document_id_column
        )

    else:

        warnings.warn(
            "Source-document disjointness is not "
            "verified. Provide --document_id_column "
            "if available."
        )

    labels = (
        test[SOURCE_COLUMN]
        .eq(MACHINE_LABEL)
        .astype(int)
        .to_numpy()
    )

    predictions_out = test.copy()

    run_rows = []
    split_rows = []
    fit_rows = []


    for seed in RANDOM_SEEDS:

        # Human-only partitioning:
        # 75% reference fitting and 25% calibration.

        reference, calibration = train_test_split(
            human_train,
            test_size=0.25,
            random_state=seed
        )

        for partition, data in [
            ("Reference", reference),
            ("Calibration", calibration),
        ]:

            for idx in data.index:

                split_rows.append(
                    {
                        "Seed": seed,
                        "Training_Row": idx,
                        "Partition": partition,
                    }
                )

        X_reference = reference[FEATURES]


        performance_model, sigma_p = (
            train_reference_function(
                X_reference,
                reference[PERFORMANCE_COLUMN],
                (0, 1),
                args.oof_seed
            )
        )

        similarity_model, sigma_s = (
            train_reference_function(
                X_reference,
                reference[SIMILARITY_COLUMN],
                (args.similarity_min, 1),
                args.oof_seed
            )
        )

        fitted = (
            performance_model,
            similarity_model,
            sigma_p,
            sigma_s,
            args.similarity_min,
        )


        calibration_scores = compute_score(
            calibration,
            *fitted
        )

        threshold = float(
            np.quantile(
                calibration_scores,
                1 - ALPHA,
                method="linear"
            )
        )

        calibration_fpr = float(
            np.mean(
                calibration_scores > threshold
            )
        )


        scores = compute_score(
            test,
            *fitted
        )

        predictions = (
            scores > threshold
        ).astype(int)


        metrics = evaluate(
            labels,
            predictions,
            scores
        )

        run_rows.append(
            {
                "Seed": seed,
                "Threshold": threshold,
                "Calibration_FPR": calibration_fpr,
                **metrics,
            }
        )

        # Store individual sample predictions.

        predictions_out[
            f"Anomaly Score_{seed}"
        ] = scores

        predictions_out[
            f"Prediction_{seed}"
        ] = np.where(
            predictions == 1,
            "MGT",
            "HCT"
        )

        # Store reference-model parameters.

        fit = {
            "Seed": seed,
            "Reference_N": len(reference),
            "Calibration_N": len(calibration),
            "Threshold": threshold,
            "Calibration_FPR": calibration_fpr,
        }

        for prefix, model, sigma in [
            ("P", performance_model, sigma_p),
            ("S", similarity_model, sigma_s),
        ]:

            ridge = model.named_steps["ridge"]
            scaler = model.named_steps["scaler"]

            fit.update(
                {
                    f"{prefix}_lambda":
                        float(ridge.alpha_),

                    f"{prefix}_sigma":
                        sigma,

                    f"{prefix}_intercept":
                        float(ridge.intercept_),
                }
            )

            for j, feature in enumerate(FEATURES):

                fit.update(
                    {
                        f"{prefix}_coef_{feature}":
                            float(ridge.coef_[j]),

                        f"{prefix}_mean_{feature}":
                            float(scaler.mean_[j]),

                        f"{prefix}_scale_{feature}":
                            float(scaler.scale_[j]),
                    }
                )

        fit_rows.append(fit)

        # Display individual experimental results.

        print(
            f"\nSeed {seed}: "
            + " | ".join(
                f"{m}={100 * metrics[m]:.2f}%"
                for m in METRICS
            )
        )


    runs = pd.DataFrame(run_rows)

    means = (
        runs[METRICS].mean() * 100
    )

    stds = (
        runs[METRICS].std(ddof=1) * 100
    )

    approach = (
        f"DiscrimText ({args.completer})"
        if args.completer
        else "DiscrimText"
    )

    table1 = pd.DataFrame(
        [
            {
                "Approach": approach,

                "Generator":
                    args.generator or "Not specified",

                **{
                    f"{m} (%)": means[m]
                    for m in METRICS
                },
            }
        ]
    )

    summary = pd.DataFrame(
        {
            "Metric": METRICS,
            "Mean_pct": means.to_numpy(),
            "SD_pp": stds.to_numpy(),
            "Runs": len(runs),
        }
    )


    print(
        "\n===== DiscrimText: Table 1 Results ====="
    )

    print(
        table1.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

    print(
        "\n===== Standard Deviations (pp) ====="
    )

    print(
        stds.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )


    settings = pd.DataFrame(
        {
            "Setting": [
                "Generator",
                "Completer",
                "Seeds",
                "OOF seed",
                "OOF folds",
                "RidgeCV inner CV",
                "Ridge grid",
                "Calibration alpha",
                "Quantile method",
                "Similarity minimum",
                "Summary SD ddof",
                "Human training N",
                "Human test N",
                "Machine test N",
                "Document ID column",
            ],

            "Value": [
                args.generator or "Not specified",
                args.completer or "Not specified",
                str(RANDOM_SEEDS),
                args.oof_seed,
                5,
                "default leave-one-out",
                "30 logspace(-4,4)",
                ALPHA,
                "linear",
                args.similarity_min,
                1,
                len(human_train),
                int((labels == 0).sum()),
                int((labels == 1).sum()),
                args.document_id_column
                or "Not verified",
            ],
        }
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:

        table1.to_excel(
            writer,
            sheet_name="Table_1",
            index=False
        )

        summary.to_excel(
            writer,
            sheet_name="Summary",
            index=False
        )

        runs.to_excel(
            writer,
            sheet_name="Per_Run_Metrics",
            index=False
        )

        predictions_out.to_excel(
            writer,
            sheet_name="Predictions",
            index=False
        )

        pd.DataFrame(fit_rows).to_excel(
            writer,
            sheet_name="Reference_Parameters",
            index=False
        )

        pd.DataFrame(split_rows).to_excel(
            writer,
            sheet_name="Split_Manifest",
            index=False
        )

        settings.to_excel(
            writer,
            sheet_name="Settings",
            index=False
        )

    print(
        f"\nResults saved to: {output}"
    )


# Optional one-component-at-a-time ablation study.

N, C, P, S = (NATURALNESS_COLUMN, COMPLEXITY_COLUMN,
              PERFORMANCE_COLUMN, SIMILARITY_COLUMN)

# A configuration specifies conditioning features and retained outcomes.
CONFIGURATIONS = (
    ("Full Model", (N, C), (P, S)),
    ("w/o Naturalness", (C,), (P, S)),
    ("w/o Text Complexity", (N,), (P, S)),
    ("w/o Data-Complete Performance", (N, C), (S,)),
    ("w/o Back-Translation Similarity", (N, C), (P,)),
)


def fit_configuration(reference, features, outcomes, bounds, oof_seed):
    fitted = {}
    for outcome in outcomes:
        fitted[outcome] = train_reference_function(
            reference[list(features)], reference[outcome],
            bounds[outcome], oof_seed,
        )
    return fitted


def anomaly_score(data, features, fitted, bounds):
    """Mean of positive standardized residuals for retained outcomes."""
    x = data[list(features)]
    deviations = []
    for outcome, (model, sigma) in fitted.items():
        expected = np.clip(model.predict(x), *bounds[outcome])
        z = (data[outcome].to_numpy() - expected) / (sigma + EPSILON)
        deviations.append(np.maximum(z, 0.0))
    scores = np.mean(np.stack(deviations, axis=0), axis=0)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite anomaly scores.")
    return scores


def run_ablation(args):
    output = Path(args.output_excel)
    inputs = {Path(args.train_excel).resolve(), Path(args.test_excel).resolve()}
    if output.resolve() in inputs:
        raise ValueError("Output must not overwrite input datasets.")
    if output.suffix.lower() != ".xlsx":
        raise ValueError("Use an .xlsx output file.")

    human_train = load_features(args.train_excel, "Training",
                                args.similarity_min, human_only=True)
    test = load_features(args.test_excel, "Testing", args.similarity_min)
    if len(human_train) < 8:
        raise ValueError("At least 8 human training rows are required.")
    if args.document_id_column:
        check_document_overlap(human_train, test, args.document_id_column)
    else:
        warnings.warn("Source-document disjointness is not verified. "
                      "Provide --document_id_column if available.")

    labels = test[SOURCE_COLUMN].eq(MACHINE_LABEL).astype(int).to_numpy()
    bounds = {P: (0, 1), S: (args.similarity_min, 1)}
    run_rows, split_rows, fit_rows, prediction_rows = [], [], [], []
    metadata = {"Generator": args.generator or "Not specified",
                "Completer": args.completer or "Not specified"}

    for seed in RANDOM_SEEDS:
        # Generate one partition per seed, reused for all five configurations.
        reference, calibration = train_test_split(
            human_train, test_size=0.25, random_state=seed,
        )
        for partition, data in (("Reference", reference),
                                ("Calibration", calibration)):
            for idx in data.index:
                row = {"Seed": seed, "Training_Row": idx, "Partition": partition}
                if args.document_id_column:
                    row["Document_ID"] = data.loc[idx, args.document_id_column]
                split_rows.append(row)

        for name, features, outcomes in CONFIGURATIONS:
            # Fit only retained outcomes using only retained conditioning features.
            fitted = fit_configuration(reference, features, outcomes,
                                       bounds, args.oof_seed)
            calibration_scores = anomaly_score(calibration, features, fitted, bounds)
            threshold = float(np.quantile(calibration_scores, 1 - ALPHA,
                                          method="linear"))
            calibration_fpr = float(np.mean(calibration_scores > threshold))
            scores = anomaly_score(test, features, fitted, bounds)
            predictions = (scores > threshold).astype(int)
            metrics = evaluate(labels, predictions, scores)
            run_rows.append({**metadata, "Configuration": name, "Seed": seed,
                             "Threshold": threshold, "Calibration_FPR": calibration_fpr,
                             **metrics})

            for outcome, (model, sigma) in fitted.items():
                ridge = model.named_steps["ridge"]
                scaler = model.named_steps["scaler"]
                fit = {"Configuration": name, "Seed": seed, "Outcome": outcome,
                       "Reference_N": len(reference), "Calibration_N": len(calibration),
                       "Lambda": float(ridge.alpha_), "Sigma": sigma,
                       "Intercept": float(ridge.intercept_)}
                for j, feature in enumerate(features):
                    fit[f"Coefficient_{feature}"] = float(ridge.coef_[j])
                    fit[f"Mean_{feature}"] = float(scaler.mean_[j])
                    fit[f"Scale_{feature}"] = float(scaler.scale_[j])
                fit_rows.append(fit)

            pred = pd.DataFrame({"Configuration": name, "Seed": seed,
                                 "Test_Row": test.index.to_numpy(),
                                 "Source": test[SOURCE_COLUMN].to_numpy(),
                                 "Anomaly Score": scores,
                                 "Prediction": np.where(predictions == 1, "MGT", "HCT")})
            if args.document_id_column:
                pred["Document_ID"] = test[args.document_id_column].to_numpy()
            prediction_rows.append(pred)
            print(f"Seed {seed} | {name} | AUC={100 * metrics['AUC']:.2f}%")

    runs = pd.DataFrame(run_rows)
    summary_rows = []
    for name, _, _ in CONFIGURATIONS:
        subset = runs.loc[runs["Configuration"].eq(name), METRICS]
        summary_rows.append({"Configuration": name, **metadata, "Runs": len(subset),
                             **{f"{m} (%)": 100 * subset[m].mean() for m in METRICS},
                             **{f"{m} SD (pp)": 100 * subset[m].std(ddof=1) for m in METRICS}})
    summary = pd.DataFrame(summary_rows)
    table2 = summary[["Configuration", "Generator", "Completer", "AUC (%)"]].copy()
    settings = pd.DataFrame({"Setting": ["Generator", "Completer", "Seeds", "OOF seed",
        "OOF folds", "Reference fraction", "Calibration alpha", "Quantile method",
        "Similarity minimum", "Ridge grid", "Summary SD ddof", "Human training N",
        "Human test N", "Machine test N", "Document ID column", "Split strategy",
        "Train workbook", "Test workbook"],
        "Value": [metadata["Generator"], metadata["Completer"], str(RANDOM_SEEDS),
                  args.oof_seed, 5, 0.75, ALPHA, "linear", args.similarity_min,
                  "30 logspace(-4,4)", 1, len(human_train), int((labels == 0).sum()),
                  int((labels == 1).sum()), args.document_id_column or "Not verified",
                  "Row-level, matching the full detector; source overlap check optional",
                  str(args.train_excel), str(args.test_excel)]})
    output.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        table2.to_excel(writer, sheet_name="Ablation_Results", index=False)
        summary.to_excel(writer, sheet_name="Summary", index=False)
        runs.to_excel(writer, sheet_name="Per_Run_Metrics", index=False)
        pd.concat(prediction_rows, ignore_index=True).to_excel(writer, sheet_name="Predictions", index=False)
        pd.DataFrame(fit_rows).to_excel(writer, sheet_name="Reference_Parameters", index=False)
        pd.DataFrame(split_rows).to_excel(writer, sheet_name="Split_Manifest", index=False)
        settings.to_excel(writer, sheet_name="Settings", index=False)
    print("\n===== DiscrimText: Ablation Results: AUC (%) =====")
    print(table2.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nResults saved to: {output}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "DiscrimText: Difficulty-Conditioned "
            "Human-Reference Detection"
        )
    )

    parser.add_argument(
        "--train_excel",
        required=True,
        help="Training feature Excel file"
    )

    parser.add_argument(
        "--test_excel",
        required=True,
        help="Testing feature Excel file"
    )

    parser.add_argument(
        "--output_excel",
        required=True,
        help="Output results Excel file"
    )

    parser.add_argument(
        "--generator",
        choices=["Gemini", "DeepSeek"],
        help="Optional generator label"
    )

    parser.add_argument(
        "--completer",
        choices=["ChatGPT", "Claude"],
        help="Optional completion model label"
    )

    parser.add_argument(
        "--similarity_min",
        type=float,
        choices=[-1.0, 0.0],
        default=-1.0,
        help=(
            "Use 0 only if BTS was originally "
            "restricted to the range [0,1]."
        )
    )

    parser.add_argument(
        "--oof_seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--document_id_column",
        help="Optional document overlap validation"
    )

    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Evaluate the full model and four component removals"
    )

    args = parser.parse_args()

    if args.ablation:
        run_ablation(args)
    else:
        main(args)
