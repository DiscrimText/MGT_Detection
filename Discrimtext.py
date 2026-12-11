from __future__ import annotations

import argparse
import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_SEEDS = (42, 123, 456, 789, 2026)
HUMAN_CALIBRATION_SIZE = 0.25
ALPHA = 0.05
EPSILON = 1e-8
RIDGE_ALPHAS = np.logspace(-4, 4, 30)
SOURCE_COLUMN = "Source"
HUMAN_LABEL = "B"
MACHINE_LABEL = "A"
FEATURES = ["Naturalness", "Complexity"]
OUTCOMES = ["Token-level Accuracy", "Cosine Similarity"]
REQUIRED = [SOURCE_COLUMN, *FEATURES, *OUTCOMES]
METRICS = ["Accuracy (%)", "TPR (%)", "FPR (%)", "AUC (%)"]


def load_features(path: Path, training: bool) -> tuple[pd.DataFrame, str]:
    """Read the named partition, falling back to the first worksheet."""
    with pd.ExcelFile(path) as workbook:
        preferred = ["Human Training", "Training"] if training else ["Testing"]
        sheet = next((name for name in preferred if name in workbook.sheet_names),
                     workbook.sheet_names[0])
        data = pd.read_excel(workbook, sheet_name=sheet)
    if "Complexity" not in data and "Flesch-Kincaid Score" in data:
        data = data.rename(columns={"Flesch-Kincaid Score": "Complexity"})
    missing = [column for column in REQUIRED if column not in data]
    if missing:
        raise ValueError(f"{path} [{sheet}]: missing columns {missing}")
    if not data[SOURCE_COLUMN].isin([HUMAN_LABEL, MACHINE_LABEL]).all():
        raise ValueError(f"{path}: Source must contain only A (MGT) and B (HCT).")
    if training:
        data = data.loc[data[SOURCE_COLUMN].eq(HUMAN_LABEL)].copy()
    if data.empty:
        raise ValueError(f"{path}: no usable rows")
    for column in FEATURES + OUTCOMES:
        data[column] = pd.to_numeric(data[column], errors="raise")
        if not np.isfinite(data[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{path}: missing or nonfinite value in {column}")
    if not data[OUTCOMES[0]].between(0, 1).all():
        raise ValueError(f"{path}: DCP must be within [0, 1]")
    if not data[OUTCOMES[1]].between(-1, 1).all():
        raise ValueError(f"{path}: cosine similarity must be within [-1, 1]")
    if not training and data[SOURCE_COLUMN].nunique() != 2:
        raise ValueError("The test set must contain both HCT and MGT.")
    return data.reset_index(drop=True), sheet


def create_ridge_model(seed: int) -> GridSearchCV:
    pipeline = Pipeline([("scaler", StandardScaler()), ("regressor", Ridge())])
    return GridSearchCV(
        pipeline,
        {"regressor__alpha": RIDGE_ALPHAS},
        scoring="neg_mean_squared_error",
        cv=KFold(n_splits=5, shuffle=True, random_state=seed),
        refit=True,
        n_jobs=1,
        error_score="raise",
    )


def fit_reference(reference: pd.DataFrame, outcome: str, seed: int):
    X, y = reference[FEATURES], reference[outcome]
    model = create_ridge_model(seed)
    oof = cross_val_predict(
        clone(model), X, y,
        cv=KFold(n_splits=5, shuffle=True, random_state=seed),
        method="predict", n_jobs=1,
    )
    # Preserve the prediction bounds used in the supplied experimental code.
    oof = np.clip(oof, 0.0, 1.0)
    sigma = float(np.std(y.to_numpy(dtype=float) - oof, ddof=1))
    if not np.isfinite(sigma) or sigma <= EPSILON:
        raise ValueError(f"Residual standard deviation for {outcome} is too small.")
    model.fit(X, y)
    return model, sigma


def anomaly_score(data: pd.DataFrame, fitted: list) -> np.ndarray:
    deviations = []
    for outcome, (model, sigma) in zip(OUTCOMES, fitted):
        expected = np.clip(model.predict(data[FEATURES]), 0.0, 1.0)
        z = (data[outcome].to_numpy(dtype=float) - expected) / (sigma + EPSILON)
        deviations.append(np.maximum(z, 0.0))
    return np.mean(np.vstack(deviations), axis=0)


def evaluate_seed(train: pd.DataFrame, test: pd.DataFrame, seed: int) -> np.ndarray:
    reference, calibration = train_test_split(
        train, test_size=HUMAN_CALIBRATION_SIZE, random_state=seed,
    )
    # Nested five-fold CV needs at least five rows in each outer training fold.
    if len(reference) < 7:
        raise ValueError("Too few human reference samples for nested five-fold CV.")
    fitted = [fit_reference(reference, outcome, seed) for outcome in OUTCOMES]
    threshold = float(np.quantile(anomaly_score(calibration, fitted),
                                  1.0 - ALPHA, method="linear"))
    scores = anomaly_score(test, fitted)
    labels = test[SOURCE_COLUMN].eq(MACHINE_LABEL).astype(int).to_numpy()
    predictions = (scores > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return np.array([accuracy_score(labels, predictions),
                     tp / (tp + fn), fp / (fp + tn),
                     roc_auc_score(labels, scores)], dtype=float)


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _hash_stream(stream)


def _hash_stream(stream) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def infer_dataset(train: Path, test: Path) -> str:
    # Labels only: filenames never affect any metric.
    names = f"{train.stem} {test.stem}".lower()
    completers = [name for name, found in [("GPT", "gpt" in names), ("Claude", "claude" in names)] if found]
    generators = [name for name in ("Gemini", "DeepSeek") if name.lower() in names]
    if len(completers) == len(generators) == 1:
        return f"{completers[0]}–{generators[0]}"
    return "DiscrimText"


def main(args: argparse.Namespace) -> None:
    train_path, test_path, output = map(Path, (args.train_excel, args.test_excel, args.output_excel))
    if train_path.resolve() == test_path.resolve():
        raise ValueError("Supply distinct training and testing workbooks.")
    if output.resolve() in {train_path.resolve(), test_path.resolve()}:
        raise ValueError("Output must not overwrite an input workbook.")
    train, train_sheet = load_features(train_path, training=True)
    test, test_sheet = load_features(test_path, training=False)
    provenance = ("Feature provenance not independently verified. Simulation inputs "
                  "must not be presented as empirical measurements.")
    warnings.warn(provenance, stacklevel=2)
    warnings.warn("Source-document separation has not been established by this evaluator. "
                  "Verify the original source IDs and partition manifest separately.", stacklevel=2)
    runs = np.vstack([evaluate_seed(train, test, seed) for seed in RANDOM_SEEDS])
    # Mean of five run-level metrics, not a metric on pooled predictions.
    means = 100.0 * runs.mean(axis=0)
    label = args.dataset or infer_dataset(train_path, test_path)
    result = pd.DataFrame([dict(Dataset=label, **dict(zip(METRICS, means)))])
    print(result.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    metadata = pd.DataFrame([
        ("Data provenance", provenance),
        ("Source-document separation", "Not verified"),
        ("Training workbook", str(train_path)),
        ("Training sheet", train_sheet),
        ("Training SHA-256", file_sha256(train_path)),
        ("Testing workbook", str(test_path)),
        ("Testing sheet", test_sheet),
        ("Testing SHA-256", file_sha256(test_path)),
        ("Human training rows", len(train)),
        ("Human test rows", int(test[SOURCE_COLUMN].eq(HUMAN_LABEL).sum())),
        ("Machine test rows", int(test[SOURCE_COLUMN].eq(MACHINE_LABEL).sum())),
        ("Seeds", str(RANDOM_SEEDS)),
        ("Calibration fraction", HUMAN_CALIBRATION_SIZE),
        ("Nominal calibration FPR", ALPHA),
        ("Ridge selection", "Five-fold GridSearchCV, negative MSE, 30 alphas (10^-4 to 10^4)"),
        ("OOF", "Five folds, seed changes each run"),
        ("Prediction clipping", "[0, 1] for both reference outcomes"),
        ("scikit-learn", sklearn.__version__),
        ("NumPy", np.__version__),
        ("pandas", pd.__version__),
    ], columns=["Setting", "Value"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        result.to_excel(writer, sheet_name="Results", index=False)
        metadata.to_excel(writer, sheet_name="Protocol", index=False)
        sheet = writer.sheets["Results"]
        for cell in sheet[2][1:]:
            cell.number_format = "0.00"
        for col in "ABCDE":
            sheet.column_dimensions[col].width = 20
        writer.sheets["Protocol"].column_dimensions["A"].width = 32
        writer.sheets["Protocol"].column_dimensions["B"].width = 95
    print(f"Results saved to: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DiscrimText full-model evaluation")
    parser.add_argument("--train_excel", required=True, help="Training feature workbook")
    parser.add_argument("--test_excel", required=True, help="Testing feature workbook")
    parser.add_argument("--output_excel", required=True, help="Output results workbook")
    parser.add_argument("--dataset", help="Optional display label; does not affect metrics")
    main(parser.parse_args())
