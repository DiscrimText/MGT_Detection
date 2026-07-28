from __future__ import annotations

import argparse
import json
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
    precision_score,
    recall_score,
)

warnings.filterwarnings("ignore")


# ============================================================
# Configuration
# ============================================================

RANDOM_STATE = 42
ALPHA = 0.05
EPSILON = 1e-8

RIDGE_ALPHAS = np.logspace(
    -4,
    4,
    30
)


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


# ============================================================
# Ridge reference model
# ============================================================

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


def train_reference_function(X, y):

    model = create_ridge_model()

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )


    prediction = cross_val_predict(
        clone(model),
        X,
        y,
        cv=cv,
        n_jobs=-1
    )


    prediction = np.clip(
        prediction,
        0,
        1
    )


    sigma = np.std(
        y.to_numpy() - prediction,
        ddof=1
    )


    model.fit(
        X,
        y
    )


    return model, sigma



# ============================================================
# Feature scoring
# ============================================================

def compute_score(
        data,
        performance_model,
        similarity_model,
        sigma_p,
        sigma_s):


    X = data[FEATURES]


    expected_p = np.clip(
        performance_model.predict(X),
        0,
        1
    )


    expected_s = np.clip(
        similarity_model.predict(X),
        0,
        1
    )


    z_p = (
        data[PERFORMANCE_COLUMN].to_numpy()
        -
        expected_p
    ) / (sigma_p + EPSILON)



    z_s = (
        data[SIMILARITY_COLUMN].to_numpy()
        -
        expected_s
    ) / (sigma_s + EPSILON)



    score = (
        np.maximum(z_p,0)
        +
        np.maximum(z_s,0)
    ) / 2.0


    return score



# ============================================================
# Evaluation
# ============================================================

def evaluate(
        labels,
        predictions,
        scores):


    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0,1]
    ).ravel()


    return {

        "Accuracy":
        accuracy_score(
            labels,
            predictions
        ),

        "AUC":
        roc_auc_score(
            labels,
            scores
        ),

        "Machine_TPR":
        recall_score(
            labels,
            predictions,
            zero_division=0
        ),

        "Machine_Precision":
        precision_score(
            labels,
            predictions,
            zero_division=0
        ),

        "Human_FPR":
        fp/(fp+tn)
        if (fp+tn)>0
        else 0

    }



# ============================================================
# Main
# ============================================================

def main(args):


    train = pd.read_excel(
        args.train_excel
    )


    test = pd.read_excel(
        args.test_excel
    )


    required = [
        SOURCE_COLUMN,
        NATURALNESS_COLUMN,
        COMPLEXITY_COLUMN,
        PERFORMANCE_COLUMN,
        SIMILARITY_COLUMN,
    ]


    for name,df in [
        ("training",train),
        ("testing",test)
    ]:

        missing=[
            c for c in required
            if c not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{name} missing columns: {missing}"
            )



    # ========================================================
    # 1. Human-only training partition
    # ========================================================

    human_train = train[
        train[SOURCE_COLUMN]==HUMAN_LABEL
    ].copy()


    human_reference, human_calibration = train_test_split(
        human_train,
        test_size=0.25,
        random_state=RANDOM_STATE
    )


    X_reference = human_reference[FEATURES]


    # ========================================================
    # 2. Learn F1 and F2
    # ========================================================


    performance_model, sigma_p = (
        train_reference_function(
            X_reference,
            human_reference[
                PERFORMANCE_COLUMN
            ]
        )
    )


    similarity_model, sigma_s = (
        train_reference_function(
            X_reference,
            human_reference[
                SIMILARITY_COLUMN
            ]
        )
    )



    # ========================================================
    # 3. Human-only calibration
    # ========================================================

    calibration_scores = compute_score(
        human_calibration,
        performance_model,
        similarity_model,
        sigma_p,
        sigma_s
    )


    threshold = np.quantile(
        calibration_scores,
        1-ALPHA
    )



    # ========================================================
    # 4. Testing
    # ========================================================


    scores = compute_score(
        test,
        performance_model,
        similarity_model,
        sigma_p,
        sigma_s
    )


    predictions = (
        scores > threshold
    ).astype(int)



    test["Anomaly Score"] = scores

    test["Prediction"] = np.where(
        predictions==1,
        "MGT",
        "HCT"
    )



    # ========================================================
    # 5. Metrics
    # ========================================================


    labels = (
        test[SOURCE_COLUMN]
        ==
        MACHINE_LABEL
    ).astype(int)


    metrics = evaluate(
        labels,
        predictions,
        scores
    )


    print("\n===== DiscrimText Results =====")

    for k,v in metrics.items():

        print(
            f"{k}: {v*100:.2f}%"
        )


    print(
        f"Threshold: {threshold:.4f}"
    )



    # ========================================================
    # Save output
    # ========================================================

    test.to_excel(
        args.output_excel,
        index=False
    )


    print(
        "\nSaved:"
    )

    print(
        args.output_excel
    )



if __name__=="__main__":


    parser = argparse.ArgumentParser(
        description=
        "DiscrimText Human-Reference Detection"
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
        help="Output prediction Excel file"
    )


    args = parser.parse_args()


    main(args)
