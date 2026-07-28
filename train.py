import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.base import clone


ALPHA = 0.05
EPSILON = 1e-8
RANDOM_STATE = 42


RIDGE_ALPHAS = np.logspace(
    -4,
    4,
    30
)


def create_model():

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
            )
        ]
    )


def fit_reference_model(X,y):

    model=create_model()


    cv=KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )


    pred=cross_val_predict(
        clone(model),
        X,
        y,
        cv=cv,
        n_jobs=-1
    )


    pred=np.clip(
        pred,
        0,
        1
    )


    sigma=np.std(
        y.values-pred,
        ddof=1
    )


    model.fit(
        X,
        y
    )


    return model,float(sigma)



def anomaly_score(
        model_p,
        model_s,
        sigma_p,
        sigma_s,
        df):


    X=df[
        [
            "Naturalness",
            "Flesch-Kincaid Score"
        ]
    ]


    zp=(
        df["Token-level Accuracy"]
        -
        model_p.predict(X)
    )/(sigma_p+EPSILON)


    zs=(
        df["Cosine Similarity"]
        -
        model_s.predict(X)
    )/(sigma_s+EPSILON)


    return (
        np.maximum(zp,0)
        +
        np.maximum(zs,0)
    )/2



def main(args):

    output=Path(args.output_dir)
    output.mkdir(
        exist_ok=True
    )


    data=pd.read_excel(
        args.input_excel
    )


    # B = Human
    human=data[
        data["Source"]=="B"
    ]


    human_ref, human_cal = train_test_split(
        human,
        test_size=0.25,
        random_state=42
    )


    X=human_ref[
        [
            "Naturalness",
            "Flesch-Kincaid Score"
        ]
    ]


    model_p,sigma_p=fit_reference_model(
        X,
        human_ref["Token-level Accuracy"]
    )


    model_s,sigma_s=fit_reference_model(
        X,
        human_ref["Cosine Similarity"]
    )


    cal_scores=anomaly_score(
        model_p,
        model_s,
        sigma_p,
        sigma_s,
        human_cal
    )


    threshold=np.quantile(
        cal_scores,
        1-ALPHA
    )


    pickle.dump(
        model_p,
        open(output/"performance_model.pkl","wb")
    )

    pickle.dump(
        model_s,
        open(output/"similarity_model.pkl","wb")
    )


    with open(output/"config.json","w") as f:

        json.dump(
            {
            "sigma_p":sigma_p,
            "sigma_s":sigma_s,
            "threshold":threshold,
            "alpha":ALPHA
            },
            f,
            indent=4
        )


    print("Training completed")
    print("Threshold:",threshold)



if __name__=="__main__":

    parser=argparse.ArgumentParser()

    parser.add_argument(
        "--input_excel",
        required=True
    )

    parser.add_argument(
        "--output_dir",
        required=True
    )


    args=parser.parse_args()

    main(args)
