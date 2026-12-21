"""Chance that an animal is still waiting after 100 days, from its listing. Used to steer donations, not to rank looks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LISTED = ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "PhotoAmt"]
STILL_WAITING = 4


def features(pets: pd.DataFrame) -> pd.DataFrame:
    """The rescuer and the state are left out: a donation should not depend on who or where the rescuer is."""
    table = pets[LISTED].astype(float)
    table["DescriptionLength"] = pets["Description"].fillna("").str.len()
    table["Mixed"] = (pets["Breed1"].eq(307) | pets["Breed2"].gt(0)).astype(float)
    return table


def model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=250, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, random_state=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("starter", type=Path)
    pets = pd.read_csv(parser.parse_args().starter / "petfinder-adoption-prediction" / "train" / "train.csv")
    waiting, table = (pets["AdoptionSpeed"] == STILL_WAITING).to_numpy(), features(pets)
    folds = GroupKFold(5)
    candidates = {
        "age only": (make_pipeline(StandardScaler(), LogisticRegression()), table[["Age"]]),
        "logistic regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), table),
        "boosted trees": (model(), table),
    }
    print(f"{len(pets)} listings, {waiting.mean():.3f} still waiting; Brier of the base rate {brier_score_loss(waiting, np.full(len(waiting), waiting.mean())):.4f}")
    for name, (estimator, columns) in candidates.items():
        chance = cross_val_predict(estimator, columns, waiting, groups=pets["RescuerID"], cv=folds, method="predict_proba")[:, 1]
        print(f"{name}: AUC {roc_auc_score(waiting, chance):.3f}, Brier {brier_score_loss(waiting, chance):.4f}")
    real, predicted = calibration_curve(waiting, chance, n_bins=5, strategy="quantile")
    print("calibration (predicted, real):", [(round(float(p), 2), round(float(r), 2)) for p, r in zip(predicted, real, strict=True)])
    for kind, label in ((1, "dogs"), (2, "cats")):
        chosen = (pets["Type"] == kind).to_numpy()
        print(f"{label}: AUC {roc_auc_score(waiting[chosen], chance[chosen]):.3f}")


if __name__ == "__main__":
    main()
