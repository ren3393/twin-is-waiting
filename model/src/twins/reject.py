"""Finds the similarity below which a photo most likely shows no cat or dog. Checked with everyday objects."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .embed import embed, session
from .match import Projection

# Imagenette classes without animals: cassette player, chain saw, church, horn, truck, pump, golf ball, parachute.
OBJECTS = ("n02979186", "n03000684", "n03028079", "n03394916", "n03417042", "n03425413", "n03445777", "n03888257")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("starter", type=Path)
    parser.add_argument("public", type=Path)
    arguments = parser.parse_args()
    catalog = json.loads((arguments.public / "catalog.json").read_text(encoding="utf-8"))
    size, width = catalog["size"], catalog["input"]
    numbers = np.fromfile(arguments.public / "vectors.bin", "<f4")
    projection = Projection(numbers[:width], numbers[width : width + width * size].reshape(width, size))
    gallery = numbers[width + width * size :].reshape(-1, size)
    objects = [photo for name in OBJECTS for photo in sorted((arguments.starter / "imagenette" / "imagenette2-160" / "val" / name).glob("*.JPEG"))[:25]]
    root = arguments.starter / "petfinder-adoption-prediction"
    train = pd.read_csv(root / "train" / "train.csv")
    # Third photos were never used for fitting the projection.
    pets = [root / "train_images" / f"{pet}-3.jpg" for pet in train[(train["PhotoAmt"] >= 3) & (train["Quantity"] == 1)]["PetID"].sample(200, random_state=5)]
    model = session(arguments.starter, 4)
    best = [(projection.apply(embed(model, photos)) @ gallery.T).max(1) for photos in (pets, objects)]
    for name, values in zip(("pets", "objects"), best, strict=True):
        print(name, "closest similarity, percentiles 5/25/50/75/95:", np.percentile(values, [5, 25, 50, 75, 95]).round(3))
    for limit in np.arange(0.1, 0.6, 0.05):
        print(f"limit {limit:.2f}: {(best[0] < limit).mean():.3f} of pets refused, {(best[1] < limit).mean():.3f} of objects refused")


if __name__ == "__main__":
    main()
