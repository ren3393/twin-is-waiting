"""Writes what the website needs: a small demo catalogue, its photo vectors and the learned projection."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .embed import embed, session
from .match import fit
from .waiting import STILL_WAITING, features, model

NAME = re.compile(r"[A-Za-z][A-Za-z' -]{1,14}")
# Looked through by eye: collages, written-on photos (some with contact details), several animals, or no visible animal.
UNSUITABLE = """
146882f39 1b6a0a4f2 1c63228a7 3a0d06e63 3e85088a7 3ea095f8a 3fc0ccb82 5b52fa500 5c427bbbd 5fa324ba3
65da5b76e 76bf1e6bb 7b9878695 85158c3b1 8d37372d5 8dbb39173 9fc096ece a590480ae a6bbfd052 adbad85c3
b1fbf1225 be5fc85a5 c89dac0eb e4e6cd845 e501b45de e961931e3 f00ab93ab f054d3aae f5c96ebdf fe0df7f68
""".split()
# Clear photos without people, from the training part, so a sample is never its own twin.
SAMPLES = ("7b13bde34", "048df7861", "ca144ac2a")


def listed(table: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Single animals with a plain name; free text is never published because it holds phone numbers."""
    names = table["Name"].fillna("").str.strip()
    good = names.map(lambda name: bool(NAME.fullmatch(name))) & ~names.str.lower().str.contains("name|adopt|kitten|puppy|puppies|sold|call")
    chosen = table[good & (table["Quantity"] == 1) & (table["PhotoAmt"] >= 1)].assign(Name=names)
    return pd.concat([group.sample(min(limit // 2, len(group)), random_state=1) for _, group in chosen.groupby("Type")]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("starter", type=Path)
    parser.add_argument("public", type=Path)
    parser.add_argument("--pairs", type=Path, required=True, help="embeddings saved by twins.experiment")
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--shrink", type=float, default=0.1)
    parser.add_argument("--animals", type=int, default=240)
    arguments = parser.parse_args()
    root = arguments.starter / "petfinder-adoption-prediction"
    train, test = pd.read_csv(root / "train" / "train.csv"), pd.read_csv(root / "test" / "test.csv")
    breeds = pd.read_csv(root / "breed_labels.csv").set_index("BreedID")["BreedName"]
    colours = pd.read_csv(root / "color_labels.csv").set_index("ColorID")["ColorName"]

    waiting = model().fit(features(train), train["AdoptionSpeed"] == STILL_WAITING)
    animals = listed(test, arguments.animals)
    animals = animals[~animals["PetID"].isin(UNSUITABLE)].reset_index(drop=True)
    chance = waiting.predict_proba(features(animals))[:, 1]
    photos = [root / "test_images" / f"{pet}-1.jpg" for pet in animals["PetID"]]
    pairs = np.load(arguments.pairs)
    projection = fit(pairs["first"], pairs["second"], arguments.size, arguments.shrink)
    vectors = projection.apply(embed(session(arguments.starter, 4), photos))

    target = arguments.public / "animals"
    target.mkdir(parents=True, exist_ok=True)
    for old in target.glob("*.webp"):
        old.unlink()
    entries = []
    for index, animal in animals.iterrows():
        with Image.open(photos[index]) as image:
            image = image.convert("RGB")
            image.thumbnail((560, 560))
            image.save(target / f"{index}.webp", quality=78)
        entries.append({
            "id": index, "name": animal["Name"].title(), "species": "dog" if animal["Type"] == 1 else "cat", "ageMonths": int(animal["Age"]),
            "sex": {1: "male", 2: "female"}.get(animal["Gender"], "mixed"), "breed": str(breeds.get(animal["Breed1"], "Mixed Breed")),
            "colours": [str(colours[animal[key]]) for key in ("Color1", "Color2", "Color3") if animal[key] > 0],
            "vaccinated": bool(animal["Vaccinated"] == 1), "sterilized": bool(animal["Sterilized"] == 1), "longWait": round(float(chance[index]), 3),
        })
    samples = arguments.public / "samples"
    samples.mkdir(exist_ok=True)
    for number, pet in enumerate(SAMPLES, start=1):
        with Image.open(root / "train_images" / f"{pet}-1.jpg") as image:
            image.convert("RGB").save(samples / f"sample-{number}.webp", quality=82)
    (arguments.public / "catalog.json").write_text(json.dumps({"size": arguments.size, "input": int(projection.mean.size), "animals": entries}), encoding="utf-8")
    np.concatenate([projection.mean.ravel(), projection.matrix.ravel(), vectors.ravel()]).astype("<f4").tofile(arguments.public / "vectors.bin")
    print(f"{len(entries)} animals, {sum(f.stat().st_size for f in target.iterdir()) / 1e6:.1f} MB of photos")


if __name__ == "__main__":
    main()
