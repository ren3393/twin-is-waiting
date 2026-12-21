"""Can the model recognize an animal in another photo, and do its look-alikes share looks? Compared with baselines."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .embed import embed, session
from .match import fit, normalize, ranks, recall, same_group

LOOKS = ("Type", "Breed1", "Color1", "MaturitySize", "FurLength")


def colours(photos: list[Path]) -> np.ndarray:
    """Baseline without a neural network: 4x4x4 colour histogram."""
    rows = []
    for path in photos:
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("RGB").resize((64, 64))).reshape(-1, 3) // 64
        rows.append(np.bincount(pixels @ np.array([16, 4, 1]), minlength=64))
    return np.sqrt(np.array(rows, np.float32))


def agreement(vectors: np.ndarray, pets: pd.DataFrame) -> dict[str, float]:
    """How often the best look-alike among the other animals has the same listed looks."""
    similarity = vectors @ vectors.T
    np.fill_diagonal(similarity, -np.inf)
    twin = similarity.argmax(1)
    return {name: float((pets[name].to_numpy() == pets[name].to_numpy()[twin]).mean()) for name in LOOKS}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("starter", type=Path)
    parser.add_argument("--pets", type=int, default=3000)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--work", type=Path, help="folder for the model and the embeddings, when the data is read-only")
    arguments = parser.parse_args()
    work = arguments.work or arguments.starter
    root = arguments.starter / "petfinder-adoption-prediction"
    pets = pd.read_csv(root / "train" / "train.csv")
    # Listings with several animals would make "the same animal" meaningless.
    pets = pets[(pets["Quantity"] == 1) & (pets["PhotoAmt"] >= 2)]
    pets = pets.sample(min(arguments.pets, len(pets)), random_state=0).reset_index(drop=True)
    photos = [[root / "train_images" / f"{pet}-{number}.jpg" for pet in pets["PetID"]] for number in (1, 2)]
    cache = work / f"embeddings-{len(pets)}.npz"
    if cache.exists():
        saved = np.load(cache)
        first, second = saved["first"], saved["second"]
    else:
        start, model = time.monotonic(), session(work, arguments.threads)
        first, second = embed(model, photos[0]), embed(model, photos[1])
        np.savez(cache, first=first, second=second)
        print(f"{(time.monotonic() - start) / 2 / len(pets) * 1000:.0f} ms per photo")
    # The same rescuer photographs many animals in one room, so rescuers are never shared between the parts.
    rescuers = pd.factorize(pets["RescuerID"])[0]
    part = np.random.default_rng(0).permutation(rescuers.max() + 1)[rescuers] % 10
    train, tune, test = part < 5, part == 5, part > 5
    print(f"{train.sum()} animals for training, {tune.sum()} for tuning, {test.sum()} for the test")

    options = [(size, shrink) for size in (64, 128, 256) for shrink in (0.03, 0.1, 0.3)]

    def tuned(option: tuple[int, float]) -> float:
        projection = fit(first[train], second[train], *option)
        return recall(ranks(projection.apply(first[tune]), projection.apply(second[tune])), 1)

    best = max(options, key=tuned)
    projection = fit(first[train], second[train], *best)
    histogram = [normalize(colours([p for p, keep in zip(side, test, strict=True) if keep])) for side in photos]
    methods = {
        "colour histogram": histogram,
        "DINOv2": [normalize(first[test]), normalize(second[test])],
        f"DINOv2 + learned projection {best}": [projection.apply(first[test]), projection.apply(second[test])],
    }
    tested = pets[test].reset_index(drop=True)
    print(f"random guess: recall@1 {1 / test.sum():.4f}, recall@10 {10 / test.sum():.4f}")
    shares = {name: float((tested[name].value_counts(normalize=True) ** 2).sum()) for name in LOOKS}
    print("random twin:", {name: round(value, 3) for name, value in shares.items()})
    for name, (queries, gallery) in methods.items():
        places = ranks(queries, gallery)
        error = np.sqrt(recall(places, 1) * (1 - recall(places, 1)) / len(places))
        print(f"{name}: recall@1 {recall(places, 1):.3f} +- {error:.3f}, @5 {recall(places, 5):.3f}, @10 {recall(places, 10):.3f}")
        found, chance, count = same_group(queries, gallery, rescuers[test])
        print(f"   among one rescuer's animals: recall@1 {found:.3f}, chance {chance:.3f}, {count} animals")
        print("   twin looks:", {key: round(value, 3) for key, value in agreement(queries, tested).items()})


if __name__ == "__main__":
    main()
