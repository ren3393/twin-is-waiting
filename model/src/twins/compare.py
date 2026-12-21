"""Measures other vision models on the same animals and split as twins.experiment, to see if a larger download pays off."""

import argparse
import time
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime
import pandas as pd
from PIL import Image, ImageOps

from .embed import SIZE
from .match import fit, normalize, ranks, recall, same_group

HUB = "https://huggingface.co/Xenova/"
MODELS = {
    "dinov2-small-flip": (HUB + "dinov2-small/resolve/main/onnx/model_quantized.onnx", "imagenet"),
    "dinov2-base": (HUB + "dinov2-base/resolve/main/onnx/model_quantized.onnx", "imagenet"),
    "clip-b32-int8": (HUB + "clip-vit-base-patch32/resolve/main/onnx/vision_model_int8.onnx", "clip"),
}
NORMS = {
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "clip": ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
}


def pixels(path: Path, norm: str, flip: bool) -> np.ndarray:
    mean, deviation = (np.array(values, np.float32) for values in NORMS[norm])
    with Image.open(path) as image:
        image = image.convert("RGB")
        if flip:
            image = ImageOps.mirror(image)
        scale = SIZE / max(image.size)
        small = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.BICUBIC)
    square = Image.new("RGB", (SIZE, SIZE), (124, 116, 104))
    square.paste(small, ((SIZE - small.width) // 2, (SIZE - small.height) // 2))
    return ((np.asarray(square, np.float32) / 255 - mean) / deviation).transpose(2, 0, 1)


def vectors(model: onnxruntime.InferenceSession, photos: list[Path], norm: str, flip: bool) -> np.ndarray:
    names = [output.name for output in model.get_outputs()]
    parts = []
    for start in range(0, len(photos), 16):
        batch = np.stack([pixels(path, norm, flip) for path in photos[start : start + 16]])
        outputs = dict(zip(names, model.run(None, {model.get_inputs()[0].name: batch}), strict=True))
        if "image_embeds" in outputs:
            parts.append(outputs["image_embeds"])
        else:
            tokens = outputs[names[0]]
            parts.append(np.concatenate([tokens[:, 0], tokens[:, 1:].mean(1)], axis=1))
    return np.concatenate(parts).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("starter", type=Path)
    parser.add_argument("models", nargs="+", choices=sorted(MODELS))
    parser.add_argument("--pets", type=int, default=3000)
    parser.add_argument("--threads", type=int, default=2)
    arguments = parser.parse_args()
    root = arguments.starter / "petfinder-adoption-prediction"
    pets = pd.read_csv(root / "train" / "train.csv")
    pets = pets[(pets["Quantity"] == 1) & (pets["PhotoAmt"] >= 2)]
    pets = pets.sample(min(arguments.pets, len(pets)), random_state=0).reset_index(drop=True)
    photos = [[root / "train_images" / f"{pet}-{number}.jpg" for pet in pets["PetID"]] for number in (1, 2)]
    rescuers = pd.factorize(pets["RescuerID"])[0]
    part = np.random.default_rng(0).permutation(rescuers.max() + 1)[rescuers] % 10
    train, tune, test = part < 5, part == 5, part > 5
    for name in arguments.models:
        url, norm = MODELS[name]
        path = arguments.starter / url.split("/resolve/")[0].rsplit("/", 1)[1] / Path(url).name
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            urllib.request.urlretrieve(url, path.with_suffix(".part"))
            path.with_suffix(".part").replace(path)
        cache = arguments.starter / f"embeddings-{name}-{len(pets)}.npz"
        if cache.exists():
            saved = np.load(cache)
            first, second = saved["first"], saved["second"]
        else:
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = arguments.threads
            model = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
            start = time.monotonic()
            first, second = (vectors(model, side, norm, False) for side in photos)
            if name.endswith("-flip"):
                first = normalize(first) + normalize(vectors(model, photos[0], norm, True))
                second = normalize(second) + normalize(vectors(model, photos[1], norm, True))
            np.savez(cache, first=first, second=second)
            print(f"{name}: {(time.monotonic() - start) / 2 / len(pets) * 1000:.0f} ms per photo, {path.stat().st_size / 2**20:.1f} MiB", flush=True)
        options = [(size, shrink) for size in (64, 128, 256) for shrink in (0.03, 0.1, 0.3) if size < first.shape[1]]
        best = max(options, key=lambda o: recall(ranks(*(fit(first[train], second[train], *o).apply(x[tune]) for x in (first, second))), 1))
        projection = fit(first[train], second[train], *best)
        for label, (queries, gallery) in {"plain": (normalize(first[test]), normalize(second[test])), f"projection {best}": (projection.apply(first[test]), projection.apply(second[test]))}.items():
            places = ranks(queries, gallery)
            print(f"{name} {label}: recall@1 {recall(places, 1):.3f}, @10 {recall(places, 10):.3f}, one rescuer {same_group(queries, gallery, rescuers[test])[0]:.3f}", flush=True)


if __name__ == "__main__":
    main()
