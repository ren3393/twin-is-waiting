"""Photo embeddings from the same quantized DINOv2 file that the website runs in the browser."""

import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime
from PIL import Image

URL = "https://huggingface.co/Xenova/dinov2-small/resolve/main/onnx/model_quantized.onnx"
SIZE = 224
MEAN, DEVIATION = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def prepare(image: Image.Image) -> np.ndarray:
    """Whole photo on a square, because a centre crop often cuts off the animal."""
    image = image.convert("RGB")
    scale = SIZE / max(image.size)
    small = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.BICUBIC)
    square = Image.new("RGB", (SIZE, SIZE), (124, 116, 104))
    square.paste(small, ((SIZE - small.width) // 2, (SIZE - small.height) // 2))
    return ((np.asarray(square, np.float32) / 255 - MEAN) / DEVIATION).transpose(2, 0, 1)


def session(folder: Path, threads: int) -> onnxruntime.InferenceSession:
    path = folder / "dinov2-small-quantized.onnx"
    if not path.exists():
        temporary = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, temporary)
        temporary.replace(path)
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def embed(model: onnxruntime.InferenceSession, photos: Sequence[Path], batch: int = 32) -> np.ndarray:
    """Class token and mean patch token side by side, 768 numbers per photo."""
    def read(path: Path) -> np.ndarray:
        with Image.open(path) as image:
            return prepare(image)

    parts = []
    with ThreadPoolExecutor(2) as pool:
        for start in range(0, len(photos), batch):
            pixels = np.stack(list(pool.map(read, photos[start : start + batch])))
            tokens = model.run(None, {model.get_inputs()[0].name: pixels})[0]
            parts.append(np.concatenate([tokens[:, 0], tokens[:, 1:].mean(1)], axis=1))
    return np.concatenate(parts).astype(np.float32)
