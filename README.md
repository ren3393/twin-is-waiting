# Twin Is Waiting

**Live demo:** https://ren3393.github.io/twin-is-waiting/

Upload a photo of your pet and meet its look-alike among shelter animals, then see how long that animal can expect to wait for a home. Everything runs in your browser: the photo never leaves your device.

Built for the Kaggle competition [PetFinder.my "AI Fur Good"](https://www.kaggle.com/competitions/petfinder-ai-fur-good).

## How it works
- **Recognition:** [DINOv2-small](https://huggingface.co/facebook/dinov2-small) (Apache-2.0), quantized to 24.5 MB and run with onnxruntime-web. Each photo becomes 768 numbers (class token and mean patch token), projected by a closed-form linear discriminant trained so that two photos of the same animal land close together.
- **Measured on 1,093 unseen animals:** the right animal is the first match 60.6% of the time (chance 0.1%, colour histogram 20.7%, plain DINOv2 54.9%), and in the top 10 80.1% of the time.
- **Expected wait:** gradient-boosted trees on the listing data, AUC 0.750.
- **No-animal check:** photos too far from every pet are refused (88% of objects, 3% of pets).

## Layout
- `model/`: Python package `twins` (embedding, matching, catalog, wait model) and the Kaggle notebook builder.
- `site/`: static TypeScript site, built with esbuild.

## Run
```bash
cd model
uv run pytest
uv run python -m twins.experiment <data> --pets 3000
uv run python notebook/build.py notebook/twin-is-waiting.ipynb

cd ../site
npm install && npm test && npm run build
```
`<data>` is the folder that holds the competition download (`petfinder-adoption-prediction/`). The site build expects the model at `starter/dinov2-small-quantized.onnx` ([model_quantized.onnx](https://huggingface.co/Xenova/dinov2-small/tree/main/onnx)) and the catalog made by `twins.catalog` in `site/public/`.

## Data
The demo shows a limited subset of photos from the [PetFinder.my Adoption Prediction](https://www.kaggle.com/competitions/petfinder-adoption-prediction) dataset as historical demo data, with attribution, as the competition rules allow. These animals are not currently waiting, and the data may not be used commercially. Payments in the demo are simulated.

## License
Code: Apache-2.0. The photos and listing data remain under the dataset's own terms.
