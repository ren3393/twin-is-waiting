"""Builds the Kaggle notebook from the tested modules, so the published code is the code behind the website."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
MODULES = ("embed", "match", "experiment", "waiting", "impact")

INTRO = """# Twin Is Waiting: look-alike search for shelter pets

People photograph their pets every day. **Twin Is Waiting** turns such a photo into support for a rescue animal: a small vision model finds the listed cat or dog that looks most like yours, and you can feed that twin for a day.

This notebook holds the analysis behind the website:

1. **Look-alike search.** Can a model that is small enough for a phone browser recognize an animal in another photo?
2. **Expected wait.** Which animals are likely to wait longer than 100 days? Among nearly equal look-alikes the site shows the one with the greater need.
3. **Errors and limits.**
4. **Funding estimate** per 1,000 visitors.

Data: PetFinder.my Adoption Prediction, from the competition's starter data. No live PetFinder.my page is read."""

CELLS: list[tuple[str, str]] = [
    ("markdown", INTRO),
    ("code", "import importlib.util, subprocess, sys\nif importlib.util.find_spec('onnxruntime') is None:\n    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'onnxruntime'], check=True)"),
    ("markdown", "## The code of the website's models\nThese are the tested modules that also produce the website's files."),
    *[("module", name) for name in MODULES],
    ("code", """import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

STARTER = Path(os.environ.get('STARTER', '/kaggle/input'))
STARTER = next(path.parent for path in STARTER.rglob('petfinder-adoption-prediction') if path.is_dir())
ROOT, WORK = STARTER / 'petfinder-adoption-prediction', Path(os.environ.get('WORK', '.'))
pets = pd.read_csv(ROOT / 'train' / 'train.csv')
print(len(pets), 'listings,', pets['RescuerID'].nunique(), 'rescuers')"""),
    ("markdown", "## 1. What the listings tell\nMore than a quarter of the animals are still listed after 100 days, and young adults between 7 and 36 months wait longest. A site that only shows the cutest animals would send money to those who need it least."),
    ("code", """labels = ['same day', '1-7 days', '8-30 days', '31-90 days', 'over 100 days']
age = pd.cut(pets['Age'], [-1, 2, 6, 12, 36, 300], labels=['0-2', '3-6', '7-12', '13-36', '37+'])
figure, (left, right) = plt.subplots(1, 2, figsize=(11, 3.4))
pets['AdoptionSpeed'].value_counts(normalize=True).sort_index().set_axis(labels).plot.barh(ax=left, color='#2347d9', title='Time until adoption')
(pets['AdoptionSpeed'] == 4).groupby(age, observed=True).mean().plot.bar(ax=right, color='#17694a', title='Share waiting over 100 days, by age in months', xlabel='', rot=0)
plt.tight_layout(); plt.show()"""),
    ("markdown", """## 2. Recognizing an animal in another photo
"Looks alike" has no labels, but a good measure of likeness must at least recognize **the same animal in a different photo**. So the first photo of each animal is the question and the second photos of all test animals are the candidates.

- The split is **by rescuer**: nobody who posted a test animal appears in training.
- Baselines: chance, a colour histogram, and the pretrained model without training.
- DINOv2-small (Apache-2.0) runs in the visitor's browser. On top of it, a linear discriminant projection is fitted in closed form. Its two settings are chosen on separate tuning animals.
- A model that only recognizes the room would fail **among the animals of one rescuer**, so that is measured too."""),
    ("code", "!python -m twins.experiment {STARTER} --work {WORK} --pets 3000 --threads 4"),
    ("markdown", "### Where it fails\nThe same split as above, rebuilt to look at single animals."),
    ("code", """from twins.match import fit, ranks
chosen = pets[(pets['Quantity'] == 1) & (pets['PhotoAmt'] >= 2)]
chosen = chosen.sample(min(3000, len(chosen)), random_state=0).reset_index(drop=True)
saved = np.load(WORK / f'embeddings-{len(chosen)}.npz')
rescuers = pd.factorize(chosen['RescuerID'])[0]
part = np.random.default_rng(0).permutation(rescuers.max() + 1)[rescuers] % 10
train, test = part < 5, part > 5
projection = fit(saved['first'][train], saved['second'][train], 256, 0.1)
queries, gallery = projection.apply(saved['first'][test]), projection.apply(saved['second'][test])
tested = chosen[test].reset_index(drop=True)
tested['found'] = ranks(queries, gallery) == 0
tested['kind'] = tested['Type'].map({1: 'dog', 2: 'cat'})
tested['age'] = pd.cut(tested['Age'], [-1, 2, 6, 12, 300], labels=['0-2 months', '3-6', '7-12', '13+'])
colours = pd.read_csv(ROOT / 'color_labels.csv').set_index('ColorID')['ColorName']
tested['colour'] = tested['Color1'].map(colours)
for column in ('kind', 'age', 'colour'):
    display(tested.groupby(column, observed=True)['found'].agg(['mean', 'size']).round(3).rename(columns={'mean': 'found first', 'size': 'animals'}))"""),
    ("code", """def photo(pet, number):
    with Image.open(ROOT / 'train_images' / f'{pet}-{number}.jpg') as image:
        return image.convert('RGB')

def show(rows, title):
    similarity = queries @ gallery.T
    figure, axes = plt.subplots(3, len(rows), figsize=(2.1 * len(rows), 6.4))
    for column, row in enumerate(rows):
        for line, (pet, number) in enumerate(((row, 1), (row, 2), (int(similarity[row].argmax()), 2))):
            axes[line, column].imshow(photo(tested['PetID'][pet], number)); axes[line, column].axis('off')
    for line, name in enumerate(('question', 'right answer', 'model\\'s choice')):
        axes[line, 0].set_title(name, loc='left', fontsize=9)
    figure.suptitle(title); plt.tight_layout(); plt.show()

show(np.flatnonzero(~tested['found'])[:7], 'First seven misses in the test set, not hand-picked')"""),
    ("markdown", """Three kinds of misses appear here: another animal that really looks alike, which is harmless on a site about look-alikes; collages; and listings whose second photo shows a different animal, which no model could match. The score above therefore understates the search a little. Cats are found less often than dogs."""),
    ("markdown", """## 3. The twins themselves
The site never shows the same animal back; it shows the closest **other** animal. Below are the first seven test animals, in order, with their twins among the other test animals."""),
    ("code", """similarity = queries @ queries.T
np.fill_diagonal(similarity, -np.inf)
figure, axes = plt.subplots(2, 7, figsize=(14.5, 4.4))
for column in range(7):
    for line, pet in enumerate((column, int(similarity[column].argmax()))):
        axes[line, column].imshow(photo(tested['PetID'][pet], 1)); axes[line, column].axis('off')
axes[0, 0].set_title('pet', loc='left'); axes[1, 0].set_title('twin', loc='left')
plt.tight_layout(); plt.show()"""),
    ("markdown", """## 4. Who will wait longer than 100 days?
Cross-validated **by rescuer**. The rescuer and the state are not used, because help should not depend on who posted the animal or where. The site only needs a trustworthy probability, so calibration matters as much as ranking."""),
    ("code", "!python -m twins.waiting {STARTER}"),
    ("code", """from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold
from twins.waiting import features, model
table, waiting = features(pets), pets['AdoptionSpeed'] == 4
fold, held_out = next(GroupKFold(5).split(table, waiting, pets['RescuerID']))
fitted = model().fit(table.iloc[fold], waiting.iloc[fold])
drop = permutation_importance(fitted, table.iloc[held_out], waiting.iloc[held_out], scoring='roc_auc', n_repeats=5, random_state=0)
pd.Series(drop.importances_mean, table.columns).sort_values().tail(10).plot.barh(figsize=(7, 3.4), color='#17694a', title='Loss of AUC when a column is shuffled (held-out rescuers)')
plt.tight_layout(); plt.show()"""),
    ("markdown", """## 5. Does choosing by need change who gets help?
Among look-alikes within 0.05 of the best similarity, the site shows the animal with the highest expected wait. The table compares that rule with always showing the closest animal. The expected wait of every animal comes from a model that never saw its rescuer, and the first column is **what really happened** to the animals shown."""),
    ("code", """from sklearn.model_selection import cross_val_predict
unseen = cross_val_predict(model(), table, waiting, groups=pets['RescuerID'], cv=GroupKFold(5), method='predict_proba')[:, 1]
chance = pd.Series(unseen, pets['PetID'])[tested['PetID']].to_numpy()
real = (tested['AdoptionSpeed'] == 4).to_numpy()
closest = similarity.argmax(1)
best = similarity.max(1)
needed = np.array([max(np.flatnonzero(row >= top - 0.05), key=lambda pet: chance[pet]) for row, top in zip(similarity, best)])
rows = np.arange(len(tested))
pd.DataFrame({
    'really waited over 100 days': [real[closest].mean(), real[needed].mean()],
    'expected to': [chance[closest].mean(), chance[needed].mean()],
    'mean similarity': [similarity[rows, closest].mean(), similarity[rows, needed].mean()],
    'different animals shown': [len(set(closest)), len(set(needed))],
    'most often shown animal': [np.bincount(closest).max(), np.bincount(needed).max()],
}, index=['closest animal', 'closest, then need']).round(3)"""),
    ("markdown", """## 6. Funding estimate per 1,000 visitors
Assumptions, not measurements. Hosting and inference cost nothing per visitor, because the site is static and the model runs on the visitor's device. The fixed fee of a bank transfer would eat a third of the smallest gift, so small gifts should use QR or wallet payments."""),
    ("code", """from twins.impact import Assumptions, bank_transfer, per_thousand, wallet
from dataclasses import replace
scenarios = {'low': replace(Assumptions(), uploads=0.2, givers_per_upload=0.015), 'base': Assumptions(), 'high': replace(Assumptions(), uploads=0.5, givers_per_upload=0.05)}
pd.DataFrame({(name, label): per_thousand(given, fee) for name, given in scenarios.items() for label, fee in (('bank', bank_transfer), ('wallet', wallet))}).T.round(1)"""),
    ("markdown", """## Limits
- Two photos of one animal were often taken on the same day in the same place. The test among one rescuer's animals reduces this effect but does not remove it.
- "Looks alike" is judged here through recognition and through matching species, breed and colour. No people rated the twins.
- The listings are historical and Malaysian. The expected wait must be refitted on current data before real use.
- Conversion rates are assumptions. The first thing to measure after launch is how many visitors upload a photo and how many of them give."""),
]


def main() -> None:
    cells = []
    for kind, text in CELLS:
        if kind == "module":
            text = f"%%writefile twins/{text}.py\n" + (HERE.parent / "src" / "twins" / f"{text}.py").read_text(encoding="utf-8")
            kind = "code"
        cell = {"cell_type": kind, "metadata": {}, "source": text.rstrip("\n").splitlines(keepends=True), "id": f"cell-{len(cells)}"}
        cells.append(cell | ({"execution_count": None, "outputs": []} if kind == "code" else {}))
    folder = "import pathlib\npathlib.Path('twins').mkdir(exist_ok=True)\npathlib.Path('twins/__init__.py').touch()"
    cells[1]["source"] = (folder + "\n" + "".join(cells[1]["source"])).splitlines(keepends=True)
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
    Path(sys.argv[1]).write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
