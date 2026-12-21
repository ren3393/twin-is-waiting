import numpy as np
from PIL import Image

from twins.embed import SIZE, prepare
from twins.match import fit, normalize, ranks, recall, same_group


def test_projection_finds_the_animal_behind_changing_backgrounds() -> None:
    random = np.random.default_rng(0)
    animals = random.normal(size=(400, 8))
    photos = [np.concatenate([animals + random.normal(size=(400, 8)) * 0.1, random.normal(size=(400, 8)) * 4], axis=1) for _ in range(2)]
    train, test = slice(0, 200), slice(200, 400)
    plain = recall(ranks(normalize(photos[0][test]), normalize(photos[1][test])), 1)
    learned = fit(photos[0][train], photos[1][train], 8, 0.01)
    found = recall(ranks(learned.apply(photos[0][test]), learned.apply(photos[1][test])), 1)
    assert found > 0.5
    assert found > 3 * plain


def test_rank_counts_better_candidates() -> None:
    vectors = normalize(np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert ranks(vectors, vectors).tolist() == [0, 0]
    assert ranks(vectors, vectors[::-1]).tolist() == [1, 1]


def test_any_photo_shape_is_accepted() -> None:
    for shape in ((10, 3000), (3000, 10), (1, 1), (640, 480)):
        assert prepare(Image.new("L", shape)).shape == (3, SIZE, SIZE)


def test_background_recognition_is_exposed_within_a_group() -> None:
    random = np.random.default_rng(0)
    groups = np.repeat(np.arange(20), 10)
    rooms, animals = random.normal(size=(20, 16))[groups], random.normal(size=(200, 16))
    noise = lambda: random.normal(size=(200, 16)) * 0.01  # noqa: E731
    by_room = same_group(normalize(rooms + noise()), normalize(rooms + noise()), groups)
    by_animal = same_group(normalize(animals + noise()), normalize(animals + noise()), groups)
    assert by_room[0] < 0.25
    assert by_animal[0] > 0.95
    assert by_animal[1:] == (0.1, 200)
