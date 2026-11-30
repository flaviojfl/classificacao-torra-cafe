import json
from pathlib import Path

import cv2
import numpy as np
import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "projeto_cafe.ipynb"


def load_functions():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    namespace = {}
    for cell in cells:
        source = "".join(cell["source"])
        if source.startswith("# [funcoes]"):
            exec(source, namespace)  # noqa: S102 - código do próprio projeto
    return namespace


@pytest.fixture(scope="module")
def nb():
    return load_functions()


def test_gabor_kernels_returns_12_pairs(nb):
    kernels = nb["gabor_kernels"]()
    assert len(kernels) == 12  # 4 orientações x 3 comprimentos de onda


def test_gabor_kernels_have_zero_mean(nb):
    for even, odd in nb["gabor_kernels"]():
        assert even.shape == odd.shape
        assert abs(even.mean()) < 1e-6
        assert abs(odd.mean()) < 1e-6


def vertical_stripes(period=8, size=224):
    x = np.arange(size)
    row = 127 + 127 * np.sin(2 * np.pi * x / period)
    gray = np.tile(row, (size, 1)).astype(np.uint8)
    return np.dstack([gray, gray, gray])


def test_gabor_features_has_72_finite_values(nb):
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
    features = nb["gabor_features"](image)
    assert features.shape == (72,)  # 3 canais x 12 filtros x (média, desvio)
    assert np.isfinite(features).all()


def test_gabor_features_flat_image_gives_zero(nb):
    image = np.full((224, 224, 3), 120, dtype=np.uint8)
    assert np.abs(nb["gabor_features"](image)).max() < 1e-2


def test_gabor_features_respond_to_matching_orientation(nb):
    features = nb["gabor_features"](vertical_stripes())
    # canal L*, comprimento de onda 8 (índice 1), médias em 0 e 90 graus
    matching = features[(1 * 4 + 0) * 2]
    perpendicular = features[(1 * 4 + 2) * 2]
    assert matching > 5 * perpendicular


def test_color_moments_flat_image(nb):
    image = np.full((224, 224, 3), (40, 80, 160), dtype=np.uint8)
    expected = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[0, 0]
    moments = nb["color_moments"](image)
    assert moments.shape == (9,)
    np.testing.assert_allclose(moments[:3], expected)
    np.testing.assert_allclose(moments[3:], 0, atol=1e-6)


def test_color_moments_skew_is_positive_for_few_bright_pixels(nb):
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    image[0] = 255
    assert nb["color_moments"](image)[6] > 0  # assimetria do canal L*


@pytest.mark.parametrize(("use_color", "size"), [(False, 72), (True, 81)])
def test_extract_features_size(nb, use_color, size):
    image = np.full((224, 224, 3), 120, dtype=np.uint8)
    features = nb["extract_features"](image, use_color=use_color)
    assert features.shape == (size,)


def save_image(path, value=100):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((8, 8, 3), value, dtype=np.uint8))


def test_load_dataset_uses_folder_name_as_label(nb, tmp_path):
    save_image(tmp_path / "Light" / "light (1).png")
    save_image(tmp_path / "Dark" / "dark (1).png")
    images, labels = nb["load_dataset"](tmp_path)
    assert len(images) == 2
    assert list(labels) == ["Dark", "Light"]


def test_load_dataset_empty_folder_raises(nb, tmp_path):
    with pytest.raises(ValueError, match="Nenhuma imagem"):
        nb["load_dataset"](tmp_path)


def test_load_dataset_unreadable_image_raises(nb, tmp_path):
    (tmp_path / "Dark").mkdir()
    (tmp_path / "Dark" / "broken.png").write_text("not an image")
    with pytest.raises(ValueError, match="ilegível"):
        nb["load_dataset"](tmp_path)


def test_count_identical_images(nb, tmp_path):
    train, test = tmp_path / "train", tmp_path / "test"
    save_image(train / "Dark" / "a.png", value=10)
    save_image(test / "Dark" / "copy.png", value=10)
    save_image(test / "Dark" / "other.png", value=20)
    assert nb["count_identical_images"](train, test) == 1


def flat(value):
    return np.full((8, 8, 3), value, dtype=np.uint8)


def test_remove_repeated_images(nb):
    images = [flat(10), flat(20), flat(30), flat(20)]
    labels = np.array(["Dark", "Light", "Medium", "Light"])
    kept, kept_labels = nb["remove_repeated_images"](images, labels, [flat(10)])
    assert [int(image[0, 0, 0]) for image in kept] == [20, 30]
    assert list(kept_labels) == ["Light", "Medium"]
