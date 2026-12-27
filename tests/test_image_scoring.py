"""Decoding, scoring, and selection behaviour checked against known pixel values."""

from __future__ import annotations

import struct
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from photo_curator import scoring
from photo_curator.models import HEIC_SUPPORTED, ScoredImage, get_deepface
from photo_curator.scoring import (
    aesthetic_score_batch,
    calculate_total_score,
    emotion_score,
    encode_reference_text,
    load_clip_model,
    load_image,
    technical_score,
)
from photo_curator.selection import filter_near_duplicates

SAMPLES = Path(__file__).resolve().parents[1] / "sample_photos"
ORIENTATION, WHITE_IS_ZERO = 0x0112, {262: 0}


def corners(size=(40, 24)) -> Image.Image:
    """An asymmetric picture: red top-left, blue top-right, green bottom-left."""
    image = Image.new("RGB", size, (255, 255, 255))
    width, height = size
    image.paste((255, 0, 0), (0, 0, width // 2, height // 2))
    image.paste((0, 0, 255), (width // 2, 0, width, height // 2))
    image.paste((0, 255, 0), (0, height // 2, width // 2, height))
    return image


# How a camera stores an upright scene for each orientation tag.
STORED = {
    1: None,
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_90,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_270,
}


@pytest.mark.parametrize("orientation", STORED)
def test_exif_orientation_restores_the_upright_scene(tmp_path, orientation):
    upright = corners()
    method = STORED[orientation]
    stored = upright.transpose(method) if method is not None else upright
    exif = stored.getexif()
    exif[ORIENTATION] = orientation
    path = tmp_path / "photo.png"
    stored.save(path, exif=exif)
    pil, bgr = load_image(path)
    assert np.array_equal(np.asarray(pil), np.asarray(upright))
    assert np.array_equal(bgr[..., ::-1], np.asarray(upright))


def test_photo_with_malformed_exif_is_still_rotated_and_scored(tmp_path):
    """Pillow cannot re-serialise this ResolutionUnit, but the pixels are fine."""
    entries = struct.pack("<HHIHH", ORIENTATION, 3, 1, 6, 0)
    entries += struct.pack("<HHI", 0x0128, 2, 2) + b"2\0\0\0"
    tiff = b"II*\0" + struct.pack("<IH", 8, 2) + entries + struct.pack("<I", 0)
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (30, 10)).save(path, exif=b"Exif\0\0" + tiff)
    pil, bgr = load_image(path)
    assert pil is not None and pil.size == (10, 30)
    assert bgr.shape == (30, 10, 3)


@pytest.mark.parametrize("error", [struct.error, TypeError, EOFError, RuntimeError, KeyError])
def test_any_decoder_failure_skips_only_that_photo(tmp_path, caplog, error):
    path = tmp_path / "broken.jpg"
    Image.new("RGB", (4, 4)).save(path)
    with mock.patch("photo_curator.scoring.Image.open", side_effect=error("decoder bug")):
        assert load_image(path) == (None, None)
    assert "broken.jpg" in caplog.text


@pytest.mark.skipif(not HEIC_SUPPORTED, reason="HEIC extra is not installed")
def test_corrupt_heic_is_skipped(tmp_path):
    path = tmp_path / "photo.heic"
    corners((64, 64)).save(path, format="HEIF")
    data = bytearray(path.read_bytes())
    for offset in range(60, len(data), 7):
        broken = bytearray(data)
        broken[offset] ^= 0x7F
        path.write_bytes(broken)
        load_image(path)  # Must never raise, whatever the decoder does.


@pytest.mark.parametrize("compression", [None, "tiff_lzw"])
@pytest.mark.parametrize("mode", ["L", "I;16", "P", "CMYK", "RGB"])
def test_rotated_tiff_is_decoded_correctly(tmp_path, mode, compression):
    upright = Image.open(SAMPLES / "portrait.jpg").convert("L").resize((80, 60))
    if mode == "I;16":
        wide = np.asarray(upright).astype(np.uint16) * 257
        stored = Image.fromarray(np.ascontiguousarray(np.rot90(wide)))
    else:
        stored = upright.transpose(Image.Transpose.ROTATE_90).convert(mode)
    path = tmp_path / "scan.tif"
    options = {"compression": compression} if compression else {}
    stored.save(path, tiffinfo={274: 6}, **options)
    pil, _ = load_image(path)
    assert pil.size == (80, 60)
    difference = np.abs(np.asarray(pil)[..., 0].astype(int) - np.asarray(upright).astype(int))
    assert difference.max() <= 1


def test_16bit_white_is_zero_tiff_is_not_a_negative(tmp_path):
    path = tmp_path / "scan.tif"
    samples = np.array([[0, 16384, 65535]], dtype=np.uint16)
    Image.fromarray(samples).save(path, tiffinfo=WHITE_IS_ZERO)
    with Image.open(path) as raw:
        assert raw.tag_v2[262] == 0
    pil, _ = load_image(path)
    assert np.asarray(pil)[0, :, 0].tolist() == [255, 191, 0]


# --- Technical score --------------------------------------------------------


@pytest.mark.parametrize("name", sorted(p.name for p in SAMPLES.glob("*.jpg")))
@pytest.mark.parametrize("edge", [400, 200])
def test_smaller_copy_never_looks_sharper_than_its_original(name, edge):
    original = cv2.imread(str(SAMPLES / name))
    scale = edge / max(original.shape[:2])
    small = cv2.resize(original, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    assert technical_score(small) <= technical_score(original) + 0.005


def test_sharpness_changes_gradually_below_the_analysis_size():
    """A 1000px export must not be marked down as if it were a thumbnail."""
    photo = Image.open(SAMPLES / "castle.jpg").convert("RGB")
    # Tiling gives fine detail at 2048px without enlarging, which would blur it.
    source = Image.new("RGB", (2400, 1800))
    for x in range(0, 2400, 800):
        for y in range(0, 1800, 600):
            source.paste(photo, (x, y))

    def sharpness(edge):
        export = source.resize((edge, edge * 3 // 4), Image.Resampling.LANCZOS)
        gray = np.asarray(export)[..., ::-1] // 2  # Halve contrast to avoid saturation.
        brightness = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY).mean() / 255
        return 2 * technical_score(gray) - (1 - 2 * abs(brightness - 0.5))

    full, slightly_smaller, small = sharpness(1024), sharpness(1000), sharpness(400)
    assert full < 0.99, "fixture saturates the sharpness scale"
    assert 0.75 * full < slightly_smaller <= full
    assert small < 0.5 * full


def test_large_image_scores_like_its_analysis_sized_version():
    photo = cv2.imread(str(SAMPLES / "flower.jpg"))
    large = cv2.resize(photo, (2400, 1800), interpolation=cv2.INTER_CUBIC)
    reduced = cv2.resize(large, (1024, 768), interpolation=cv2.INTER_AREA)
    assert technical_score(large) == pytest.approx(technical_score(reduced), abs=1e-3)


@pytest.mark.parametrize("size", [100, 2000])
@pytest.mark.parametrize("channels", [5, 8])
def test_extra_channels_are_ignored_at_any_size(size, channels):
    image = np.zeros((size, size, channels), dtype=np.uint8)
    image[..., :3] = (10, 60, 200)
    image[..., 3:] = 255
    assert technical_score(image) == pytest.approx(technical_score(image[..., :3].copy()))


@pytest.mark.parametrize("alpha", [False, True])
def test_brightness_uses_bgr_channel_order(alpha):
    """Pure blue is dark and pure red brighter, so swapped channels change the score."""
    pixel = [255, 0, 0] + ([255] if alpha else [])
    blue = np.full((50, 50, len(pixel)), pixel, dtype=np.uint8)
    # Luminance of pure blue is 29/255; flat images have no sharpness.
    assert technical_score(blue) == pytest.approx(29 / 255, abs=0.002)


def test_sharpness_scale_saturates_at_one_thousand():
    assert scoring.SHARPNESS_MAX == 1000.0
    flat = np.full((1024, 1024), 128, dtype=np.uint8)
    textured = flat.copy()
    textured[::2, ::2] += 4  # Slight texture must score low, not saturate.
    assert technical_score(textured) - technical_score(flat) < 0.2


def test_default_weights_are_forty_forty_twenty():
    assert calculate_total_score(1, 0, 0) == pytest.approx(0.4)
    assert calculate_total_score(0, 1, 0) == pytest.approx(0.4)
    assert calculate_total_score(0, 0, 1) == pytest.approx(0.2)


# --- CLIP and DeepFace calls ------------------------------------------------


class ColourModel:
    """Stands in for CLIP: embeds images by mean colour and text by colour name."""

    WORDS = {"red": [1.0, 0.0, 0.0], "blue": [0.0, 0.0, 1.0]}

    def encode(self, inputs, *, convert_to_tensor, batch_size=32, show_progress_bar=None):
        assert convert_to_tensor
        rows = [
            self.WORDS[item] if isinstance(item, str)
            else (np.asarray(item).reshape(-1, 3).mean(axis=0) / 255).tolist()
            for item in inputs
        ]
        return torch.tensor(rows, dtype=torch.float32)


def test_aesthetic_score_compares_each_image_with_the_prompt():
    images = [Image.new("RGB", (8, 8), c) for c in ("blue", "red", "blue")]
    model = ColourModel()
    scores, embeddings = aesthetic_score_batch(images, model, encode_reference_text(model, "red"))
    assert scores == [0.0, 1.0, 0.0]
    assert [e.tolist() for e in embeddings] == [[0, 0, 1], [1, 0, 0], [0, 0, 1]]


def test_clip_model_name_and_device():
    with mock.patch("photo_curator.scoring.SentenceTransformer") as constructor:
        load_clip_model("mps")
    constructor.assert_called_once_with("clip-ViT-B-32", device="mps")


def test_deepface_is_asked_for_emotion_without_requiring_a_face():
    backend = mock.Mock()
    backend.analyze.return_value = [{"emotion": {"happy": 50.0, "sad": 50.0}}]
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    with (
        mock.patch("photo_curator.scoring.DEEPFACE_AVAILABLE", True),
        mock.patch("photo_curator.scoring.DeepFace", backend),
    ):
        assert emotion_score(image, deepface_enabled=True) == 0.5
    backend.analyze.assert_called_once_with(
        img_path=image, actions=["emotion"], enforce_detection=False
    )


@pytest.mark.parametrize("error", [AttributeError, TypeError])
def test_any_deepface_import_failure_disables_emotion_scoring(tmp_path, monkeypatch, error):
    """Clashing TensorFlow, protobuf, or NumPy versions raise all kinds of errors."""
    (tmp_path / "deepface.py").write_text(f"raise {error.__name__}('version clash')")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(__import__("sys").modules, "deepface", raising=False)
    monkeypatch.setattr("photo_curator.models.DEEPFACE_AVAILABLE", True)
    get_deepface.cache_clear()
    try:
        assert get_deepface() is None
    finally:
        get_deepface.cache_clear()


# --- Selection --------------------------------------------------------------


@pytest.mark.parametrize("threshold", [None, 0.9])
def test_target_count_zero_selects_nothing(threshold):
    images = [ScoredImage(Path("a.jpg"), 0.9, 0.5, 0.5, 0, torch.tensor([1.0, 0.0]))]
    assert filter_near_duplicates(images, threshold, 0) == []
    assert filter_near_duplicates(images, threshold, 0, return_suppressed=True) == ([], set())


@pytest.mark.parametrize("threshold", [None, 0.9])
def test_negative_target_count_is_rejected(threshold):
    with pytest.raises(ValueError, match="target_count"):
        filter_near_duplicates([], threshold, -1)
