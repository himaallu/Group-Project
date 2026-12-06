"""Tests for the photo rebuild helpers in src/multimodal/get_photos.py (no download)."""

import io

from PIL import Image

from src.multimodal.get_photos import resize_for_vae, save_like_verite_authors


def test_resize_for_vae_shrinks_to_512_and_multiple_of_8():
    out = resize_for_vae(Image.new("RGB", (1200, 675)))
    assert max(out.size) <= 512 and out.width % 8 == 0 and out.height % 8 == 0
    small = resize_for_vae(Image.new("L", (100, 61)))          # never enlarged
    assert small.size == (96, 56) and small.mode == "RGB"


def test_save_like_verite_authors_halves_large_photos(tmp_path):
    buf = io.BytesIO()
    Image.new("RGBA", (1600, 900)).save(buf, format="PNG")
    save_like_verite_authors(buf.getvalue(), tmp_path / "true_1.jpg")
    img = Image.open(tmp_path / "true_1.jpg")
    assert img.size == (800, 450) and img.mode == "RGB"
