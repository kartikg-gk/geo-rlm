import numpy as np
from PIL import Image

from geo_rlm.views import FOV_MAX, FOV_MIN, clamp_fov, perspective, pin_map, wrap_deg


def half_pano():
    """2:1 panorama: left half (yaw -180..0) red, right half (yaw 0..180) blue."""
    a = np.zeros((256, 512, 3), dtype=np.uint8)
    a[:, :256] = (255, 0, 0)
    a[:, 256:] = (0, 0, 255)
    return Image.fromarray(a)


def dominant(img):
    a = np.asarray(img).reshape(-1, 3).mean(axis=0)
    return "red" if a[0] > a[2] else "blue"


def test_output_size():
    assert perspective(half_pano(), 0.0).size == (448, 448)
    assert perspective(half_pano(), 0.0, px=224).size == (224, 224)


def test_yaw_direction():
    assert dominant(perspective(half_pano(), 90.0)) == "blue"
    assert dominant(perspective(half_pano(), -90.0)) == "red"


def test_yaw_wraps():
    a = np.asarray(perspective(half_pano(), 270.0))
    b = np.asarray(perspective(half_pano(), -90.0))
    assert np.abs(a.astype(int) - b.astype(int)).mean() < 1


def test_fov_clamped():
    assert clamp_fov(1.0) == FOV_MIN == 10.0
    assert clamp_fov(500.0) == FOV_MAX == 120.0


def test_wrap_deg():
    assert wrap_deg(190.0) == -170.0
    assert wrap_deg(-180.0) == -180.0
    assert wrap_deg(360.0) == 0.0


def test_pin_map():
    img = pin_map(48.86, 2.35)
    assert isinstance(img, Image.Image) and img.size == (448, 448)
    # not blank: borders and the pin marker are drawn
    assert np.asarray(img.convert("L")).std() > 5
