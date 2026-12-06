import io

import numpy as np
from PIL import Image

from geo_rlm.originals import OriginalFetcher


class FakeMly:
    def __init__(self, img):
        self.img = img
        self.got = []

    def image_detail(self, mid):
        self.got.append(mid)
        return {"thumb_original_url": "u"}

    def download(self, url):
        buf = io.BytesIO()
        self.img.save(buf, "JPEG")
        return buf.getvalue()


def test_fetch_keeps_native_bytes(tmp_path):
    img = Image.fromarray(np.zeros((2100, 4200, 3), dtype=np.uint8))
    f = OriginalFetcher({"lid1": "m1"}, client=FakeMly(img))
    assert f(  "lid1", tmp_path / "lid1.jpg") is True
    assert Image.open(tmp_path / "lid1.jpg").size == (4200, 2100)  # no resize: native resolution


def test_fetch_refuses_unknown_and_non_equirect(tmp_path):
    bad = OriginalFetcher({"lid1": "m1"}, client=FakeMly(Image.new("RGB", (500, 500))))
    assert bad("lid1", tmp_path / "a.jpg") is False and not (tmp_path / "a.jpg").exists()
    assert bad("nope", tmp_path / "b.jpg") is False


def test_fetch_caps_width(tmp_path, monkeypatch):
    # A 96 MP original OOM-killed the env server mid-sweep; cap at FineEnvs' 7680 px.
    import geo_rlm.originals as o
    monkeypatch.setattr(o, "MAX_WIDTH", 3000)
    img = Image.fromarray(np.zeros((2100, 4200, 3), dtype=np.uint8))
    f = OriginalFetcher({"lid1": "m1"}, client=FakeMly(img))
    assert f("lid1", tmp_path / "lid1.jpg") is True
    assert Image.open(tmp_path / "lid1.jpg").size == (3000, 1500)
