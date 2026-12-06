import pytest

from data.harvest import tile_pixel_to_lonlat, tiles_in_lat_band
from geo_rlm.geo import countries_of


def test_tile_origin_is_northwest_corner_when_y_up():
    # mapbox_vector_tile decodes with y pointing up: (0, extent) is the tile's top-left.
    lon, lat = tile_pixel_to_lonlat(0, 0, 0, 0, 4096, extent=4096)
    assert lon == pytest.approx(-180.0)
    assert lat == pytest.approx(85.0511, abs=1e-3)


def test_tile_center():
    lon, lat = tile_pixel_to_lonlat(1, 1, 1, 0, 4096, extent=4096)
    assert lon == pytest.approx(0.0)
    assert lat == pytest.approx(0.0, abs=1e-9)


def test_paris_tile():
    # z6 tile 32/22 contains Paris (2.35E, 48.86N)
    west, north = tile_pixel_to_lonlat(6, 32, 22, 0, 4096, extent=4096)
    east, south = tile_pixel_to_lonlat(6, 32, 22, 4096, 0, extent=4096)
    assert west < 2.35 < east and south < 48.86 < north


def test_lat_band_drops_polar_rows():
    tiles = tiles_in_lat_band(6, -60, 75)
    lats = [tile_pixel_to_lonlat(6, x, y, 0, 0, extent=4096)[1] for x, y in tiles]
    assert all(lat <= 75.1 for lat in lats)
    assert len(tiles) < 64 * 64


def test_countries_of_batch():
    assert countries_of([(48.8566, 2.3522), (35.6762, 139.6503)]) == ["FR", "JP"]
