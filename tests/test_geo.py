from geo_rlm.geo import country_of, grid_cell, haversine_km


def test_haversine_paris_london():
    assert abs(haversine_km(48.8566, 2.3522, 51.5074, -0.1278) - 343.5) < 2


def test_haversine_zero():
    assert haversine_km(10.0, 20.0, 10.0, 20.0) == 0.0


def test_haversine_antipodes():
    assert abs(haversine_km(0.0, 0.0, 0.0, 180.0) - 20015.1) < 5


def test_grid_cell_floor():
    assert grid_cell(48.9, -0.1) == "48_-1"


def test_grid_cell_negative_lat():
    assert grid_cell(-33.9, 18.4) == "-34_18"


def test_grid_cell_size():
    assert grid_cell(48.9, 2.3, deg=2.0) == "24_1"


def test_country():
    assert country_of(48.8566, 2.3522) == "FR"
    assert country_of(35.6762, 139.6503) == "JP"
