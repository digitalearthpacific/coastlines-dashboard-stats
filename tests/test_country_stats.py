import pytest

from src.config import EEZ
from src.country_stats import country_bboxes, lon_lat_bbox


@pytest.mark.parametrize(
    "country, crosses_180", [("FJI", True), ("KIR", True), ("TON", False)]
)
def test_bbox_order(country, crosses_180):
    west, south, east, north = lon_lat_bbox(EEZ.loc[EEZ.ISO_Ter1 == country])
    assert (west > east) == crosses_180
    assert south < north

    # A box around the whole world would pass the checks above for Tonga
    assert (east - west) % 360 < 60


def test_country_without_hotspots_uses_eez():
    tonga = EEZ.loc[EEZ.ISO_Ter1 == "TON"]
    hotspots = tonga.assign(geometry=tonga.buffer(-100_000))

    bboxes = country_bboxes(hotspots, EEZ)
    assert set(bboxes.index) == set(EEZ.ISO_Ter1)
    assert bboxes["TON"] == lon_lat_bbox(hotspots)
    assert bboxes["NIU"] == lon_lat_bbox(EEZ.loc[EEZ.ISO_Ter1 == "NIU"])
