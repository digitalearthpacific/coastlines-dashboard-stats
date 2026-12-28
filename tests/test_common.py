import geopandas as gpd
import pytest

from src.common import remove_excluded_areas
from src.config import COASTLINES_FILE


@pytest.fixture(scope="module")
def ratesofchange():
    return gpd.read_file(
        COASTLINES_FILE,
        layer="rates_of_change",
        columns=["certainty"],
        engine="pyogrio",
        use_arrow=True,
    )


def test_only_excluded_areas_are_removed(ratesofchange):
    kept = set(remove_excluded_areas(ratesofchange).certainty)
    assert {"good", "high angular variability"} <= kept
    assert kept.isdisjoint({"inland", "lava", "lagoon"})


def test_removed_certainties_are_known(ratesofchange):
    """Fails if dep-coastlines adds a certainty that isn't listed here.

    If the new one is a reason to exclude an area, add it below. If its points
    should be counted, add it to `remove_excluded_areas`.
    """
    known_reasons = {
        "bad land mask",
        "inland",
        "lagoon",
        "lava",
        "questionable data",
        "shadow",
        "volcano",
    }
    kept = remove_excluded_areas(ratesofchange).certainty
    removed = set(ratesofchange.certainty) - set(kept)
    assert removed <= known_reasons
