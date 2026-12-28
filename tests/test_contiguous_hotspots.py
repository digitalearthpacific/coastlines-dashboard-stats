import geopandas as gpd

from src.config import COASTLINES_FILE
from src.contiguous_hotspots import (
    calculate_contiguous_hotspots,
    intersect_with_grid,
    remove_repeats,
)


def test_hotspots_across_tiles_are_counted_once():
    # Part of Papua New Guinea with a hotspot on the edge of a grid tile
    points = gpd.read_file(
        COASTLINES_FILE,
        layer="rates_of_change",
        bbox=(-355_000, -1_033_000, -335_000, -1_013_000),
    )
    hotspots = calculate_contiguous_hotspots(points, 2.5, 2)
    by_tile = intersect_with_grid(hotspots)
    assert len(by_tile) > len(hotspots)

    output = remove_repeats(by_tile)
    assert sorted(output.index) == sorted(hotspots.index)
