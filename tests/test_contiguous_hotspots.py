import json
import subprocess

import geopandas as gpd

from src.config import COASTLINES_FILE
from src.contiguous_hotspots import (
    build_tiles,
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


def test_no_hotspots_are_dropped_when_zoomed_out(tmp_path):
    # Papua New Guinea has the smallest hotspots
    hotspots = gpd.read_file(
        "https://dep-public-prod.s3.us-west-2.amazonaws.com/dep_ls_coastlines/dashboard_stats/0.9.1/contiguous_hotspots.gpkg",
        where="ISO_Ter1 = 'PNG'",
    )
    tiles_file = tmp_path / "hotspots.pmtiles"
    build_tiles(hotspots, tiles_file)

    zoom = "3"
    decoded = subprocess.run(
        ["tippecanoe-decode", "-Z", zoom, "-z", zoom, tiles_file],
        capture_output=True,
        check=True,
    )
    in_tiles = {
        (feature["properties"]["uid"], feature["properties"]["rate_time"])
        for tile in json.loads(decoded.stdout)["features"]
        for layer in tile["features"]
        for feature in layer["features"]
    }
    assert in_tiles == set(zip(hotspots["uid"], hotspots["rate_time"]))
