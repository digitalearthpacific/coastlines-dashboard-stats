"""Calculate country-level statistics.

Needs the output of contiguous_hotspots.py. Running this script uploads the
results to S3.
"""

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
from pyproj import Transformer
from s3fs import S3FileSystem

from src.common import (
    get_change_magnitude_summary,
    get_change_type_summary,
    remove_excluded_areas,
)
from src.config import COASTLINES_FILE, EEZ, OUTPUT_DIR, S3_PATH


def country_level_stats(
    coastlines_file: Path = COASTLINES_FILE, eez: gpd.GeoDataFrame = EEZ
):
    """Derive country level statistics.

    Population, buildings, and mangrove area are calculated by summing across
    values within all contiguous hotspots within the country. Lengths of
    coastline are calculated across all rates of change points outside excluded
    areas, not just those in hotspots.

    Writes country_summaries.csv and country_summaries.geojson to the output
    folder, and uploads the geojson to S3.

    Args:
        coastlines_file: The path to the coastlines data.
        eez: The marine area of each country, used for the bounding boxes of
            countries without hotspots.
    """
    # Sum population, buildings, and mangrove area in all contiguous hotspots
    # in the entire country
    hotspots = gpd.read_file(OUTPUT_DIR / "contiguous_hotspots.gpkg")
    # Only select 2 and above hotspots; they contain all the areas.
    hotspots = hotspots[abs(hotspots.rate_time) == 2.5]

    hotspot_stats = (
        hotspots.groupby("ISO_Ter1")[
            ["total_population", "building_counts", "mangrove_area_ha"]
        ]
        .sum()
        .round(2)
    )

    # Summarise km of different roc categories
    ratesofchange = gpd.read_file(
        coastlines_file, layer="rates_of_change", engine="pyogrio", use_arrow=True
    ).rename(dict(eez_territory="ISO_Ter1"), axis=1)

    # Use all points outside excluded areas, including uncertain ones and those
    # without significant change. We do _not_ filter by the amount of change
    ratesofchange = remove_excluded_areas(ratesofchange)
    roc_stats = summarise_roc(ratesofchange.groupby("ISO_Ter1"))

    output = (
        # Do right join to add roc stats for countries without hotspots
        hotspot_stats.join(roc_stats, how="right")
        # NaN may exist from right join above
        .fillna(0)
        .join(country_bboxes(hotspots, eez))
        .reset_index(names="id")
    )
    output.to_csv(OUTPUT_DIR / "country_summaries.csv", index=False)
    _write_geojson(output, OUTPUT_DIR / "country_summaries.geojson")


def country_bboxes(hotspots: gpd.GeoDataFrame, eez: gpd.GeoDataFrame) -> pd.Series:
    """Get a bounding box for each country, for the dashboard to zoom to.

    Args:
        hotspots: Hotspots in EPSG:3832, with an "ISO_Ter1" column.
        eez: The marine area of each country, in the same form.

    Returns:
        The box around each country's hotspots, or around its marine area if it
        has none. Named "bbox" and indexed by country.
    """
    without_hotspots = eez.loc[~eez.ISO_Ter1.isin(hotspots.ISO_Ter1)]
    areas = pd.concat(
        [hotspots[["ISO_Ter1", "geometry"]], without_hotspots[["ISO_Ter1", "geometry"]]]
    )
    return (
        areas.groupby("ISO_Ter1")
        .apply(lon_lat_bbox, include_groups=False)
        .rename("bbox")
    )


def lon_lat_bbox(gdf: gpd.GeoDataFrame) -> list[float]:
    """Get the bounding box of a GeoDataFrame in longitude and latitude.

    Args:
        gdf: A GeoDataFrame in EPSG:3832. This is centred on the Pacific, so
            shapes on both sides of 180 degrees are next to each other.

    Returns:
        West, south, east and north. As is standard for GeoJSON, west is greater
        than east if the box crosses 180 degrees.
    """
    west, south, east, north = gdf.total_bounds
    to_lon_lat = Transformer.from_crs(gdf.crs, 4326, always_xy=True)
    return [
        *to_lon_lat.transform(west, south),
        *to_lon_lat.transform(east, north),
    ]


def _write_geojson(df: pd.DataFrame, output_path: Path) -> None:
    """Write country-level summaries to geojson.

    Format is as requested by front end developers.

    Args:
        df: Country-level stats, from :py:func:`country_level_stats`.
        output_path: Where to write the output. Output is also copied to S3.
    """

    features = []
    for _, row in df.iterrows():
        feature = {
            "type": "Feature",
            "bbox": row["bbox"],
            "geometry": {"type": "Point", "coordinates": None},
            "properties": {
                "id": row["id"],
                "shoreline_change_direction": {
                    "retreat_km": row["retreat_km"],
                    "retreat_non_sig_km": row["retreat_non_sig_km"],
                    "growth_km": row["growth_km"],
                    "growth_non_sig_km": row["growth_non_sig_km"],
                    "stable_km": row["stable_km"],
                },
                "shoreline_change_magnitude": {
                    "high_change_km": row["high_change_km"],
                    "medium_change_km": row["medium_change_km"],
                    "low_change_km": row["low_change_km"],
                },
                "population_in_hotspots": row["total_population"],
                "number_of_buildings_in_hotspots": row["building_counts"],
                "mangrove_area_ha_in_hotspots": row["mangrove_area_ha"],
            },
        }
        features.append(feature)

    geojson_obj = {"type": "FeatureCollection", "features": features}

    with open(output_path, "w") as f:
        json.dump(geojson_obj, f, indent=2)

    s3 = S3FileSystem()
    s3.put(output_path, S3_PATH)


def summarise_roc(roc: pd.api.typing.DataFrameGroupBy) -> pd.DataFrame:
    """Create summaries for each group of rates of change points.

    Args:
        roc: A grouped rates of change dataframe.

    Returns:
        A dataframe with a row for each group and the following columns:

        - {growth|retreat|stable|growth_non_sig|retreat_non_sig}_km: The
          kilometers of coastline in each direction of change.
        - {high_change|medium_change|low_change|non_sig}_km: The kilometers of
          coastline in each magnitude of change. Medium includes high, and low
          includes both.
    """

    change_type_summary = roc.apply(
        get_change_type_summary, include_groups=False, summary_type="km"
    ).unstack(fill_value=0)
    change_magnitude_summary = roc.apply(
        get_change_magnitude_summary, include_groups=False, summary_type="cumulative_km"
    ).unstack(fill_value=0)

    return change_type_summary.join(change_magnitude_summary)


if __name__ == "__main__":
    country_level_stats()
