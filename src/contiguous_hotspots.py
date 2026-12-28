"""Derive contiguous hotspots and calculate statistics for each one.

Running this script uploads the results to S3.
"""

from functools import cache
import os
from pathlib import Path

from antimeridian import fix_multi_polygon, fix_polygon
from dep_tools.grids import grid
from dep_tools.utils import search_across_180
from exactextract import exact_extract
import geohash as gh
import geopandas as gpd
import numpy as np
import odc.stac
import pandas as pd
from pystac import Item
import pystac_client
from pystac_client.stac_api_io import StacApiIO
from s3fs import S3FileSystem
from shapely import voronoi_polygons
from shapely.geometry import MultiPoint
from tqdm import tqdm
import xarray as xr

tqdm.pandas()  # turn tqdm on for pandas ops
# The mangroves and population are public, so read them without AWS credentials.
# Looking for credentials is very slow on a machine that has none.
odc.stac.configure_rio(
    cloud_defaults=True, aws={"aws_unsigned": True, "region_name": "us-west-2"}
)

from src.config import (
    BUILDINGS,
    CHANGE_THRESHOLD_M_PER_YR,
    COASTLINES_FILE,
    EEZ,
    EQUAL_AREA_CRS,
    OUTPUT_DIR,
    POPULATION_GRIDS,
    S3_PATH,
)


def main(
    coastlines_file: Path = COASTLINES_FILE, hotspots_layer: str = "hotspots_zoom_3"
):
    """Make the hotspots, with the people, buildings and mangroves in each.

    Writes contiguous_hotspots.gpkg, .geojson and .pmtiles to the output folder,
    and uploads the GeoPackage and PMTiles to S3.

    Args:
        coastlines_file: The path to the coastlines GeoPackage.
        hotspots_layer: The layer of points to make hotspots from. The dashboard
            stats use "rates_of_change", not the default.
    """
    # Each set is labelled with a rate a little above its lower threshold
    hotspots = gpd.read_file(
        coastlines_file, layer=hotspots_layer, engine="pyogrio", use_arrow=True
    )

    low_hotspots = calculate_contiguous_hotspots(
        hotspots, 2.5, CHANGE_THRESHOLD_M_PER_YR
    )
    med_hotspots = calculate_contiguous_hotspots(hotspots, 4, 3)
    high_hotspots = calculate_contiguous_hotspots(hotspots, 6, 5)
    contiguous_hotspots = pd.concat(
        [low_hotspots, med_hotspots, high_hotspots], ignore_index=True
    )
    # At issue is how to deal with hotspots which cross grid boundaries.
    # A few approaches:
    # 1. Calculate twice and only take one value
    # 2. Only take the id of the grid cell with contains more of the hotspot (and
    #    assume when searching it will pull data for the neighboring cell)
    # 3. Split on the boundary and fix in rollup
    #
    # Going with approach #1 for now since it's the easiest to code (I think)
    uids = (
        # collapsing to centroid here
        contiguous_hotspots.geometry.centroid.to_crs("EPSG:4326")
        .apply(lambda x: gh.encode(x.y, x.x, precision=11))
        .rename("uid")
    )

    contiguous_hotspots["uid"] = uids
    contiguous_hotspots["building_counts"] = count_buildings(contiguous_hotspots)
    contiguous_hotspots = intersect_with_grid(contiguous_hotspots)

    # Get total mangrove area for each contiguous hotspot
    mangrove_area_ha = (
        contiguous_hotspots.groupby(["column", "row"], group_keys=False)
        .progress_apply(mangroves_area, cols_to_keep=["uid"])
        .rename(columns=dict(sum="mangrove_area_ha"))
    )
    mangrove_area_ha = mangrove_area_ha.groupby("uid").first()
    contiguous_hotspots = contiguous_hotspots.join(mangrove_area_ha, on="uid")

    # Get total population for each contiguous hotspot
    # Process by each column-row, to conserve loading time
    total_pop = (
        contiguous_hotspots.groupby(["column", "row"], group_keys=False)
        .progress_apply(total_population)
        .rename(columns=dict(sum="total_population"))
    )
    # Duplicate indices here, but data are the same
    total_pop = total_pop.groupby("uid").first()
    contiguous_hotspots = contiguous_hotspots.join(total_pop, on="uid")

    contiguous_hotspots = remove_repeats(contiguous_hotspots)

    # Calculate area of each hotspot
    ha_per_sqm = 1 / 10_000
    equal_area_contiguous_hotspots = contiguous_hotspots.to_crs(EQUAL_AREA_CRS)
    contiguous_hotspots["area_ha"] = equal_area_contiguous_hotspots.area * ha_per_sqm

    # Add country code
    contiguous_hotspots = contiguous_hotspots.sjoin(EEZ[["geometry", "ISO_Ter1"]])

    # clean up columns
    contiguous_hotspots = contiguous_hotspots.drop(
        columns=["index_right", "column", "row"]
    )

    contiguous_hotspots_geopackage = OUTPUT_DIR / "contiguous_hotspots.gpkg"
    contiguous_hotspots.to_file(contiguous_hotspots_geopackage)

    contiguous_hotspots_pmtiles = OUTPUT_DIR / "contiguous_hotspots.pmtiles"
    build_tiles(contiguous_hotspots, contiguous_hotspots_pmtiles)

    s3 = S3FileSystem()
    s3.put(contiguous_hotspots_geopackage, S3_PATH)
    s3.put(contiguous_hotspots_pmtiles, S3_PATH)


def intersect_with_grid(non_point_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Intersect a GeoDataFrame with the DEP grid, adding "column" & "row" attributes.

    Args:
        non_point_gdf: A non-point GeoDataFrame.

    Returns:
        The input with columns "column" & "row" added, indicating which tile
        of the DEP grid the corresponding shape falls into. A shape that falls
        into multiple tiles is repeated, whole, for each tile.

    """
    grid_gdf = gpd.GeoDataFrame(
        grid(
            intersect_with=gpd.GeoDataFrame(non_point_gdf.reset_index()[["geometry"]]),
            return_type="GeoDataFrame",
        )
    ).drop_duplicates()

    return gpd.GeoDataFrame(
        non_point_gdf.sjoin(
            gpd.GeoDataFrame(
                grid_gdf.reset_index().rename(
                    columns=dict(level_0="column", level_1="row")
                )
            )
        ).drop("index_right", axis=1)
    )


def remove_repeats(hotspots: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Keep one row for each hotspot, so each is only counted once.

    Args:
        hotspots: Output of :py:func:`intersect_with_grid`, which repeats a
            hotspot, with the same index, for each grid tile it touches.

    Returns:
        The first row for each index value.
    """
    return hotspots.loc[~hotspots.index.duplicated()]


def calculate_contiguous_hotspots(
    hotspots: gpd.GeoDataFrame,
    rate_time: float,
    lower_change_threshold: float = CHANGE_THRESHOLD_M_PER_YR,
    upper_change_threshold: float = 1000,
) -> gpd.GeoDataFrame:
    """Join nearby points into separate areas of growth and retreat.

    Only points with good certainty, significant change, and a rate of change
    between the thresholds are used. The areas cover everywhere within 500 m of
    those points. Where growth and retreat overlap, the area is split according
    to which kind of point is closest.

    Args:
        hotspots: Hotspots or rates of change points, with "rate_time",
            "sig_time" and "certainty" columns.
        rate_time: The value to label the output with. It is made negative for
            retreat. It isn't used to select points.
        lower_change_threshold: Points with a slower rate than this, in metres
            per year in either direction, are removed.
        upper_change_threshold: Points with this rate or faster are removed.

    Returns:
        A polygon for each area, with a "rate_time" column.
    """
    # Only keep hotspots with significant change and good certainty
    # and change above threshold values
    good_hotspots = hotspots[
        (hotspots.sig_time < 0.01)
        & (hotspots.certainty == "good")
        & (abs(hotspots.rate_time) >= lower_change_threshold)
        & (abs(hotspots.rate_time) < upper_change_threshold)
    ][["geometry", "rate_time"]].copy()

    #    radius = hotspots.radius_m.iloc[0]
    radius = 500
    # Buffer each point by the radius
    buffered_hotspots = good_hotspots.copy()
    buffered_hotspots["geometry"] = buffered_hotspots.geometry.buffer(
        radius,
    )

    # Prep to remove overlapping retreat & growth polygons by
    # creating voronoi polygons across all non-zero points and
    # splitting them into retreat and growth geometries.
    # With current code, threshold implies these are non-zero
    voronoi_nonzero_hotspots = good_hotspots[good_hotspots.rate_time != 0].copy()
    voronoi_nonzero_hotspots["geometry"] = voronoi_polygons(
        # fun fact: MultiPoint preserves order but .union_all() does not
        # https://github.com/shapely/shapely/issues/703
        MultiPoint(voronoi_nonzero_hotspots.geometry),
        ordered=True,
    ).geoms

    closer_to_growth = voronoi_nonzero_hotspots[
        voronoi_nonzero_hotspots.rate_time > 0
    ].geometry.union_all()

    closer_to_retreat = voronoi_nonzero_hotspots[
        voronoi_nonzero_hotspots.rate_time < 0
    ].geometry.union_all()

    # Select those which showed coastal retreat. Union and split into
    # non-touching polygons. Then clip by the appropriate voronoi polygon
    # sets.
    retreated_hotspots = buffered_hotspots[buffered_hotspots.rate_time < 0]
    contiguous_retreated_hotspots = (
        gpd.GeoDataFrame(
            geometry=[retreated_hotspots.geometry.union_all()],
            crs=hotspots.crs,
        )
        .explode(ignore_index=True)
        .clip(closer_to_retreat)
        .assign(rate_time=-rate_time)
    )

    # Do the same for those which showed coastal growth
    grown_hotspots = buffered_hotspots[buffered_hotspots.rate_time > 0]
    contiguous_grown_hotspots = (
        gpd.GeoDataFrame(
            geometry=[grown_hotspots.geometry.union_all()],
            crs=hotspots.crs,
        )
        .explode(ignore_index=True)
        .clip(closer_to_growth)
        .assign(rate_time=rate_time)
    )

    # combine and return
    return gpd.GeoDataFrame(
        pd.concat(
            [contiguous_retreated_hotspots, contiguous_grown_hotspots],
            ignore_index=True,
        )
    )


def count_buildings(
    gdf: gpd.GeoDataFrame, buildings: gpd.GeoDataFrame = BUILDINGS
) -> pd.Series:
    """Count the number of "buildings" in each shape of a GeoDataFrame.

    Args:
        gdf: A polygon GeoDataFrame.
        buildings: A GeoDataFrame where rows represent buildings, in any
            projection.

    Returns:
        A series indexed the same as `gdf`, with the value representing
        the count of building features in the corresponding polygon.
    """
    return (
        gdf.sjoin(buildings.to_crs(gdf.crs))
        .index.value_counts()
        .reindex(gdf.index, fill_value=0)
    )


def mangroves_area(gdf: gpd.GeoDataFrame, cols_to_keep: list[str] = ["uid"]):
    """Calculate the area of mangroves in each shape of a GeoDataFrame.

    Areas are calculated using the DE Pacific Mangroves product for 2024. Areas
    with codes 1 & 2 (open & closed mangroves) are considered mangroves. As such,
    area estimates may be less than Global Mangrove Watch.

    Args:
        gdf: A polygon/multipolygon GeoDataFrame.
        cols_to_keep: Columns of `gdf` to include in the output.

    Returns:
        A dataframe indexed the same as `gdf`, with the area in hectares in the
        "sum" column, plus `cols_to_keep`.
    """
    client = pystac_client.Client.open("https://stac.digitalearthpacific.org")
    items = search_across_180(
        gdf, client, collections=["dep_s2_mangroves"], datetime="2024"
    )
    if len(items) == 0:
        output = pd.DataFrame(np.zeros((len(gdf), 1)), columns=["sum"])
        output.index = gdf.index
        for col in cols_to_keep:
            output[col] = gdf[col]
    else:
        dep_s2_mangrove_codes = [1, 2]
        mangroves = (
            odc.stac.load(
                items, crs=EQUAL_AREA_CRS, geopolygon=gdf.to_crs(EQUAL_AREA_CRS)
            )
            .squeeze(drop=True)
            .isin(dep_s2_mangrove_codes)
        )
        ha_per_sqm = 1 / 10_000
        cell_area_sqm = abs(np.prod(mangroves.odc.geobox.resolution.xy)).item()
        cell_area_ha = cell_area_sqm * ha_per_sqm
        mangroves_area_ha = mangroves * cell_area_ha
        output = exact_extract(
            mangroves_area_ha,
            gdf.to_crs(mangroves.odc.crs),
            ["sum"],
            output="pandas",
            include_cols=cols_to_keep,
        )
        # exact_extract doesn't preserve index
        output.index = gdf.index
    return output


def total_population(gdf: gpd.GeoDataFrame, cols_to_keep: list[str] = ["uid"]):
    """Calculate the number of people in each shape of a GeoDataFrame.

    Args:
        gdf: A polygon/multipolygon GeoDataFrame.
        cols_to_keep: Columns of `gdf` to include in the output.

    Returns:
        A dataframe indexed the same as `gdf`, with the number of people in the
        "sum" column, plus `cols_to_keep`.
    """
    items = population_items(gdf)
    if len(items) == 0:
        output = pd.DataFrame(np.zeros((len(gdf), 1)), columns=["sum"])
        output.index = gdf.index
        for col in cols_to_keep:
            output[col] = gdf[col]

    else:
        pop_per_sqkm = (
            odc.stac.load(
                items, crs=EQUAL_AREA_CRS, geopolygon=gdf.to_crs(EQUAL_AREA_CRS)
            )
            .max(dim="time")
            .squeeze(drop=True)
            .pop_per_sqkm
        )
        sqkm_per_sqm = 1 / 1_000_000
        cell_area_sqm = abs(np.prod(pop_per_sqkm.odc.geobox.resolution.xy)).item()
        cell_area_sqkm = cell_area_sqm * sqkm_per_sqm
        area_sqkm = xr.ones_like(pop_per_sqkm) * cell_area_sqkm
        pop_count = pop_per_sqkm * area_sqkm
        output = exact_extract(
            pop_count,
            gdf.to_crs(pop_count.odc.crs),
            ["sum"],
            output="pandas",
            include_cols=cols_to_keep,
        )
        # exact_extract doesn't preserve index
        output.index = gdf.index
    return output


def population_items(
    gdf: gpd.GeoDataFrame, grids: gpd.GeoDataFrame = POPULATION_GRIDS
) -> list[Item]:
    """Get the STAC items of the population grids that overlap a GeoDataFrame.

    Args:
        gdf: Any GeoDataFrame.
        grids: The footprints of the population grids, with a "links" column.

    Returns:
        The STAC item for each overlapping grid.
    """
    overlapping = grids.loc[grids.intersects(gdf.to_crs(grids.crs).union_all())]
    return [
        _read_item(link["href"])
        for links in overlapping["links"]
        for link in links
        if link["rel"] == "self"
    ]


@cache
def _read_item(href: str, stac_io: StacApiIO = StacApiIO()) -> Item:
    """Read a STAC item, once only, as neighbouring tiles often share a grid.

    The default `stac_io` retries failed requests, and reuses its connection.
    """
    return Item.from_file(href, stac_io=stac_io)


def build_tiles(stats: gpd.GeoDataFrame, output_file: Path) -> None:
    """Use tippecanoe to build pmtiles (and geojson) for the output stats.

    Input geometry is fixed using :py:func:`antimeridian.fix_polygon` before
    assembling tiles.

    Args:
        stats: Any polygon GeoDataFrame.
        output_file: The path of the pmtiles file. The geojson is written next to
            it with the same name.
    """
    stats = stats.copy().to_crs(4326)
    stats["geometry"] = stats.geometry.apply(
        lambda geom: (
            fix_polygon(geom)
            if geom.geom_type == "Polygon"
            else fix_multi_polygon(geom)
        )
    )
    output_geojson_path = output_file.parent / f"{output_file.stem}.geojson"
    output_pmtile_path = output_file.parent / f"{output_file.stem}.pmtiles"
    stats.to_file(output_geojson_path)
    os.system(f"tippecanoe {output_geojson_path} -pi -z13 -f -o {output_pmtile_path}")


if __name__ == "__main__":
    main(hotspots_layer="rates_of_change")
