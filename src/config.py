"""Settings and source data shared by the scripts.

Importing this module creates the output folder, downloads the coastlines,
country boundaries and buildings into data/ if they aren't there already, and
loads all the source data except the coastlines and mangroves.
"""

import os
from pathlib import Path
import urllib.request

import geopandas as gpd

# The coastlines version the stats are made from. The stats use the same version.
__version__ = "0.9.1"

EQUAL_AREA_CRS = 8859
OUTPUT_DIR = Path("data/output") / __version__
os.makedirs(OUTPUT_DIR, exist_ok=True)
S3_PATH = f"dep-public-prod/dep_ls_coastlines/dashboard_stats/{__version__}"

CHANGE_THRESHOLD_M_PER_YR = 2
"""The rate of change, in metres per year, that growth or retreat must be faster
than to count as change in the country totals, and the slowest rate used for
hotspots. Slower coastline is "stable"."""


def _download(url: str) -> Path:
    """Download a file into data/, unless it is already there.

    Args:
        url: The address of the file.

    Returns:
        The path of the local copy, which has the same name.
    """
    path = Path("data") / url.rsplit("/", 1)[-1]
    if not path.exists():
        # Only use the real name once complete, so a partial file is never used
        partial_path = path.with_name(f"{path.name}.part")
        urllib.request.urlretrieve(url, partial_path)
        partial_path.replace(path)
    return path


COASTLINES_FILE = _download(
    f"https://s3.us-west-2.amazonaws.com/dep-public-data/dep_ls_coastlines/dep_ls_coastlines_{__version__}.gpkg"
)

eez_file = _download(
    "https://dep-public-staging.s3.us-west-2.amazonaws.com/aoi/country_boundary_eez.gpkg"
)
EEZ = gpd.read_file(eez_file, layer="EEZ_IncludingLandMasses").to_crs(3832)

buildings_file = _download(
    "https://dep-public-prod.s3.us-west-2.amazonaws.com/dep_overture_buildings/dep_overture_buildings_2026-12-16.0.gpkg"
)
# Buildings are only counted, so just load their shapes
BUILDINGS = gpd.read_file(buildings_file, columns=[], use_arrow=True)

population_version = "0-2-0"
# The footprint of each population grid, with links to its STAC item. The grids
# aren't in the DEP STAC API.
POPULATION_GRIDS = gpd.read_parquet(
    f"s3://dep-public-prod/dep_pdhhdx_population/{population_version}/dep_pdhhdx_population_{population_version}.parquet",
    storage_options={"anon": True},
).to_crs(3832)
