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
than to count as change in the country totals. Slower coastline is "stable". The
hotspots use the same rate, but it is set separately in `contiguous_hotspots.main`."""

COASTLINES_FILE = Path(f"data/dep_ls_coastlines_{__version__}.gpkg")
if not COASTLINES_FILE.exists():
    remote_coastlines_file = f"https://s3.us-west-2.amazonaws.com/dep-public-data/dep_ls_coastlines/{COASTLINES_FILE.name}"
    urllib.request.urlretrieve(remote_coastlines_file, COASTLINES_FILE)

eez_file = Path("data/country_boundary_eez.gpkg")
if not eez_file.exists():
    remote_eez_file = (
        f"https://dep-public-staging.s3.us-west-2.amazonaws.com/aoi/{eez_file.name}"
    )
    urllib.request.urlretrieve(remote_eez_file, eez_file)
EEZ = gpd.read_file(eez_file, layer="EEZ_IncludingLandMasses").to_crs(3832)

buildings_file = Path("data/dep_overture_buildings_2026-12-16.0.gpkg")
if not buildings_file.exists():
    remote_buildings_file = f"https://dep-public-prod.s3.us-west-2.amazonaws.com/dep_overture_buildings/{buildings_file.name}"
    urllib.request.urlretrieve(remote_buildings_file, buildings_file)
BUILDINGS = gpd.read_file(buildings_file)

# The footprint of each population grid, with links to its STAC item. The grids
# aren't in the DEP STAC API.
POPULATION_GRIDS = gpd.read_parquet(
    "s3://dep-public-prod/dep_pdhhdx_population/0-2-0/dep_pdhhdx_population_0-2-0.parquet",
    storage_options={"anon": True},
).to_crs(3832)
