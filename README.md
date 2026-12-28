# Digital Earth Pacific Coastlines Dashboard Stats

Makes the statistics for the coastal change
[dashboard](https://dashboards.digitalearthpacific.org) from the
[Digital Earth Pacific coastlines](https://github.com/digitalearthpacific/dep-coastlines):

- Hotspots: areas of significant growth or retreat, with the people, buildings and
  mangroves in each.
- Country totals: hotspot numbers for each country, and the length of coastline growing,
  retreating or stable.

Files are saved in `data/output/<version>/`, where the version is that of the coastlines.
Some are also uploaded to
`s3://dep-public-prod/dep_ls_coastlines/dashboard_stats/<version>/`.

| File | Uploaded |
|---|---|
| `contiguous_hotspots.pmtiles` | Yes |
| `contiguous_hotspots.gpkg` | Yes |
| `contiguous_hotspots.geojson` | No |
| `country_summaries.geojson` | Yes |
| `country_summaries.csv` | No |

## Running

> [!WARNING]
> This uploads straight to the public production bucket, replacing that version's files.

The stats run on the production [Argo](https://argo.prod.digitalearthpacific.io) cluster:

```bash
argo submit -n argo .argo/stats.yaml -p image-tag=<tag>
```

GitHub builds the image for every push to `main` (tagged with the short commit hash) and
every git tag. The image's `src/config.py` sets the version of the stats.

### On your own machine

You need [uv](https://docs.astral.sh/uv/), [tippecanoe](https://github.com/felt/tippecanoe)
and AWS credentials that can write to `dep-public-prod`.

```bash
uv sync
uv run make
```

- The first run downloads about 3 GB into `data/`. If a download is interrupted, delete
  the partial file before rerunning, or it will be used as if complete.
- `make` doesn't notice changes to `src/config.py` or the source data, or a run that failed
  partway. To remake the hotspots, run `uv run python src/contiguous_hotspots.py`, then
  `uv run make`.

`uv run pytest` runs the tests. They need network access and the same downloads, but no
AWS credentials.

## Updating

### For a new coastlines version

Do this for every version, including patches.

1. Check that `dep_ls_coastlines_<version>.gpkg` is published in `dep-public-data`.
2. Set `__version__` in `src/config.py` to the coastlines version, and merge to `main`.
3. Tag that commit with the version, e.g. `0.9.1`, push the tag, and wait for GitHub to
   build the image.
4. Submit the workflow above with that tag.
5. Check that the three uploaded files are on S3, and compare `country_summaries.geojson`
   with the last version's.

Then update the tileserver and dashboard, following the
[release guide](https://github.com/digitalearthpacific/internal-documentation/blob/main/products/coastlines.md)
(private). Don't rerun a version they already use; release a coastlines patch version
instead.

### For newer source data

Make the change below, then follow [the steps above](#for-a-new-coastlines-version) for the
next coastlines version.

| Data | Now | What to change | What the code needs |
|---|---|---|---|
| Buildings, from [dep-buildings](https://github.com/digitalearthpacific/dep-buildings) | `2026-12-16.0` | File name in `buildings_file`, `src/config.py` | One row per building, in the first layer |
| Population, from [dep-population](https://github.com/digitalearthpacific/dep-population) | `0-2-0` | Version (twice) in `POPULATION_GRIDS`, `src/config.py` | A `pop_per_sqkm` asset in people per square kilometre, not per pixel |
| [Mangroves](https://stac.digitalearthpacific.org/collections/dep_s2_mangroves) | 2024 | `datetime` in `mangroves_area`, `src/contiguous_hotspots.py` | A single year covering every tile (missing tiles count as no mangroves), with 1 and 2 as the mangrove classes |
| [Country boundaries](https://dep-public-staging.s3.us-west-2.amazonaws.com/aoi/country_boundary_eez.gpkg) | No version | `eez_file`, `src/config.py`. Delete the old file from `data/`. | `ISO_Ter1` codes that match `eez_territory` in the coastlines |

## Reading the numbers

- There are three overlapping sets of hotspots, so don't add them together. `rate_time`
  is a label, not a measured rate: ±2.5, ±4 and ±6 mean at least 2, 3 and 5 metres per
  year. Negative is retreat.
- Country totals of people, buildings and mangroves use the 2 metre set only.
- Coastline lengths use all points, not just hotspots. `medium_change_km` includes high
  change, and `low_change_km` includes both.
- Areas where the coastlines are known to be wrong are left out. `remove_excluded_areas` in
  `src/common.py` lists the certainties to keep, so add any new one that should be counted.
