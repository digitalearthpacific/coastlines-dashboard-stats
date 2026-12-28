"""Functions to classify and summarise rates of change points."""

import geopandas as gpd
import numpy as np
import pandas as pd

from src.config import CHANGE_THRESHOLD_M_PER_YR


def remove_excluded_areas(ratesofchange: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Remove points in areas where the coastlines are known to be wrong.

    dep-coastlines labels these points with the reason for the area (e.g.
    "inland" or "lava") as their certainty. Any certainty not listed here is
    taken as a reason, so new reasons are removed too.

    Args:
        ratesofchange: Rates of change points with a "certainty" column.

    Returns:
        The points outside excluded areas.

    """
    other_certainties = [
        "good",
        "extreme value (> 200 m)",
        "high angular variability",
        "insufficient observations",
        "lagoon side",
        "unclear side",
    ]
    return ratesofchange.loc[ratesofchange.certainty.isin(other_certainties)]


def make_outliers_nan(row: pd.Series):
    """Recode outlier values to nan.

    Args:
        row: Usually a row of rates of change data for coastlines. Must have
            row.dist_{year} properties and a row.outl_time property. The latter
            is a string of zero or more years, separated by spaces.

    Returns:
        The input with row.dist_{year} set to nan where {year} is coded as an
        outlier.

    """
    for outlier_year in row.outl_time.split(" "):
        if outlier_year != "":
            row[f"dist_{outlier_year}"] = float("nan")
    return row


def categorize_change_magnitude(
    roc, no_change_threshold: int | float = CHANGE_THRESHOLD_M_PER_YR
):
    """Classify rates of change points by how fast the coastline is moving.

    Args:
        roc: Rates of change points, with "certainty", "sig_time" and
            "rate_time" columns.
        no_change_threshold: The rate, in metres per year, at or below which no
            change is assumed to have occurred.

    Returns:
        The class of each point: "high_change" (over 5 metres per year),
        "medium_change" (over 3), "low_change" (over `no_change_threshold`) or
        "non_sig" (slower than that, or not significant).

    """
    sig = _sig_change(roc)
    rules = [
        (sig & (abs(roc.rate_time) > 5), "high_change"),
        (sig & (abs(roc.rate_time) > 3), "medium_change"),
        (sig & (abs(roc.rate_time) > no_change_threshold), "low_change"),
    ]
    conditions, categories = zip(*rules)
    return pd.Series(
        np.select(conditions, categories, default="non_sig"), index=roc.index
    )


def categorize_change_direction(
    roc, no_change_threshold: int | float = CHANGE_THRESHOLD_M_PER_YR
):
    """Classify rates of change points by the direction of change.

    Args:
        roc: Rates of change points, with "certainty", "sig_time" and
            "rate_time" columns.
        no_change_threshold: The rate, in metres per year, at or below which the
            coastline is considered stable, in either direction.

    Returns:
        The class of each point: "retreat", "growth", "retreat_non_sig",
        "growth_non_sig" or "stable". The "non_sig" classes are points that
        moved faster than the threshold, but whose change isn't significant.

    """
    sig = _sig_change(roc)
    neg = roc["rate_time"] < -no_change_threshold
    pos = roc["rate_time"] > no_change_threshold

    rules = [
        (sig & neg, "retreat"),
        (neg, "retreat_non_sig"),
        (sig & pos, "growth"),
        (pos, "growth_non_sig"),
    ]
    conditions, categories = zip(*rules)
    return pd.Series(
        np.select(conditions, categories, default="stable"), index=roc.index
    )


def _sig_change(roc) -> pd.Series:
    """Whether each point has significant change and good certainty."""
    return (roc["certainty"].eq("good")) & (roc["sig_time"] < 0.01)


def _calculate_percent_of_each_value(series: pd.Series):
    """Calculate the percent of points in each class."""
    output = series.value_counts(normalize=True) * 100
    output.index = [f"percent_{col}" for col in output.index]
    return output.round(2)


def _calculate_km_of_each_value(series: pd.Series):
    """Calculate the km of coastline in each class. Points are 30 m apart."""
    roc_interval_m = 30
    km_per_m = 1 / 1000
    roc_interval_km = roc_interval_m * km_per_m

    output = series.value_counts() * roc_interval_km
    output.index = [f"{col}_km" for col in output.index]
    return output.round(2)


def _calculate_cumulative_km_of_each_value(series: pd.Series) -> pd.Series:
    """Calculate the km of coastline at or above each magnitude of change.

    Medium change includes high change, and low change includes both.
    """
    km_of_each = _calculate_km_of_each_value(series)
    # This syntax is needed to fill missings. I tried to index with fill=0 but
    # the join didn't work afterwards and everything looked exactly the same
    km_of_each["medium_change_km"] = km_of_each.get(
        "high_change_km", 0
    ) + km_of_each.get("medium_change_km", 0)

    # medium now includes medium + high, so low includes all three
    km_of_each["low_change_km"] = km_of_each.get("low_change_km", 0) + km_of_each.get(
        "medium_change_km", 0
    )
    return km_of_each.round(2)


def get_change_magnitude_summary(
    roc: gpd.GeoDataFrame,
    no_change_threshold: int | float = CHANGE_THRESHOLD_M_PER_YR,
    summary_type="cumulative_km",
):
    """Summarise the amount of coastline in each magnitude of change class.

    Args:
        roc: Rates of change points, with "certainty", "sig_time" and
            "rate_time" columns.
        no_change_threshold: See :py:func:`categorize_change_magnitude`.
        summary_type: "km" for the length in each class, "cumulative_km" to also
            count faster change in the slower classes, or anything else for the
            percent of points in each class.

    Returns:
        A value for each class, named e.g. "high_change_km" or
        "percent_high_change".

    """
    match summary_type:
        case "km":
            summariser = _calculate_km_of_each_value
        case "cumulative_km":
            summariser = _calculate_cumulative_km_of_each_value
        case _:
            summariser = _calculate_percent_of_each_value
    return summariser(categorize_change_magnitude(roc, no_change_threshold))


def get_change_type_summary(
    roc: gpd.GeoDataFrame,
    no_change_threshold: int | float = CHANGE_THRESHOLD_M_PER_YR,
    summary_type="km",
):
    """Summarise the amount of coastline in each direction of change class.

    Args:
        roc: Rates of change points, with "certainty", "sig_time" and
            "rate_time" columns.
        no_change_threshold: See :py:func:`categorize_change_direction`.
        summary_type: "percent" for the percent of points in each class, or
            anything else for the length in km.

    Returns:
        A value for each class that has points, named e.g. "retreat_km" or
        "percent_retreat".

    """
    summariser = (
        _calculate_percent_of_each_value
        if summary_type == "percent"
        else _calculate_km_of_each_value
    )
    return summariser(categorize_change_direction(roc, no_change_threshold))
