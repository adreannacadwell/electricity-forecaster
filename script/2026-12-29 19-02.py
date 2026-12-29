
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm


# ==================================================
# Configuration
# ==================================================

RAW_DIR = Path("dataset/nyiso_data")

OUTPUT_DIR = RAW_DIR / "processed_30min"

TIMEZONE = "America/New_York"

MAX_GAP_MINUTES = 7.5

MIN_COVERAGE = 0.95

INTERVAL_MINUTES = 30

REQUIRED_COLUMNS = [
    "Time Stamp",
    "Time Zone",
    "Name",
    "PTID",
    "Load",
]


# ==================================================
# Timestamp parsing
# ==================================================

def parse_timestamps(series):

    values = series.astype("string").str.strip()

    timestamps = pd.to_datetime(
        values,
        format="%m/%d/%Y %H:%M:%S",
        errors="coerce",
    )

    missing = timestamps.isna()

    if missing.any():

        timestamps.loc[missing] = pd.to_datetime(
            values.loc[missing],
            format="%m/%d/%Y %H:%M",
            errors="coerce",
        )

    if timestamps.isna().any():

        examples = values[timestamps.isna()].head().tolist()

        raise ValueError(
            f"Invalid timestamps: {examples}"
        )

    return timestamps


# ==================================================
# Time-weighted 30-minute aggregation
# ==================================================

def aggregate_30min(timestamps, loads):

    max_gap_seconds = MAX_GAP_MINUTES * 60

    interval_seconds = INTERVAL_MINUTES * 60

    # Consecutive observations
    start = timestamps[:-1]
    end = timestamps[1:]

    y0 = loads[:-1]
    y1 = loads[1:]

    gap_seconds = (end - start).total_seconds()

    # Only use valid, sufficiently close observations
    valid = (
        (gap_seconds > 0)
        & (gap_seconds <= max_gap_seconds)
        & np.isfinite(y0)
        & np.isfinite(y1)
    )

    start = start[valid]
    end = end[valid]

    y0 = y0[valid]
    y1 = y1[valid]

    if len(start) == 0:

        raise ValueError(
            "No valid consecutive observations found."
        )

    # --------------------------------------------------
    # Identify 30-minute intervals
    # --------------------------------------------------

    start_bins = start.floor("30min")

    # Subtract 1 ns so an interval ending exactly
    # at 00:30 belongs to the preceding interval.
    end_bins = (
        end - pd.Timedelta(1, unit="ns")
    ).floor("30min")

    same_bin = start_bins == end_bins

    different_bin = ~same_bin

    contributions = []

    # --------------------------------------------------
    # Observations entirely within one 30-minute bin
    # --------------------------------------------------

    if same_bin.any():

        duration = (
            end[same_bin] - start[same_bin]
        ).total_seconds()

        # Trapezoidal integration
        area = (
            (y0[same_bin] + y1[same_bin])
            / 2
        ) * duration

        contributions.append(
            pd.DataFrame({
                "bin": start_bins[same_bin],
                "mw_seconds": area,
                "seconds": duration,
            })
        )

    # --------------------------------------------------
    # Observations crossing a 30-minute boundary
    # --------------------------------------------------

    if different_bin.any():

        boundary = (
            start_bins[different_bin]
            + pd.Timedelta(minutes=30)
        )

        total_duration = (
            end[different_bin] - start[different_bin]
        ).total_seconds()

        first_duration = (
            boundary - start[different_bin]
        ).total_seconds()

        second_duration = (
            end[different_bin] - boundary
        ).total_seconds()

        # Interpolated load at the boundary
        y_boundary = (
            y0[different_bin]
            + (
                y1[different_bin] - y0[different_bin]
            ) * first_duration / total_duration
        )

        # First part
        first_area = (
            (y0[different_bin] + y_boundary) / 2
        ) * first_duration

        # Second part
        second_area = (
            (y_boundary + y1[different_bin]) / 2
        ) * second_duration

        contributions.append(
            pd.DataFrame({
                "bin": start_bins[different_bin],
                "mw_seconds": first_area,
                "seconds": first_duration,
            })
        )

        contributions.append(
            pd.DataFrame({
                "bin": boundary,
                "mw_seconds": second_area,
                "seconds": second_duration,
            })
        )

    # --------------------------------------------------
    # Combine contributions
    # --------------------------------------------------

    contributions = pd.concat(
        contributions,
        ignore_index=True,
    )

    aggregated = (
        contributions
        .groupby("bin")
        .agg({
            "mw_seconds": "sum",
            "seconds": "sum",
        })
    )

    # Create a regular 30-minute timeline
    all_bins = pd.date_range(
        start=timestamps.min().floor("30min"),
        end=timestamps.max().floor("30min"),
        freq="30min",
    )

    aggregated = aggregated.reindex(all_bins)

    # --------------------------------------------------
    # Calculate time-weighted average
    # --------------------------------------------------

    covered_seconds = (
        aggregated["seconds"]
        .fillna(0)
        .to_numpy()
    )

    mw_seconds = (
        aggregated["mw_seconds"]
        .fillna(0)
        .to_numpy()
    )

    average_load = np.full(
        len(all_bins),
        np.nan,
        dtype=float,
    )

    np.divide(
        mw_seconds,
        covered_seconds,
        out=average_load,
        where=covered_seconds > 0,
    )

    # --------------------------------------------------
    # Determine interval completeness
    # --------------------------------------------------

    is_complete = (
        covered_seconds
        >= interval_seconds * MIN_COVERAGE
    )

    # Invalid targets remain NaN
    average_load[~is_complete] = np.nan

    # Observation counts (for diagnostics)
    observation_bins = timestamps.floor("30min")

    n_observations = (
        pd.Series(1, index=observation_bins)
        .groupby(level=0)
        .sum()
        .reindex(all_bins, fill_value=0)
        .to_numpy()
    )

    n_valid_observations = (
        pd.Series(
            np.isfinite(loads).astype(int),
            index=observation_bins,
        )
        .groupby(level=0)
        .sum()
        .reindex(all_bins, fill_value=0)
        .to_numpy()
    )

    return pd.DataFrame({

        "timestamp_utc": all_bins.strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),

        "load_mw": average_load,

        "coverage_minutes": covered_seconds / 60,

        "n_observations": n_observations,

        "n_valid_observations": n_valid_observations,

        "is_complete": is_complete,

    }, index=all_bins)


# ==================================================
# Process one region
# ==================================================

def process_zone(input_file):

    df = pd.read_csv(input_file)

    if df.empty:
        raise ValueError(f"Empty file: {input_file}")

    df.columns = df.columns.str.strip()

    missing = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    raw_rows = len(df)

    # --------------------------------------------------
    # Validate region identifiers
    # --------------------------------------------------

    names = (
        df["Name"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
    )

    ptids = pd.to_numeric(
        df["PTID"],
        errors="coerce",
    )

    if (
        len(names) != 1
        or ptids.isna().any()
        or ptids.nunique() != 1
        or ptids.mod(1).ne(0).any()
    ):

        raise ValueError(
            f"Invalid region identifiers: {input_file.name}"
        )

    region = names[0]
    ptid = int(ptids.iloc[0])

    # --------------------------------------------------
    # Parse timestamps
    # --------------------------------------------------

    local_naive = parse_timestamps(df["Time Stamp"])

    timezone_labels = (
        df["Time Zone"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    if (
        timezone_labels.isna().any()
        or not timezone_labels.isin(["EST", "EDT"]).all()
    ):

        raise ValueError(
            f"Invalid timezone labels: {input_file.name}"
        )

    # Convert local timestamps to UTC
    offset_hours = timezone_labels.map({
        "EST": 5,
        "EDT": 4,
    })

    utc_naive = (
        local_naive
        + pd.to_timedelta(
            offset_hours.astype(int),
            unit="h",
        )
    )

    utc_index = pd.DatetimeIndex(
        utc_naive
    ).tz_localize("UTC")

    # Validate timezone labels against the IANA timezone
    local_index = utc_index.tz_convert(TIMEZONE)

    if not local_index.tz_localize(None).equals(
        pd.DatetimeIndex(local_naive)
    ):

        raise ValueError(
            f"Timestamp/timezone mismatch: {input_file.name}"
        )

    if not np.array_equal(
        local_index.strftime("%Z"),
        timezone_labels.to_numpy(),
    ):

        raise ValueError(
            f"EST/EDT mismatch: {input_file.name}"
        )

    # --------------------------------------------------
    # Prepare observations
    # --------------------------------------------------

    loads = pd.to_numeric(
        df["Load"],
        errors="coerce",
    ).to_numpy(dtype=float)

    invalid_load_rows = int(
        np.isnan(loads).sum()
    )

    # Diagnostics: irregular clock-aligned timestamps
    off_grid_rows = int(
        (
            (utc_index.minute % 5 != 0)
            | (utc_index.second != 0)
            | (utc_index.microsecond != 0)
        ).sum()
    )

    data = pd.DataFrame({
        "timestamp_utc": utc_index,
        "load_mw": loads,
    })

    data = data.sort_values(
        "timestamp_utc"
    )

    # --------------------------------------------------
    # Handle duplicate timestamps
    # --------------------------------------------------

    duplicates = data.duplicated(
        "timestamp_utc",
        keep=False,
    )

    duplicate_rows_removed = 0

    if duplicates.any():

        conflicting = (
            data.loc[duplicates]
            .groupby("timestamp_utc")["load_mw"]
            .nunique(dropna=False)
        )

        if (conflicting > 1).any():

            raise ValueError(
                f"Conflicting duplicate observations: "
                f"{input_file.name}"
            )

        duplicate_rows_removed = int(
            data.duplicated(
                "timestamp_utc",
                keep="first",
            ).sum()
        )

        data = data.drop_duplicates(
            "timestamp_utc",
            keep="first",
        )

    # --------------------------------------------------
    # Aggregate into 30-minute intervals
    # --------------------------------------------------

    timestamps = pd.DatetimeIndex(
        data["timestamp_utc"]
    )

    loads = data["load_mw"].to_numpy(dtype=float)

    processed = aggregate_30min(
        timestamps,
        loads,
    )

    # --------------------------------------------------
    # Add region metadata and local timestamps
    # --------------------------------------------------

    utc_bins = processed.index

    local_bins = utc_bins.tz_convert(TIMEZONE)

    processed.insert(
        1,
        "timestamp_local",
        [
            timestamp.isoformat()
            for timestamp in local_bins
        ],
    )

    processed.insert(
        2,
        "time_zone",
        local_bins.strftime("%Z"),
    )

    processed.insert(3, "zone", region)

    processed.insert(4, "ptid", ptid)

    processed = processed.reset_index(drop=True)

    # --------------------------------------------------
    # Save processed region
    # --------------------------------------------------

    output_file = (
        OUTPUT_DIR
        / f"{input_file.stem}_30min.csv"
    )

    processed.to_csv(
        output_file,
        index=False,
    )

    # --------------------------------------------------
    # Return quality statistics
    # --------------------------------------------------

    complete = int(
        processed["is_complete"].sum()
    )

    total = len(processed)

    summary = {

        "zone": region,
        "ptid": ptid,

        "raw_rows": raw_rows,

        "duplicate_rows_removed": duplicate_rows_removed,

        "invalid_load_rows": invalid_load_rows,

        "off_grid_timestamps": off_grid_rows,

        "total_30min_intervals": total,

        "complete_intervals": complete,

        "incomplete_intervals": total - complete,

        "coverage_pct": (
            100 * complete / total if total else 0
        ),

        "first_timestamp_utc": timestamps.min(),

        "last_timestamp_utc": timestamps.max(),

    }

    return summary


# ==================================================
# Main
# ==================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    files = sorted(
        RAW_DIR.glob("zone_*.csv")
    )

    if not files:

        raise FileNotFoundError(
            f"No region files found in {RAW_DIR}"
        )

    summaries = []

    print(f"Found {len(files)} regions.")
    print("Starting preprocessing...\n")

    with tqdm(
        files,
        desc="Preprocessing NYISO",
        unit="zone",
    ) as progress:

        for input_file in progress:

            summary = process_zone(input_file)

            summaries.append(summary)

            progress.set_postfix(
                zone=summary["zone"],
                coverage=f'{summary["coverage_pct"]:.2f}%',
            )

    # --------------------------------------------------
    # Save quality report
    # --------------------------------------------------

    report = pd.DataFrame(summaries)

    report.to_csv(
        OUTPUT_DIR / "preprocessing_summary.csv",
        index=False,
    )

    print("\nPreprocessing completed!")

    print(f"Regions: {len(summaries)}")

    print(f"Output: {OUTPUT_DIR.resolve()}")

    print("\nData quality report:")

    print(
        report[
            [
                "zone",
                "raw_rows",
                "off_grid_timestamps",
                "incomplete_intervals",
                "coverage_pct",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
