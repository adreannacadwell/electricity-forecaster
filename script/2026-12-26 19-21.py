#!/usr/bin/env python3
"""Exploratory analysis for short-term electricity-demand forecasting.

The script reads a CSV, audits its time axis/target definitions, converts the
selected demand series to hourly resolution, and writes data-driven EDA plots
as high-resolution JPG files.

Example
-------
python demand_eda.py \
    --input smart_city_energy_dataset.csv \
    --target "Electricity Load" \
    --output-dir demand_eda_output

Dependencies: pandas, numpy, matplotlib

Important modelling note
------------------------
This is an EDA tool, not a feature-availability validator or a forecaster.
Contemporaneous measurements, derived load variables, and future-looking
columns may explain historical demand while still being unavailable at the
forecast issue time. Review the leakage/availability notes in the text report
before promoting any field to a day-ahead model.

---

# Electricity-demand EDA script

## Run

```bash
python -m pip install -r demand_eda_requirements.txt
python demand_eda.py --input smart_city_energy_dataset.csv \
  --target "Electricity Load" --output-dir demand_eda_output
```

The script writes high-resolution JPG plots (300 dpi by default), a text diagnostic report, a column inventory, and a CSV of numeric feature-association results. Plots are conditional on the columns present in the input; sector, region, weather, holiday, and contextual-feature plots are skipped when the relevant fields are absent.

## Important options

- `--target`: defaults to `Electricity Load`; choose `Net Load` only when the intended target is demand after renewable generation.
- `--timezone`: defaults to `UTC`; specify the relevant local timezone when the series represents one local system. If records span multiple time zones, a single timezone is not sufficient—create per-site local-time features before aggregation.
- `--duplicate-target-agg`: defaults to `mean`. Use `sum` only when simultaneous rows are distinct, additive, non-overlapping demand components (for example, separate meters whose total is the target).
- `--hourly-target-agg`: defaults to `mean`, appropriate for hourly average power from sub-hourly kW observations. For interval energy (kWh), choose aggregation based on the meter's interval semantics.

## Interpretation safeguards

The script does not train a forecasting model and does not infer causation. It reports name-based leakage warnings, checks calendar fields against the timestamp, compares alternate load-like columns, checks the apparent gross/net-load identity when possible, and reports time gaps/duplicate timestamps. Actual weather, PV/wind output, battery/dispatch telemetry, peak indicators, and future-looking peak-time fields should not be used as day-ahead predictors unless their forecast-time availability is verified. For 24-hour-ahead use, join the weather forecasts that were available at the forecast issue time—not realized future weather.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import warnings
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RANDOM_SEED = 20261226

TARGET_CANDIDATES = [
    "Electricity Load",
    "Historical Electricity Load (kW)",
    "Net Load",
]
TIMESTAMP_CANDIDATES = ["Timestamp", "Datetime", "DateTime", "Date Time", "Time"]

LEAKAGE_PATTERNS = [
    (r"time\s*until\s*next|next\s*predicted\s*peak", "Future-looking peak timing; likely target leakage unless known at issue time"),
    (r"peak\s*load\s*indicator", "Likely derived from contemporaneous/future target load"),
    (r"time\s*since\s*last\s*peak", "May be target-derived; confirm how peaks are defined and when available"),
    (r"historical\s*electricity\s*load", "Potential target proxy/lag feature; verify its exact time alignment"),
    (r"net\s*load|renewable\s*energy\s*load", "Load-balance/derived variable; may contain target algebraically"),
    (r"transformer\s*load|voltage\s*level|current\s*level|power\s*factor|grid\s*frequency", "Contemporaneous grid telemetry; usually unavailable for a day-ahead forecast"),
    (r"renewable\s*forecast\s*error", "Forecast error is generally only known after realization; potential leakage"),
    (r"curtailment\s*event|curtailment\s*risk", "Operational outcome/decision variable; availability at forecast issue time must be established"),
    (r"battery\s*discharge|battery\s*state\s*of\s*charge", "May be state/dispatch outcome rather than a forecast-time input"),
    (r"solar\s*pv\s*output|wind\s*power\s*output", "Actual generation rather than forecast generation; use forecast vintages for day-ahead inputs"),
    (r"smart\s*meter\s*reading|building\s*occupancy", "Contemporaneous building/meter measurement; forecast-time availability must be established"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile and visualize relationships relevant to next-24-hour electricity-demand forecasting."
    )
    parser.add_argument("--input", type=Path, default=Path("smart_city_energy_dataset.csv"),
                        help="Input CSV path (default: smart_city_energy_dataset.csv).")
    parser.add_argument("--output-dir", type=Path, default=Path("demand_eda_output"),
                        help="Directory for JPG plots and the text report.")
    parser.add_argument("--target", default="Electricity Load",
                        help="Demand target column. Default: Electricity Load.")
    parser.add_argument("--timestamp-col", default=None,
                        help="Timestamp column. If omitted, common names are detected.")
    parser.add_argument("--timezone", default="UTC",
                        help="Timezone used for calendar features after parsing (default: UTC). "
                             "Naive timestamps are interpreted as UTC before conversion.")
    parser.add_argument("--duplicate-target-agg", choices=["mean", "sum", "median"], default="mean",
                        help="How to combine target rows sharing an identical timestamp. "
                             "Use sum only when rows are additive subregions/meters.")
    parser.add_argument("--hourly-target-agg", choices=["mean", "sum", "median"], default="mean",
                        help="How to combine sub-hour target observations into an hourly value. "
                             "For kW demand, mean is usually appropriate.")
    parser.add_argument("--dpi", type=int, default=300, help="JPG resolution (default: 300 dpi).")
    parser.add_argument("--max-scatter-points", type=int, default=25000,
                        help="Maximum points used in scatter plots (default: 25,000).")
    parser.add_argument("--min-bin-count", type=int, default=12,
                        help="Minimum observations required for a displayed weather interaction cell.")
    parser.add_argument("--encoding", default="utf-8-sig", help="CSV encoding (default: utf-8-sig).")
    parser.add_argument("--delimiter", default=",", help="CSV delimiter (default: comma).")
    return parser.parse_args()


def norm_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).strip().lower()).strip()


def find_column(columns: Iterable[str], exact: Iterable[str] = (),
                contains_all: Iterable[str] = (), contains_any: Iterable[str] = (),
                exclude: Iterable[str] = ()) -> Optional[str]:
    cols = list(columns)
    normalized = {c: norm_name(c) for c in cols}
    exact_norm = [norm_name(x) for x in exact]
    for key in exact_norm:
        for col in cols:
            if normalized[col] == key:
                return col
    all_tokens = [norm_name(x) for x in contains_all]
    any_tokens = [norm_name(x) for x in contains_any]
    exclude_tokens = [norm_name(x) for x in exclude]
    for col in cols:
        name = normalized[col]
        if all(token in name for token in all_tokens) and (not any_tokens or any(token in name for token in any_tokens)):
            if not any(token in name for token in exclude_tokens):
                return col
    return None


def load_csv(path: Path, encoding: str, delimiter: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input CSV not found: {path.resolve()}")
    try:
        frame = pd.read_csv(path, encoding=encoding, sep=delimiter, low_memory=False,
                            memory_map=True)
    except UnicodeDecodeError:
        warnings.warn(f"Could not decode using {encoding}; retrying with latin-1.")
        frame = pd.read_csv(path, encoding="latin-1", sep=delimiter, low_memory=False,
                            memory_map=True)
    except pd.errors.ParserError:
        warnings.warn("The configured delimiter failed; retrying with delimiter inference.")
        frame = pd.read_csv(path, encoding=encoding, sep=None, engine="python", low_memory=False)
    frame.columns = [str(c).strip() for c in frame.columns]
    if frame.columns.duplicated().any():
        dupes = frame.columns[frame.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate column names found; rename them before EDA: {dupes}")
    return frame


def numeric_column(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce")


def save_jpg(fig: plt.Figure, out_dir: Path, filename: str, dpi: int) -> Path:
    path = out_dir / filename
    fig.savefig(path, dpi=dpi, format="jpg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def add_note(ax: plt.Axes, text: str) -> None:
    ax.text(0.01, 0.01, text, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8, color="dimgray", wrap=True)


def binned_summary(x: pd.Series, y: pd.Series, q: int = 18) -> pd.DataFrame:
    tmp = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"),
                        "y": pd.to_numeric(y, errors="coerce")}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(tmp) < max(30, q * 2) or tmp["x"].nunique() < 4:
        return pd.DataFrame(columns=["x", "y", "n"])
    q_eff = min(q, max(3, int(tmp["x"].nunique() // 2)))
    try:
        tmp["bin"] = pd.qcut(tmp["x"], q=q_eff, duplicates="drop")
    except ValueError:
        return pd.DataFrame(columns=["x", "y", "n"])
    return tmp.groupby("bin", observed=True).agg(x=("x", "median"), y=("y", "mean"), n=("y", "size")).reset_index(drop=True)


def spearman_corr(x: pd.Series, y: pd.Series) -> tuple[float, int]:
    pair = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < 10 or pair["x"].nunique() < 2 or pair["y"].nunique() < 2:
        return np.nan, len(pair)
    return float(pair.corr(method="spearman").iloc[0, 1]), len(pair)


def classify_leakage(column: str) -> Optional[str]:
    n = norm_name(column)
    for pattern, reason in LEAKAGE_PATTERNS:
        if re.search(pattern, n):
            return reason
    return None


def format_num(value: object, digits: int = 3) -> str:
    try:
        if pd.isna(value):
            return "NA"
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def target_definition_audit(frame: pd.DataFrame, target: str, timestamp_col: str,
                            report: list[str]) -> None:
    report.append("TARGET-DEFINITION AUDIT")
    report.append(f"Selected target: {target}")
    available = [c for c in TARGET_CANDIDATES if c in frame.columns and c != target]
    if not available:
        report.append("No alternate load-like target columns from the known candidate list were found.")
    for col in available:
        pair = pd.DataFrame({"y": numeric_column(frame, target), "candidate": numeric_column(frame, col),
                             "ts": frame[timestamp_col]}).dropna(subset=["y", "candidate"])
        corr = pair["y"].corr(pair["candidate"]) if len(pair) > 2 else np.nan
        diff = pair["y"] - pair["candidate"]
        rmse = float(np.sqrt(np.mean(np.square(diff)))) if len(diff) else np.nan
        mae = float(np.mean(np.abs(diff))) if len(diff) else np.nan
        report.append(f"{col}: n={len(pair):,}; Pearson r={format_num(corr, 4)}; "
                      f"MAE(target-candidate)={format_num(mae)}; RMSE={format_num(rmse)}.")
        if pd.notna(corr) and abs(corr) > 0.995:
            report.append(f"  WARNING: {col} is almost perfectly correlated with the selected target; inspect alignment/derivation before using it as a predictor.")

    gross = find_column(frame.columns, exact=["Electricity Load"])
    renew = find_column(frame.columns, exact=["Renewable Energy Load"])
    net = find_column(frame.columns, exact=["Net Load"])
    if gross and renew and net:
        a = numeric_column(frame, gross)
        b = numeric_column(frame, renew)
        c = numeric_column(frame, net)
        d = c - (a - b)
        d = d.replace([np.inf, -np.inf], np.nan).dropna()
        if len(d):
            report.append("Net-load identity check (Net Load - (Electricity Load - Renewable Energy Load)): "
                          f"mean absolute residual={format_num(d.abs().mean(), 6)}; "
                          f"max absolute residual={format_num(d.abs().max(), 6)} across {len(d):,} rows.")
            if d.abs().median() < 1e-3:
                report.append("  The columns appear algebraically linked. Do not use Net Load to forecast gross Electricity Load contemporaneously (or vice versa) without a forecast-time availability argument.")
    report.append("")


def check_calendar_consistency(frame: pd.DataFrame, timestamp_col: str, ts: pd.Series,
                               report: list[str]) -> None:
    report.append("TIMESTAMP / CALENDAR CONSISTENCY")
    parsed = ts.notna()
    derived = {
        "Hour of Day": ts.dt.hour,
        "Day of Week": ts.dt.dayofweek,
        "Month": ts.dt.month,
        "Is Weekend": (ts.dt.dayofweek >= 5).astype("int8"),
        "Week of Year": ts.dt.isocalendar().week.astype("float64"),
    }
    for expected_name, derived_values in derived.items():
        actual = find_column(frame.columns, exact=[expected_name])
        if actual is None:
            continue
        actual_values = numeric_column(frame, actual)
        mask = parsed & actual_values.notna()
        if mask.sum() == 0:
            continue
        mismatch = (actual_values[mask].round(0).to_numpy() != derived_values[mask].round(0).to_numpy())
        report.append(f"{actual}: {int(mismatch.sum()):,}/{int(mask.sum()):,} mismatches "
                      f"({100 * mismatch.mean():.2f}%) versus timestamp-derived values.")
    report.append("Calendar columns are checked against the parsed timestamp; the timestamp is the canonical source in the plots.")
    report.append("")


def plot_load_over_time(hourly: pd.DataFrame, target: str, out_dir: Path, dpi: int) -> Optional[Path]:
    y = hourly[target].dropna()
    if len(y) < 3:
        return None
    daily = y.resample("D").mean()
    fig, ax = plt.subplots(figsize=(14, 5.2))
    ax.plot(daily.index, daily.values, linewidth=0.8, alpha=0.85, label="Daily mean load")
    if len(daily) >= 14:
        ax.plot(daily.index, daily.rolling(14, min_periods=5).mean(), linewidth=1.6,
                label="14-day rolling mean")
    ax.set_title("Electricity demand over time")
    ax.set_xlabel("Date")
    ax.set_ylabel(f"{target} (column units; verify from source metadata)")
    ax.grid(True, alpha=0.25)
    ax.legend()
    return save_jpg(fig, out_dir, "01_load_over_time.jpg", dpi)


def plot_calendar_profiles(hourly: pd.DataFrame, target: str, holiday_col: Optional[str],
                           out_dir: Path, dpi: int) -> list[Path]:
    paths: list[Path] = []
    y = hourly[target]
    idx = hourly.index
    work = pd.DataFrame({"y": y, "hour": idx.hour, "dow": idx.dayofweek,
                         "month": idx.month, "year": idx.year,
                         "weekend": (idx.dayofweek >= 5).astype(int)}, index=idx)
    valid = work.dropna(subset=["y"])
    if len(valid) < 48:
        return paths

    # Hourly profile by each day of week.
    fig, ax = plt.subplots(figsize=(11, 5.8))
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    for d in range(7):
        g = valid[valid["dow"] == d].groupby("hour")["y"].mean().reindex(range(24))
        if g.notna().sum():
            ax.plot(g.index, g.values, marker="o", markersize=3, linewidth=1.5, label=day_names[d])
    ax.set_title("Average hourly demand profile by day of week")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel(f"Mean {target} (column units)")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=4, title="Day", fontsize=8)
    paths.append(save_jpg(fig, out_dir, "02_hourly_profile_by_weekday.jpg", dpi))

    # Weekday/weekend contrast.
    fig, ax = plt.subplots(figsize=(10.5, 5.3))
    for flag, label in [(0, "Weekday"), (1, "Weekend")]:
        g = valid[valid["weekend"] == flag].groupby("hour")["y"].agg(["mean", "count"]).reindex(range(24))
        if g["mean"].notna().sum():
            ax.plot(g.index, g["mean"], marker="o", markersize=3, linewidth=2, label=label)
    ax.set_title("Weekday versus weekend hourly demand")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel(f"Mean {target} (column units)")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(True, alpha=0.25)
    ax.legend()
    paths.append(save_jpg(fig, out_dir, "03_weekday_weekend_hourly_profile.jpg", dpi))

    # Day-of-week x hour heatmap.
    pivot = valid.pivot_table(index="dow", columns="hour", values="y", aggfunc="mean").reindex(
        index=range(7), columns=range(24))
    fig, ax = plt.subplots(figsize=(13, 5.2))
    im = ax.imshow(pivot.values, aspect="auto", origin="upper", interpolation="nearest")
    ax.set_title("Mean demand by day of week and hour")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Day of week")
    ax.set_xticks(range(0, 24, 2))
    ax.set_yticks(range(7), day_names)
    fig.colorbar(im, ax=ax, label=f"Mean {target} (column units)")
    paths.append(save_jpg(fig, out_dir, "04_weekday_hour_heatmap.jpg", dpi))

    # Monthly seasonal profile, with one line per year to expose trend/calendar effects.
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for year, group in valid.groupby("year"):
        g = group.groupby("month")["y"].mean().reindex(range(1, 13))
        if g.notna().sum() >= 4:
            ax.plot(g.index, g.values, marker="o", markersize=3, linewidth=1.4, label=str(year))
    ax.set_title("Monthly demand seasonality by year")
    ax.set_xlabel("Month")
    ax.set_ylabel(f"Mean {target} (column units)")
    ax.set_xticks(range(1, 13))
    ax.grid(True, alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(title="Year", ncol=4, fontsize=8)
    paths.append(save_jpg(fig, out_dir, "05_monthly_seasonality_by_year.jpg", dpi))

    # Holiday comparison, if there is an explicit flag.
    if holiday_col and holiday_col in hourly.columns:
        holiday = pd.to_numeric(hourly[holiday_col], errors="coerce").reindex(hourly.index)
        hdf = pd.DataFrame({"y": y, "hour": idx.hour,
                            "holiday": (holiday >= 0.5).astype("float")}, index=idx).dropna()
        hdf = hdf[hdf["holiday"].isin([0.0, 1.0])]
        if hdf["holiday"].nunique() == 2 and int(hdf["holiday"].sum()) > 0:
            fig, ax = plt.subplots(figsize=(10.5, 5.3))
            for flag, label in [(0.0, "Non-holiday"), (1.0, "Holiday")]:
                g = hdf[hdf["holiday"] == flag].groupby("hour")["y"].agg(["mean", "count"]).reindex(range(24))
                if g["mean"].notna().sum():
                    ax.plot(g.index, g["mean"], marker="o", markersize=3, linewidth=2, label=label)
            ax.set_title("Holiday versus non-holiday hourly demand")
            ax.set_xlabel("Hour of day")
            ax.set_ylabel(f"Mean {target} (column units)")
            ax.set_xticks(range(0, 24, 2))
            ax.grid(True, alpha=0.25)
            ax.legend()
            add_note(ax, "Unmatched comparison: holiday observations may differ in weekday, season and weather.")
            paths.append(save_jpg(fig, out_dir, "06_holiday_hourly_profile.jpg", dpi))
    return paths


def plot_weather(hourly: pd.DataFrame, target: str, out_dir: Path, dpi: int,
                 max_points: int, min_bin_count: int) -> list[Path]:
    paths: list[Path] = []
    cols = hourly.columns
    temp = find_column(cols, exact=["Temperature (°C)", "Temperature", "Air Temperature", "Dry Bulb Temperature"],
                       contains_any=["temperature", "dry bulb"], exclude=["solar panel", "battery"])
    humidity = find_column(cols, exact=["Humidity (%)", "Humidity", "Relative Humidity"], contains_any=["humidity"])
    dew = find_column(cols, exact=["Dew Point (°C)", "Dew Point"], contains_all=["dew", "point"])
    wind = find_column(cols, exact=["Wind Speed (m/s)", "Wind Speed"], contains_all=["wind", "speed"])
    solar = find_column(cols, exact=["Solar Irradiance (W/m²)", "Solar Irradiance"], contains_all=["solar", "irradiance"])
    cloud = find_column(cols, exact=["Cloud Cover (%)", "Cloud Cover"], contains_all=["cloud", "cover"])
    rainfall = find_column(cols, exact=["Rainfall (mm)", "Rainfall"], contains_all=["rainfall"])
    snowfall = find_column(cols, exact=["Snowfall (mm)", "Snowfall"], contains_all=["snowfall"])
    visibility = find_column(cols, exact=["Visibility (km)", "Visibility"], contains_all=["visibility"])
    weather_available = [c for c in [temp, humidity, dew, wind, solar, cloud, rainfall, snowfall, visibility] if c]
    if not weather_available:
        return paths

    if temp:
        x = hourly[temp]
        y = hourly[target]
        tmp = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
        if len(tmp) >= 30:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
            plot_data = tmp
            if len(plot_data) > max_points:
                plot_data = plot_data.sample(max_points, random_state=RANDOM_SEED)
            hb = axes[0].hexbin(plot_data["x"], plot_data["y"], gridsize=42, mincnt=1, bins="log")
            axes[0].set_title("Hourly demand versus air temperature")
            axes[0].set_xlabel(f"{temp}")
            axes[0].set_ylabel(f"{target} (column units)")
            fig.colorbar(hb, ax=axes[0], label="Log10 observation count")
            summary = binned_summary(tmp["x"], tmp["y"], q=20)
            if len(summary):
                axes[0].plot(summary["x"], summary["y"], linewidth=2.2, marker="o",
                             markersize=3, label="Quantile-bin mean")
                axes[0].legend()

            # Remove typical month x weekday x hour patterns from both variables.
            cal = pd.DataFrame({"y": y, "x": x,
                                "month": hourly.index.month,
                                "dow": hourly.index.dayofweek,
                                "hour": hourly.index.hour}, index=hourly.index).dropna()
            if len(cal) > 40:
                keys = ["month", "dow", "hour"]
                cal["y_anom"] = cal["y"] - cal.groupby(keys)["y"].transform("mean")
                cal["x_anom"] = cal["x"] - cal.groupby(keys)["x"].transform("mean")
                adj = cal[["x_anom", "y_anom"]].dropna()
                if len(adj) > max_points:
                    adj = adj.sample(max_points, random_state=RANDOM_SEED)
                hb2 = axes[1].hexbin(adj["x_anom"], adj["y_anom"], gridsize=42,
                                     mincnt=1, bins="log")
                s2 = binned_summary(adj["x_anom"], adj["y_anom"], q=16)
                if len(s2):
                    axes[1].plot(s2["x"], s2["y"], linewidth=2.2, marker="o", markersize=3,
                                 label="Quantile-bin mean")
                    axes[1].legend()
                axes[1].set_title("Calendar-adjusted anomalies")
                axes[1].set_xlabel("Temperature anomaly (within month × weekday × hour)")
                axes[1].set_ylabel("Demand anomaly (within month × weekday × hour)")
                fig.colorbar(hb2, ax=axes[1], label="Log10 observation count")
            else:
                axes[1].axis("off")
            fig.suptitle("Temperature response: raw association and calendar-adjusted association", y=1.02)
            add_note(axes[1], "Residualization reduces recurring calendar patterns; it does not establish causality.")
            paths.append(save_jpg(fig, out_dir, "07_temperature_response.jpg", dpi))

    # Temperature-humidity interaction as a two-dimensional binned surface.
    if temp and humidity:
        pair = pd.DataFrame({"temperature": hourly[temp], "humidity": hourly[humidity],
                             "demand": hourly[target]}).replace([np.inf, -np.inf], np.nan).dropna()
        if len(pair) >= 100 and pair["temperature"].nunique() >= 6 and pair["humidity"].nunique() >= 6:
            try:
                pair["t_bin"] = pd.qcut(pair["temperature"], 8, duplicates="drop")
                pair["h_bin"] = pd.qcut(pair["humidity"], 5, duplicates="drop")
                mean_p = pair.pivot_table(index="h_bin", columns="t_bin", values="demand", aggfunc="mean", observed=True)
                count_p = pair.pivot_table(index="h_bin", columns="t_bin", values="demand", aggfunc="count", observed=True)
                masked = mean_p.where(count_p >= min_bin_count)
                fig, ax = plt.subplots(figsize=(10.5, 6))
                im = ax.imshow(masked.values, aspect="auto", origin="lower", interpolation="nearest")
                ax.set_title("Demand across joint temperature–humidity bins")
                ax.set_xlabel("Temperature quantile bin (cooler to hotter)")
                ax.set_ylabel("Humidity quantile bin (drier to more humid)")
                ax.set_xticks(range(len(mean_p.columns)), [f"{i+1}" for i in range(len(mean_p.columns))])
                ax.set_yticks(range(len(mean_p.index)), [f"{i+1}" for i in range(len(mean_p.index))])
                fig.colorbar(im, ax=ax, label=f"Mean {target} (column units)")
                add_note(ax, f"Cells with fewer than {min_bin_count} hourly observations are masked. Binned association, not causal interaction.")
                paths.append(save_jpg(fig, out_dir, "08_temperature_humidity_interaction.jpg", dpi))
            except (ValueError, TypeError):
                pass

    # Other available weather variables, excluding temperature already plotted.
    extra = [c for c in [humidity, dew, wind, solar, cloud, rainfall, snowfall, visibility] if c and c != temp]
    if extra:
        ncols = 2
        nrows = int(math.ceil(len(extra) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4.4 * nrows), squeeze=False)
        for ax, col in zip(axes.flat, extra):
            data = pd.DataFrame({"x": hourly[col], "y": hourly[target]}).dropna()
            if len(data) >= 30:
                summary = binned_summary(data["x"], data["y"], q=16)
                if len(summary):
                    ax.plot(summary["x"], summary["y"], marker="o", linewidth=1.8)
                    ax.set_title(f"Demand versus {col}")
                    ax.set_xlabel(col)
                    ax.set_ylabel(f"Mean {target} (column units)")
                    ax.grid(True, alpha=0.25)
                else:
                    ax.axis("off")
            else:
                ax.axis("off")
        for ax in list(axes.flat)[len(extra):]:
            ax.axis("off")
        fig.suptitle("Binned weather associations", y=1.01)
        paths.append(save_jpg(fig, out_dir, "09_other_weather_relationships.jpg", dpi))
    return paths


def plot_sector_and_group_profiles(frame: pd.DataFrame, timestamp_col: str, target: str,
                                   out_dir: Path, dpi: int) -> list[Path]:
    paths: list[Path] = []
    sector = find_column(frame.columns, exact=["Load Sector Type", "Sector", "Load Sector"])
    area = find_column(frame.columns, exact=["Area Type", "Area"])
    region_cols = []
    for exact_names in [["Region/Zone ID", "Region ID", "Zone ID"],
                        ["Substation ID / Region ID", "Substation ID", "Substation"]]:
        found = find_column(frame.columns, exact=exact_names)
        if found and found not in region_cols:
            region_cols.append(found)
    ts = frame["__parsed_timestamp"]
    y = numeric_column(frame, target)
    base = pd.DataFrame({"ts": ts, "y": y}).dropna()
    if len(base) < 30:
        return paths
    base["hour"] = base["ts"].dt.hour
    base["weekend"] = (base["ts"].dt.dayofweek >= 5).astype(int)

    condition = find_column(frame.columns, exact=["Weather Condition", "Weather"])
    if condition:
        temp = base.copy()
        temp["condition"] = frame[condition].astype("string").reindex(base.index).fillna("Missing").to_numpy()
        counts = temp["condition"].value_counts()
        keep = counts[counts >= max(20, int(0.002 * len(temp)))].index.tolist()[:10]
        temp = temp[temp["condition"].isin(keep)]
        groups = [temp.loc[temp["condition"] == name, "y"].dropna().to_numpy()
                  for name in sorted(temp["condition"].unique())]
        labels = [name for name in sorted(temp["condition"].unique())]
        if len(groups) >= 2:
            fig, ax = plt.subplots(figsize=(10.5, 5.4))
            ax.boxplot(groups, labels=labels, showfliers=False)
            ax.set_title("Demand distribution by reported weather condition")
            ax.set_xlabel(condition)
            ax.set_ylabel(f"{target} (column units)")
            ax.grid(axis="y", alpha=0.25)
            ax.tick_params(axis="x", rotation=20)
            add_note(ax, "Unadjusted comparison; season, temperature and time-of-day composition differ by condition.")
            paths.append(save_jpg(fig, out_dir, "10_weather_condition_distribution.jpg", dpi))

    if sector:
        temp = base.copy()
        temp["sector"] = frame[sector].astype("string").reindex(base.index).fillna("Missing").to_numpy()
        # Avoid plotting categories with very little representation.
        counts = temp["sector"].value_counts()
        keep = counts[counts >= max(20, int(0.002 * len(temp)))].index.tolist()[:8]
        temp = temp[temp["sector"].isin(keep)]
        if temp["sector"].nunique() >= 2:
            means = temp.groupby(["sector", "weekend", "hour"], observed=True)["y"].mean().reset_index()
            fig, ax = plt.subplots(figsize=(12, 6))
            for name in sorted(means["sector"].astype(str).unique()):
                for flag, day_label, style in [(0, "weekday", "-"), (1, "weekend", "--")]:
                    g = means[(means["sector"].astype(str) == name) & (means["weekend"] == flag)].set_index("hour")["y"].reindex(range(24))
                    if g.notna().sum() >= 6:
                        ax.plot(g.index, g.values, linestyle=style, marker="o", markersize=2.5,
                                linewidth=1.5, label=f"{name} — {day_label}")
            ax.set_title("Sector-specific hourly demand profiles")
            ax.set_xlabel("Hour of day")
            ax.set_ylabel(f"Mean {target} (column units)")
            ax.set_xticks(range(0, 24, 2))
            ax.grid(True, alpha=0.25)
            ax.legend(ncol=2, fontsize=8)
            add_note(ax, "Sector mix and record counts may differ by hour/day; compare within-sector profiles, not only raw levels.")
            paths.append(save_jpg(fig, out_dir, "11_sector_weekday_weekend_profiles.jpg", dpi))

    grouping_specs = []
    if area:
        grouping_specs.append((area, "12_area_type_profiles.jpg", "Demand profile by area type"))
    for i, col in enumerate(region_cols, start=1):
        safe_tag = "region_zone" if "zone" in norm_name(col) or "region" in norm_name(col) else "substation_region"
        grouping_specs.append((col, f"13_{safe_tag}_{i}_profiles.jpg", f"Demand profile by {col}"))
    for col, filename, title in grouping_specs:
        if col:
            temp = base.copy()
            temp["group"] = frame[col].astype("string").reindex(base.index).fillna("Missing").to_numpy()
            counts = temp["group"].value_counts()
            keep = counts[counts >= max(30, int(0.002 * len(temp)))].index.tolist()[:10]
            temp = temp[temp["group"].isin(keep)]
            if temp["group"].nunique() >= 2:
                g = temp.groupby(["group", "hour"], observed=True)["y"].mean().reset_index()
                fig, ax = plt.subplots(figsize=(11.5, 5.6))
                for name in sorted(g["group"].astype(str).unique()):
                    curve = g[g["group"].astype(str) == name].set_index("hour")["y"].reindex(range(24))
                    ax.plot(curve.index, curve.values, marker="o", markersize=2.5, linewidth=1.5, label=name)
                ax.set_title(title)
                ax.set_xlabel("Hour of day")
                ax.set_ylabel(f"Mean {target} (column units)")
                ax.set_xticks(range(0, 24, 2))
                ax.grid(True, alpha=0.25)
                ax.legend(fontsize=8)
                add_note(ax, "Group sizes and composition can differ; levels are not causal effects of location/type.")
                paths.append(save_jpg(fig, out_dir, filename, dpi))
    return paths


def plot_feature_associations(hourly: pd.DataFrame, target: str, out_dir: Path, dpi: int,
                              min_bin_count: int) -> tuple[list[Path], pd.DataFrame]:
    paths: list[Path] = []
    y = hourly[target]
    calendar_like = ["hour of day", "day of week", "week of year", "month", "season", "is weekend"]
    nonordinal_or_encoded = ["latitude", "longitude", "wind direction"]
    candidates = [c for c in hourly.select_dtypes(include=[np.number]).columns
                  if c != target and "encoded" not in norm_name(c)
                  and norm_name(c) not in calendar_like
                  and not any(token in norm_name(c) for token in nonordinal_or_encoded)]
    results = []
    for col in candidates:
        r, n = spearman_corr(hourly[col], y)
        if pd.notna(r) and n >= 50:
            results.append({"feature": col, "spearman_rho": r, "n": n,
                            "availability_warning": classify_leakage(col) or ""})
    corr_df = pd.DataFrame(results)
    if corr_df.empty:
        return paths, corr_df
    corr_df["abs_rho"] = corr_df["spearman_rho"].abs()
    corr_df = corr_df.sort_values("abs_rho", ascending=False)

    # Correlation screen intentionally excludes other load/target-like names from the main feature chart.
    excluded_tokens = ["electricity load", "historical load", "net load", "renewable energy load"]
    screen = corr_df[~corr_df["feature"].map(lambda c: any(t in norm_name(c) for t in excluded_tokens))].head(14)
    if not screen.empty:
        ordered = screen.sort_values("spearman_rho")
        fig, ax = plt.subplots(figsize=(10.5, max(5.2, 0.38 * len(ordered))))
        ax.barh(ordered["feature"], ordered["spearman_rho"])
        ax.axvline(0, linewidth=0.8, color="black")
        ax.set_title("Strongest rank associations with hourly demand")
        ax.set_xlabel("Spearman correlation (rho)")
        ax.set_ylabel("Numeric feature")
        ax.grid(axis="x", alpha=0.25)
        add_note(ax, "Univariate screening only: correlations can be confounded, redundant, or affected by target leakage.")
        paths.append(save_jpg(fig, out_dir, "14_feature_spearman_screen.jpg", dpi))

    # A compact set of meaningful non-weather candidate covariates if present.
    priority_terms = ["occupancy", "mobility", "traffic", "transit", "ev charging", "solar pv",
                      "wind power", "renewable", "battery", "smart meter"]
    preferred = [r["feature"] for _, r in corr_df.iterrows()
                 if any(term in norm_name(r["feature"]) for term in priority_terms)
                 and not classify_leakage(r["feature"])]
    selected = preferred[:6]
    if selected:
        ncols = 2
        nrows = int(math.ceil(len(selected) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4.2 * nrows), squeeze=False)
        for ax, col in zip(axes.flat, selected):
            summ = binned_summary(hourly[col], y, q=14)
            if len(summ):
                ax.plot(summ["x"], summ["y"], marker="o", linewidth=1.8)
                ax.set_title(f"Demand versus {col}")
                ax.set_xlabel(col)
                ax.set_ylabel(f"Mean {target} (column units)")
                ax.grid(True, alpha=0.25)
            else:
                ax.axis("off")
        for ax in list(axes.flat)[len(selected):]:
            ax.axis("off")
        fig.suptitle("Binned relationships for candidate contextual features", y=1.01)
        paths.append(save_jpg(fig, out_dir, "15_contextual_feature_relationships.jpg", dpi))

    return paths, corr_df


def plot_lag_structure(hourly: pd.DataFrame, target: str, out_dir: Path, dpi: int) -> Optional[Path]:
    y = hourly[target].astype("float64")
    if y.notna().sum() < 100:
        return None
    max_lag = min(336, max(24, int(y.notna().sum() // 5)))
    lags = np.arange(1, max_lag + 1)
    acf = []
    values = y.to_numpy()
    for lag in lags:
        if lag >= len(values):
            acf.append(np.nan)
            continue
        a = values[lag:]
        b = values[:-lag]
        mask = np.isfinite(a) & np.isfinite(b)
        if mask.sum() < 30 or np.nanstd(a[mask]) == 0 or np.nanstd(b[mask]) == 0:
            acf.append(np.nan)
        else:
            acf.append(float(np.corrcoef(a[mask], b[mask])[0, 1]))
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.plot(lags, acf, linewidth=1.0)
    for lag, label in [(24, "24 h"), (48, "48 h"), (168, "168 h"), (336, "336 h")]:
        if lag <= max_lag:
            ax.axvline(lag, linestyle="--", linewidth=0.9, alpha=0.8)
            ax.text(lag, 0.98, label, transform=ax.get_xaxis_transform(), rotation=90,
                    va="top", ha="right", fontsize=8)
    ax.set_title("Hourly demand autocorrelation")
    ax.set_xlabel("Lag (hours)")
    ax.set_ylabel("Pearson autocorrelation")
    ax.set_ylim(-1.05, 1.05)
    ax.grid(True, alpha=0.25)
    add_note(ax, "Computed on the regular hourly index; pairs containing missing hourly values are omitted at each lag.")
    return save_jpg(fig, out_dir, "16_hourly_load_autocorrelation.jpg", dpi)



def plot_weather_lags(hourly: pd.DataFrame, target: str, out_dir: Path, dpi: int) -> Optional[Path]:
    """Check whether recent weather history is associated with current demand."""
    cols = hourly.columns
    candidates = [
        find_column(cols, exact=["Temperature (°C)", "Temperature", "Air Temperature"],
                    contains_any=["temperature"], exclude=["solar panel", "battery"]),
        find_column(cols, exact=["Humidity (%)", "Humidity", "Relative Humidity"], contains_any=["humidity"]),
        find_column(cols, exact=["Dew Point (°C)", "Dew Point"], contains_all=["dew", "point"]),
        find_column(cols, exact=["Wind Speed (m/s)", "Wind Speed"], contains_all=["wind", "speed"]),
    ]
    candidates = list(dict.fromkeys([c for c in candidates if c]))
    if not candidates or hourly[target].notna().sum() < 100:
        return None
    lags = [0, 1, 3, 6, 12, 24, 48]
    result = {}
    for col in candidates:
        vals = []
        for lag in lags:
            vals.append(spearman_corr(hourly[col].shift(lag), hourly[target])[0])
        result[col] = vals
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for col, vals in result.items():
        ax.plot(lags, vals, marker="o", linewidth=1.6, label=col)
    ax.set_title("Association of recent weather with current electricity demand")
    ax.set_xlabel("Weather observation lead into current demand (hours; 0 = same hour)")
    ax.set_ylabel("Spearman correlation")
    ax.set_xticks(lags)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    add_note(ax, "Lagged associations are exploratory and do not establish causal response or day-ahead forecast availability.")
    return save_jpg(fig, out_dir, "17_weather_lag_relationships.jpg", dpi)

def diagnostic_report(frame: pd.DataFrame, target: str, timestamp_col: str,
                      ts: pd.Series, hourly: pd.DataFrame, args: argparse.Namespace,
                      out_dir: Path, correlations: pd.DataFrame,
                      generated: list[Path]) -> Path:
    report: list[str] = []
    report.append("ELECTRICITY DEMAND FORECASTING — EDA DIAGNOSTIC REPORT")
    report.append("=" * 66)
    report.append(f"Input: {args.input.resolve()}")
    report.append(f"Rows: {len(frame):,}; columns: {len(frame.columns):,}")
    report.append(f"Selected target: {target}")
    report.append(f"Timestamp column: {timestamp_col}; calendar timezone: {args.timezone}")
    report.append(f"Target duplicate-timestamp aggregation: {args.duplicate_target_agg}")
    report.append(f"Hourly aggregation: {args.hourly_target_agg}")
    report.append("")

    valid_ts = ts.dropna()
    report.append("TIME-AXIS AUDIT")
    report.append(f"Unparseable timestamps: {int(ts.isna().sum()):,} ({100 * ts.isna().mean():.3f}%).")
    if len(valid_ts):
        report.append(f"Parsed range: {valid_ts.min()} to {valid_ts.max()}.")
        dup_count = int(valid_ts.duplicated(keep=False).sum())
        unique_count = int(valid_ts.nunique())
        report.append(f"Rows participating in duplicate timestamps: {dup_count:,}; unique timestamps: {unique_count:,}.")
        counts = valid_ts.value_counts()
        report.append(f"Maximum rows at one timestamp: {int(counts.max()):,}.")
        diffs = valid_ts.drop_duplicates().sort_values().diff().dropna().dt.total_seconds() / 60
        if len(diffs):
            report.append(f"Median interval between unique timestamps: {float(diffs.median()):.2f} minutes; "
                          f"most common intervals (minutes): {diffs.value_counts().head(5).to_dict()}.")
        if len(hourly.index):
            full_idx = pd.date_range(hourly.index.min(), hourly.index.max(), freq="1h", tz=hourly.index.tz)
            missing_hours = len(full_idx.difference(hourly.index)) + int(hourly[target].isna().sum())
            report.append(f"Hourly index length: {len(hourly):,}; missing target hours: {int(hourly[target].isna().sum()):,}.")
    report.append("")

    check_calendar_consistency(frame, timestamp_col, ts, report)
    target_definition_audit(frame, target, timestamp_col, report)

    y = numeric_column(frame, target)
    report.append("TARGET DISTRIBUTION / QUALITY")
    report.append(f"Non-numeric or missing target rows: {int(y.isna().sum()):,} ({100*y.isna().mean():.3f}%).")
    if y.notna().any():
        q = y.quantile([0, .001, .01, .5, .99, .999, 1])
        report.append("Target quantiles: " + "; ".join(f"{k:.3%}={format_num(v)}" for k, v in q.items()) + ".")
        report.append(f"Negative target values: {int((y < 0).sum()):,} ({100*(y < 0).mean():.3f}%).")
        report.append(f"Zero target values: {int((y == 0).sum()):,} ({100*(y == 0).mean():.3f}%).")
    report.append("")

    report.append("POTENTIAL INPUT AVAILABILITY / LEAKAGE REVIEW")
    flagged = [(c, classify_leakage(c)) for c in frame.columns if classify_leakage(c)]
    if flagged:
        for c, reason in flagged:
            report.append(f"{c}: {reason}.")
    else:
        report.append("No name-based leakage flags triggered. This does not certify forecast-time availability.")
    report.append("Weather observations are not interchangeable with weather forecasts: for day-ahead prediction, only weather forecasts available at the forecast issue time should be used.")
    report.append("Other measured telemetry, occupancy, mobility, PV/wind output, and dispatch fields also require timestamp/availability audits.")
    report.append("")

    report.append("NUMERIC FEATURE ASSOCIATION SCREEN")
    if not correlations.empty:
        for _, row in correlations.head(20).iterrows():
            warning_text = f" [REVIEW: {row['availability_warning']}]" if row["availability_warning"] else ""
            report.append(f"{row['feature']}: Spearman rho={row['spearman_rho']:.3f}, n={int(row['n']):,}{warning_text}.")
    else:
        report.append("No numeric feature associations could be computed with sufficient paired observations.")
    report.append("These are marginal rank associations at the hourly frequency, not causal effects or out-of-sample predictive values.")
    report.append("")

    report.append("POSSIBLE DATA-RANGE FLAGS (SCREENING ONLY; NO ROWS AUTOMATICALLY REMOVED)")
    range_rules = [
        (r"^temperature|air temperature|dry bulb", lambda s: (s < -60) | (s > 60), "temperature outside -60 to 60 °C; check unit/site plausibility"),
        (r"humidity", lambda s: (s < 0) | (s > 100), "relative humidity outside 0–100%"),
        (r"wind speed", lambda s: (s < 0) | (s > 60), "wind speed outside 0–60 m/s; check sensor/unit"),
        (r"solar irradiance", lambda s: (s < 0) | (s > 1500), "solar irradiance above 1,500 W/m²; check units/spikes"),
        (r"wind direction", lambda s: (s < 0) | (s > 360), "wind direction outside 0–360 degrees"),
    ]
    for col in frame.select_dtypes(include=[np.number]).columns:
        name = norm_name(col)
        for pattern, rule, description in range_rules:
            if re.search(pattern, name):
                vals = numeric_column(frame, col)
                flagged_n = int(rule(vals).fillna(False).sum())
                if flagged_n:
                    report.append(f"{col}: {flagged_n:,} values flagged ({description}).")
                break
    report.append("")

    report.append("PLOTS WRITTEN")
    if generated:
        for path in generated:
            report.append(f"- {path.name}")
    else:
        report.append("No plots met the minimum-data requirements.")
    report.append("")
    report.append("INTERPRETATION GUARDRAILS")
    report.append("1. Timestamp-derived hour/day/month fields are used for plotting; compare source calendar columns against them before trusting encoded features.")
    report.append("2. Duplicate timestamps require a domain decision: mean is a safe default for repeated measurements, while sum is correct only for additive, non-overlapping components.")
    report.append("3. The dataset profile suggests sub-hourly observations. For kW, averaging half-hour readings is a reasonable hourly load estimate; for interval energy (kWh), aggregation rules differ.")
    report.append("4. A single global time series is produced after collapsing duplicate timestamps. If records represent independently additive regions/meters, define the intended aggregation or model separate series.")
    report.append("5. A four-year history provides several annual cycles but only a few realizations of each annual holiday/seasonal configuration.")

    report_path = out_dir / "eda_diagnostic_report.txt"
    report_path.write_text("\n".join(report), encoding="utf-8")
    return report_path


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.dpi < 100:
        warnings.warn("DPI below 100 may produce low-resolution JPGs.")

    frame = load_csv(args.input, args.encoding, args.delimiter)
    if frame.empty:
        raise ValueError("The CSV contains no data rows.")

    ts_col = args.timestamp_col or find_column(frame.columns, exact=TIMESTAMP_CANDIDATES)
    if ts_col is None or ts_col not in frame.columns:
        raise ValueError(f"Could not identify timestamp column. Available columns: {list(frame.columns)}")

    target = args.target if args.target in frame.columns else None
    if target is None and args.target == "Electricity Load":
        for candidate in TARGET_CANDIDATES:
            if candidate in frame.columns:
                target = candidate
                break
    if target is None:
        likely = [c for c in frame.columns if "load" in norm_name(c) or "demand" in norm_name(c)]
        raise ValueError(f"Target column '{args.target}' not found. Load-like columns: {likely}")

    # Parse to UTC first (naive timestamps are interpreted as UTC), then convert for calendar interpretation.
    parsed_ts = pd.to_datetime(frame[ts_col], errors="coerce", utc=True)
    try:
        parsed_ts = parsed_ts.dt.tz_convert(args.timezone)
    except Exception as exc:
        raise ValueError(f"Invalid --timezone '{args.timezone}': {exc}") from exc
    frame["__parsed_timestamp"] = parsed_ts
    frame["__target_numeric"] = numeric_column(frame, target).astype("float32")

    # Convert numeric-like fields to float32 for lower memory use; leave identifiers/categories untouched.
    for col in frame.columns:
        if col in {ts_col, "__parsed_timestamp"}:
            continue
        if pd.api.types.is_numeric_dtype(frame[col]):
            frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float32")
        elif frame[col].dtype == object and col not in {"__target_numeric"}:
            # Avoid coercing text categories; only convert a column if almost all non-empty values parse numerically.
            converted = pd.to_numeric(frame[col], errors="coerce")
            nonempty = frame[col].notna().sum()
            if nonempty and converted.notna().sum() / nonempty >= 0.98:
                frame[col] = converted.astype("float32")

    valid = frame["__parsed_timestamp"].notna() & frame["__target_numeric"].notna()
    if not valid.any():
        raise ValueError("No rows have both a valid timestamp and numeric target value.")

    # Row-level data are retained for categorical/sector comparisons.
    work = frame.loc[valid].copy()
    target_num = "__target_numeric"
    numeric_cols = [c for c in work.select_dtypes(include=[np.number]).columns if c not in {target_num, target}]
    # The target is added under a private stable name to avoid modifying source columns.
    numeric_for_time = work[numeric_cols].copy()
    numeric_for_time[target_num] = work[target_num].to_numpy(dtype="float32")
    numeric_for_time["__ts"] = work["__parsed_timestamp"].to_numpy()

    agg_map = {c: "mean" for c in numeric_cols}
    agg_map[target_num] = args.duplicate_target_agg
    at_timestamp = numeric_for_time.groupby("__ts", sort=True).agg(agg_map)

    # Average (or sum/median, as explicitly selected) the sub-hour observations into hourly demand.
    hourly_agg = args.hourly_target_agg
    hourly = at_timestamp.resample("1h").agg({c: (hourly_agg if c == target_num else "mean")
                                               for c in at_timestamp.columns})
    hourly = hourly.rename(columns={target_num: target})
    hourly.index.name = "Timestamp"

    # For holiday flags use max within an hour so any flagged sub-hour row marks the hour as holiday.
    holiday_col = find_column(frame.columns, exact=["Is Holiday", "Holiday", "Public Holiday"], contains_any=["holiday"])
    if holiday_col and holiday_col in at_timestamp.columns:
        hourly[holiday_col] = at_timestamp[holiday_col].resample("1h").max().reindex(hourly.index)

    generated: list[Path] = []
    p = plot_load_over_time(hourly, target, args.output_dir, args.dpi)
    if p:
        generated.append(p)
    generated.extend(plot_calendar_profiles(hourly, target, holiday_col, args.output_dir, args.dpi))
    generated.extend(plot_weather(hourly, target, args.output_dir, args.dpi,
                                  args.max_scatter_points, args.min_bin_count))
    generated.extend(plot_sector_and_group_profiles(work, ts_col, target, args.output_dir, args.dpi))
    feature_plots, correlations = plot_feature_associations(hourly, target, args.output_dir,
                                                            args.dpi, args.min_bin_count)
    generated.extend(feature_plots)
    p = plot_lag_structure(hourly, target, args.output_dir, args.dpi)
    if p:
        generated.append(p)
    p = plot_weather_lags(hourly, target, args.output_dir, args.dpi)
    if p:
        generated.append(p)

    # Preserve the full numeric association screen for inspection/reproducibility.
    if not correlations.empty:
        correlations.drop(columns=["abs_rho"], errors="ignore").to_csv(
            args.output_dir / "feature_association_screen.csv", index=False, encoding="utf-8")

    # Write a compact column inventory and a diagnostic report.
    columns_path = args.output_dir / "column_inventory.txt"
    columns_path.write_text("\n".join(f"{c}\t{frame[c].dtype}" for c in frame.columns if not c.startswith("__")),
                            encoding="utf-8")
    report_path = diagnostic_report(frame, target, ts_col, frame["__parsed_timestamp"],
                                    hourly, args, args.output_dir, correlations, generated)

    print("EDA complete.")
    print(f"Rows: {len(frame):,}; parsed timestamps: {frame['__parsed_timestamp'].notna().sum():,}; "
          f"unique timestamps: {frame['__parsed_timestamp'].nunique():,}.")
    print(f"Target: {target}; hourly rows: {len(hourly):,}; valid hourly targets: {hourly[target].notna().sum():,}.")
    print(f"Plots: {len(generated)} JPG files saved to: {args.output_dir.resolve()}")
    print(f"Report: {report_path.resolve()}")
    print(f"Column inventory: {columns_path.resolve()}")
    print("Review eda_diagnostic_report.txt before selecting forecasting features.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
