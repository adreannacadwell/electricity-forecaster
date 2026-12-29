from __future__ import annotations

import csv
import math
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CSV_FILE = Path("dataset/your_dataset.csv")
CSV_ENCODING = None
CSV_DELIMITER = None
CHUNK_SIZE = 10_000
ROW_SAMPLE_SIZE = 300
NUMERIC_SAMPLE_SIZE = 512
VALUE_SAMPLE_SIZE = 4
TOP_VALUES = 5
TOP_VALUE_TRACKING = 20
EXACT_FREQUENCY_LIMIT = 100
EXACT_DISTINCT_LIMIT = 1_000
HLL_PRECISION = 10
MAX_CORRELATION_COLUMNS = 30
MAX_CORRELATION_PAIRS = 12
MAX_PREVIEW_COLUMNS = 12
PREVIEW_ROWS = 5
RANDOM_SEED = 42
MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "nat"}
DATE_NAME_PATTERN = re.compile(r"(^|[_\s-])(date|datetime|time|timestamp|created|updated|modified|birth|joined)([_\s-]|$)|_at$", re.I)
DATE_VALUE_PATTERNS = (
    re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}"),
    re.compile(r"^\d{1,2}[-/]\d{1,2}[-/]\d{4}"),
    re.compile(r"^\d{4}-\d{2}$"),
)
IDENTIFIER_PATTERN = re.compile(r"(^id$|(^|[_\s-])id($|[_\s-])|uuid|guid|identifier|(^|[_\s-])(code|zip|postal|phone|sku|account|reference)([_\s-]|$))", re.I)
BOOLEAN_NAME_PATTERN = re.compile(r"(^is[_\s-]|^has[_\s-]|flag|active|enabled|valid|deleted|verified|success|boolean|binary|indicator)", re.I)
CATEGORICAL_NAME_PATTERN = re.compile(r"country|region|province|state|city|type|category|status|class|group|segment|level|department|industry|currency|language|priority", re.I)


def detect_encoding(path: Path) -> str:
    with path.open("rb") as handle:
        sample = handle.read(1_000_000)
    try:
        sample.decode("utf-8-sig")
        return "utf-8-sig"
    except UnicodeDecodeError:
        try:
            sample.decode("cp1252")
            return "cp1252"
        except UnicodeDecodeError:
            return "latin-1"


def detect_delimiter(path: Path, encoding: str) -> str:
    with path.open("r", encoding=encoding, errors="replace", newline="") as handle:
        sample = handle.read(65_536)
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def md_text(value: Any, limit: int = 140) -> str:
    text = str(value).replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text


def md_code(value: Any, limit: int = 100) -> str:
    text = md_text(value, limit).replace("`", "\\`")
    return f"`{text}`"


def format_number(value: float | int | None) -> str:
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return "—"
    number = float(value)
    if number == 0:
        return "0"
    if abs(number) >= 1_000_000_000 or abs(number) < 0.0001:
        return f"{number:.5g}"
    return f"{number:,.5g}"


def hll_estimate(registers: bytearray) -> int:
    size = len(registers)
    alpha = 0.7213 / (1.0 + 1.079 / size)
    estimate = alpha * size * size / sum(2.0 ** (-register) for register in registers)
    zero_registers = registers.count(0)
    if estimate <= 2.5 * size and zero_registers:
        estimate = size * math.log(size / zero_registers)
    return max(0, int(round(estimate)))


class FrequencyTracker:
    def __init__(self) -> None:
        self.exact: Counter[str] | None = Counter()
        self.candidates: dict[str, int] = {}
        self.errors: dict[str, int] = {}

    def add(self, value: str) -> None:
        if self.exact is not None:
            self.exact[value] += 1
            if len(self.exact) > EXACT_FREQUENCY_LIMIT:
                self.candidates = dict(self.exact.most_common(TOP_VALUE_TRACKING))
                self.errors = {key: 0 for key in self.candidates}
                self.exact = None
            return
        if value in self.candidates:
            self.candidates[value] += 1
        elif len(self.candidates) < TOP_VALUE_TRACKING:
            self.candidates[value] = 1
            self.errors[value] = 0
        else:
            smallest = min(self.candidates, key=self.candidates.get)
            count = self.candidates.pop(smallest)
            self.errors.pop(smallest, None)
            self.candidates[value] = count + 1
            self.errors[value] = count

    def top(self, limit: int = TOP_VALUES) -> list[tuple[str, int, int]]:
        source = self.exact if self.exact is not None else self.candidates
        ranked = sorted(source.items(), key=lambda item: (-item[1], item[0]))[:limit]
        if self.exact is not None:
            return [(value, count, 0) for value, count in ranked]
        return [(value, count, self.errors.get(value, 0)) for value, count in ranked]

    @property
    def is_exact(self) -> bool:
        return self.exact is not None

    def exact_values(self) -> set[str] | None:
        return set(self.exact) if self.exact is not None else None


@dataclass
class ColumnProfile:
    name: str
    date_candidate: bool = False
    missing: int = 0
    non_missing: int = 0
    numeric_parsed: int = 0
    numeric_finite: int = 0
    numeric_nonfinite: int = 0
    numeric_mean: float = 0.0
    numeric_m2: float = 0.0
    numeric_min: float | None = None
    numeric_max: float | None = None
    numeric_zero: int = 0
    numeric_negative: int = 0
    numeric_sample: list[float] = field(default_factory=list)
    numeric_seen: int = 0
    date_parsed: int = 0
    date_min: pd.Timestamp | None = None
    date_max: pd.Timestamp | None = None
    value_samples: list[str] = field(default_factory=list)
    frequencies: FrequencyTracker = field(default_factory=FrequencyTracker)
    distinct_hashes: set[int] | None = field(default_factory=set)
    hll: bytearray = field(default_factory=lambda: bytearray(1 << HLL_PRECISION))
    replacement_characters: int = 0

    def add_distinct_hash(self, hashed: int) -> None:
        size = 1 << HLL_PRECISION
        index = hashed & (size - 1)
        remaining = hashed >> HLL_PRECISION
        rank = 64 - HLL_PRECISION - remaining.bit_length() + 1
        if rank > self.hll[index]:
            self.hll[index] = rank
        if self.distinct_hashes is not None:
            self.distinct_hashes.add(hashed)
            if len(self.distinct_hashes) > EXACT_DISTINCT_LIMIT:
                self.distinct_hashes = None

    def distinct_count(self) -> tuple[int, bool]:
        if self.distinct_hashes is not None:
            return len(self.distinct_hashes), True
        return hll_estimate(self.hll), False

    def add_numeric_values(self, values: np.ndarray, rng: random.Random) -> None:
        if values.size == 0:
            return
        previous_count = self.numeric_finite
        chunk_count = int(values.size)
        self.numeric_finite += chunk_count
        chunk_mean = float(np.mean(values, dtype=np.float64))
        centered = values - chunk_mean
        chunk_m2 = float(np.dot(centered, centered))
        combined_count = previous_count + chunk_count
        if previous_count == 0:
            self.numeric_mean = chunk_mean
            self.numeric_m2 = chunk_m2
        else:
            delta = chunk_mean - self.numeric_mean
            self.numeric_m2 += chunk_m2 + delta * delta * previous_count * chunk_count / combined_count
            self.numeric_mean += delta * chunk_count / combined_count
        chunk_min = float(np.min(values))
        chunk_max = float(np.max(values))
        self.numeric_min = chunk_min if self.numeric_min is None else min(self.numeric_min, chunk_min)
        self.numeric_max = chunk_max if self.numeric_max is None else max(self.numeric_max, chunk_max)
        self.numeric_zero += int(np.count_nonzero(values == 0))
        self.numeric_negative += int(np.count_nonzero(values < 0))
        for value in values:
            self.numeric_seen += 1
            if len(self.numeric_sample) < NUMERIC_SAMPLE_SIZE:
                self.numeric_sample.append(float(value))
            else:
                index = rng.randrange(self.numeric_seen)
                if index < NUMERIC_SAMPLE_SIZE:
                    self.numeric_sample[index] = float(value)

    def inferred_type(self) -> str:
        if self.non_missing == 0:
            return "empty"
        numeric_ratio = self.numeric_parsed / self.non_missing
        date_ratio = self.date_parsed / self.non_missing
        distinct, _ = self.distinct_count()
        if IDENTIFIER_PATTERN.search(self.name):
            return "identifier"
        if self.date_candidate and date_ratio >= 0.8:
            return "datetime"
        known_values = self.frequencies.exact_values()
        normalized = {value.casefold() for value in known_values} if known_values is not None else None
        boolean_values = {"true", "false", "yes", "no", "y", "n", "t", "f"}
        if normalized is not None and len(normalized) <= 2 and normalized and normalized.issubset(boolean_values):
            return "boolean"
        if CATEGORICAL_NAME_PATTERN.search(self.name) and distinct <= 1_000:
            return "categorical"
        if numeric_ratio >= 0.98:
            if normalized is not None and len(normalized) <= 2 and normalized.issubset({"0", "1"}) and BOOLEAN_NAME_PATTERN.search(self.name):
                return "boolean"
            return "numeric"
        if distinct <= 50 and distinct / max(self.non_missing, 1) <= 0.1:
            return "categorical"
        return "text"

    def numeric_summary(self) -> dict[str, float | None]:
        count = self.numeric_finite
        if count == 0:
            return {}
        sample = np.asarray(self.numeric_sample, dtype=np.float64)
        quantiles = np.quantile(sample, [0.05, 0.25, 0.5, 0.75, 0.95])
        std = math.sqrt(max(0.0, self.numeric_m2 / (count - 1))) if count > 1 else 0.0
        return {
            "mean": self.numeric_mean,
            "std": std,
            "q05": float(quantiles[0]),
            "q25": float(quantiles[1]),
            "median": float(quantiles[2]),
            "q75": float(quantiles[3]),
            "q95": float(quantiles[4]),
        }


def date_looks_plausible(name: str, values: list[str]) -> bool:
    if DATE_NAME_PATTERN.search(name):
        return True
    matches = sum(any(pattern.match(value.strip()) for pattern in DATE_VALUE_PATTERNS) for value in values[:30])
    return matches >= 2


def parse_datetime_values(values: pd.Series) -> pd.Series:
    try:
        parsed = pd.to_datetime(values, format="mixed", errors="coerce", utc=True, dayfirst=False)
        if parsed.notna().any() or values.empty:
            return parsed
    except (TypeError, ValueError):
        pass
    formats = (
        "%Y-%m-%dT%H:%M:%S.%f%z",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%d %H:%M:%S.%f%z",
        "%Y-%m-%d %H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d",
        "%m/%d/%Y %H:%M:%S",
        "%m/%d/%Y",
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y",
        "%Y-%m",
    )
    parsed = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns, UTC]")
    for date_format in formats:
        remaining = parsed.isna() & values.notna()
        if not remaining.any():
            break
        converted = pd.to_datetime(values.loc[remaining], format=date_format, errors="coerce", utc=True)
        parsed.loc[remaining] = converted
    return parsed


def initialize_profiles(chunk: pd.DataFrame) -> dict[str, ColumnProfile]:
    profiles: dict[str, ColumnProfile] = {}
    for name in chunk.columns:
        series = chunk[name].astype("string").str.strip()
        mask = ~series.str.casefold().isin(MISSING_TOKENS)
        examples = series[mask].head(30).astype(str).tolist()
        profiles[str(name)] = ColumnProfile(name=str(name), date_candidate=date_looks_plausible(str(name), examples))
    return profiles


def process_chunk(
    chunk: pd.DataFrame,
    profiles: dict[str, ColumnProfile],
    rng: random.Random,
    row_sample: list[tuple[str, ...]],
    rows_seen: int,
) -> int:
    for name in chunk.columns:
        profile = profiles[str(name)]
        series = chunk[name].astype("string").str.strip()
        missing_mask = series.str.casefold().isin(MISSING_TOKENS)
        valid = series[~missing_mask]
        profile.missing += int(missing_mask.sum())
        profile.non_missing += len(valid)
        for raw_value in valid:
            value = str(raw_value)
            if len(profile.value_samples) < VALUE_SAMPLE_SIZE and value not in profile.value_samples:
                profile.value_samples.append(value)
            profile.frequencies.add(value)
            profile.add_distinct_hash(hash(value) & ((1 << 64) - 1))
            profile.replacement_characters += value.count("\ufffd")
        numeric = pd.to_numeric(valid, errors="coerce")
        parsed_mask = numeric.notna()
        profile.numeric_parsed += int(parsed_mask.sum())
        if parsed_mask.any():
            numeric_values = numeric[parsed_mask].to_numpy(dtype=np.float64, na_value=np.nan)
            finite_values = numeric_values[np.isfinite(numeric_values)]
            profile.numeric_nonfinite += int(numeric_values.size - finite_values.size)
            profile.add_numeric_values(finite_values, rng)
        if profile.date_candidate and len(valid):
            parsed_dates = parse_datetime_values(valid)
            valid_dates = parsed_dates.dropna()
            profile.date_parsed += len(valid_dates)
            if len(valid_dates):
                chunk_min = valid_dates.min()
                chunk_max = valid_dates.max()
                profile.date_min = chunk_min if profile.date_min is None else min(profile.date_min, chunk_min)
                profile.date_max = chunk_max if profile.date_max is None else max(profile.date_max, chunk_max)
    for row in chunk.itertuples(index=False, name=None):
        rows_seen += 1
        clean_row = tuple("" if pd.isna(value) else str(value) for value in row)
        if len(row_sample) < ROW_SAMPLE_SIZE:
            row_sample.append(clean_row)
        else:
            index = rng.randrange(rows_seen)
            if index < ROW_SAMPLE_SIZE:
                row_sample[index] = clean_row
    return rows_seen


def correlation_summary(
    columns: list[str],
    profiles: dict[str, ColumnProfile],
    row_sample: list[tuple[str, ...]],
) -> tuple[list[tuple[str, str, float, int]], list[str]]:
    numeric_columns = [name for name in columns if profiles[name].inferred_type() == "numeric"]
    if len(numeric_columns) < 2 or len(row_sample) < 10:
        return [], []
    ranked = sorted(
        numeric_columns,
        key=lambda name: profiles[name].numeric_m2 / max(profiles[name].numeric_finite - 1, 1),
        reverse=True,
    )
    selected = ranked[:MAX_CORRELATION_COLUMNS]
    frame = pd.DataFrame.from_records(row_sample, columns=columns)
    numeric_frame = pd.DataFrame({name: pd.to_numeric(frame[name], errors="coerce") for name in selected})
    correlation = numeric_frame.corr(min_periods=max(10, int(len(frame) * 0.1)))
    presence = numeric_frame.notna().astype(np.int32)
    observed = presence.T.dot(presence)
    pairs: list[tuple[str, str, float, int]] = []
    for index, left in enumerate(selected):
        for right in selected[index + 1:]:
            value = correlation.loc[left, right]
            if pd.notna(value):
                pairs.append((left, right, float(value), int(observed.loc[left, right])))
    pairs.sort(key=lambda item: abs(item[2]), reverse=True)
    return pairs[:MAX_CORRELATION_PAIRS], selected


def concise_column_summary(profile: ColumnProfile, role: str) -> str:
    if role == "numeric":
        summary = profile.numeric_summary()
        if not summary:
            return "No finite numeric values"
        return (
            f"min {format_number(profile.numeric_min)}; max {format_number(profile.numeric_max)}; "
            f"mean {format_number(summary['mean'])}; median≈{format_number(summary['median'])}; "
            f"SD {format_number(summary['std'])}"
        )
    if role == "datetime":
        if profile.date_min is not None and profile.date_max is not None:
            return f"{profile.date_min.isoformat()} → {profile.date_max.isoformat()}"
        return "No dates parsed"
    if role in {"categorical", "boolean"}:
        top = profile.frequencies.top()
        if not top:
            return "No representative values"
        if profile.frequencies.is_exact:
            return "; ".join(f"{md_text(value, 35)} ({count:,})" for value, count, _ in top)
        return "; ".join(f"{md_text(value, 35)} (≈{count:,})" for value, count, _ in top)
    if role == "identifier":
        return "Identifier-like; inspect examples"
    if role == "empty":
        return "All values missing"
    return "High-cardinality or free text"


def build_markdown(
    path: Path,
    encoding: str,
    delimiter: str,
    columns: list[str],
    profiles: dict[str, ColumnProfile],
    row_sample: list[tuple[str, ...]],
    total_rows: int,
    file_size: int,
) -> str:
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    types = {name: profiles[name].inferred_type() for name in columns}
    type_counts = Counter(types.values())
    missing_columns = sorted(
        ((name, profiles[name].missing / max(total_rows, 1)) for name in columns if profiles[name].missing),
        key=lambda item: item[1],
        reverse=True,
    )
    constant_columns = [name for name in columns if profiles[name].non_missing and profiles[name].distinct_count()[0] == 1]
    numeric_columns = [name for name in columns if types[name] == "numeric"]
    date_columns = [name for name in columns if types[name] == "datetime"]
    categorical_columns = [name for name in columns if types[name] in {"categorical", "boolean"}]
    identifier_columns = [name for name in columns if types[name] == "identifier"]
    correlation_pairs, correlation_columns = correlation_summary(columns, profiles, row_sample)
    high_missing = [(name, ratio) for name, ratio in missing_columns if ratio >= 0.5]
    parse_issue_columns = [
        name for name in numeric_columns
        if profiles[name].non_missing and profiles[name].numeric_parsed / profiles[name].non_missing < 0.98
    ]
    lines = [
        f"# CSV profile: {md_code(path.name)}",
        "",
        "## Overview",
        "",
        f"{total_rows:,} rows × {len(columns):,} columns; {file_size / (1024 * 1024):.2f} MiB; {md_code(encoding)}; delimiter {md_code(repr(delimiter))}.",
        f"Generated {generated}. Processed in chunks of {CHUNK_SIZE:,} rows; full-file data was not retained in memory.",
        "",
        "| Inferred role | Columns |",
        "|---|---:|",
    ]
    for role, count in sorted(type_counts.items()):
        lines.append(f"| {role} | {count:,} |")
    lines.extend(["", "## Key findings", ""])
    findings: list[str] = []
    if missing_columns:
        top_missing = ", ".join(f"{md_code(name, 45)} {ratio * 100:.1f}%" for name, ratio in missing_columns[:8])
        findings.append(f"Missing values: {top_missing}{' …' if len(missing_columns) > 8 else ''}.")
    else:
        findings.append("No missing values detected under the configured missing-token rules.")
    if high_missing:
        findings.append(f"Columns at least 50% missing: {', '.join(md_code(name, 45) for name, _ in high_missing[:8])}{' …' if len(high_missing) > 8 else ''}.")
    if constant_columns:
        findings.append(f"Constant columns: {', '.join(md_code(name, 45) for name in constant_columns[:8])}{' …' if len(constant_columns) > 8 else ''}.")
    if parse_issue_columns:
        findings.append(f"Potentially mixed or malformed numeric columns: {', '.join(md_code(name, 45) for name in parse_issue_columns[:8])}{' …' if len(parse_issue_columns) > 8 else ''}.")
    if identifier_columns:
        findings.append(f"Identifier-like columns: {', '.join(md_code(name, 45) for name in identifier_columns[:8])}{' …' if len(identifier_columns) > 8 else ''}.")
    replacement_total = sum(profile.replacement_characters for profile in profiles.values())
    if replacement_total:
        findings.append(f"Possible decoding replacements (U+FFFD): {replacement_total:,}.")
    lines.extend(f"- {finding}" for finding in findings)

    lines.extend([
        "",
        "## Column profiles",
        "",
        "Each row summarizes one column. Numeric means and standard deviations use all finite numeric values; quantiles are sampled. Distinct counts are exact up to the configured threshold and estimated above it.",
        "",
        "| Column | Role | Missing | Distinct | Summary / frequent values | Examples |",
        "|---|---|---:|---:|---|---|",
    ])
    for name in columns:
        profile = profiles[name]
        distinct, exact = profile.distinct_count()
        missing_pct = profile.missing / max(total_rows, 1) * 100
        examples = ", ".join(md_code(value, 32) for value in profile.value_samples[:3]) or "—"
        summary = concise_column_summary(profile, types[name])
        distinct_label = f"{distinct:,}" if exact else f"≈{distinct:,}"
        lines.append(
            f"| {md_code(name, 55)} | {types[name]} | {profile.missing:,} ({missing_pct:.1f}%) | "
            f"{distinct_label} | {md_text(summary, 145)} | {examples} |"
        )

    lines.extend(["", "## Representative rows", ""])
    preview_columns = columns[:MAX_PREVIEW_COLUMNS]
    if row_sample and preview_columns:
        if len(columns) > len(preview_columns):
            lines.append(f"Showing {PREVIEW_ROWS} sampled rows and the first {len(preview_columns)} of {len(columns)} columns.")
        else:
            lines.append(f"Showing {PREVIEW_ROWS} sampled rows across all {len(columns)} columns.")
        lines.append("Rows are selected by reservoir sampling across the complete file.")
        lines.append("")
        lines.append("| " + " | ".join(md_code(name, 32) for name in preview_columns) + " |")
        lines.append("|" + "|".join("---" for _ in preview_columns) + "|")
        for row in row_sample[:PREVIEW_ROWS]:
            lines.append("| " + " | ".join(md_code(row[index], 55) for index in range(len(preview_columns))) + " |")
    else:
        lines.append("No data rows were available for sampling.")

    lines.extend(["", "## Numeric relationships", ""])
    if correlation_pairs:
        lines.append(
            f"Top sampled Pearson correlations from {len(row_sample):,} reservoir-sampled rows and "
            f"{len(correlation_columns)} selected numeric columns. Exploratory associations, not causal evidence."
        )
        lines.append("")
        lines.append("| Column A | Column B | r | Paired rows |")
        lines.append("|---|---|---:|---:|")
        for left, right, value, count in correlation_pairs:
            lines.append(f"| {md_code(left, 42)} | {md_code(right, 42)} | {value:.3f} | {count:,} |")
    else:
        lines.append("Not enough sampled numeric data to estimate correlations.")

    lines.extend([
        "",
        "## Interpretation notes",
        "",
        f"- Streaming design: chunk size {CHUNK_SIZE:,}; bounded row sample {ROW_SAMPLE_SIZE:,}; bounded numeric sample {NUMERIC_SAMPLE_SIZE:,} per numeric column.",
        "- Row counts, missing counts, distinct estimates, numeric means/standard deviations/ranges, and date ranges are accumulated over the full file.",
        "- Numeric quantiles and correlations are approximate because they use bounded random samples.",
        f"- Distinct counts are exact through {EXACT_DISTINCT_LIMIT:,} values per column; higher-cardinality counts use HyperLogLog estimates.",
        f"- Frequent values are exact through {EXACT_FREQUENCY_LIMIT} distinct values; otherwise they use approximate SpaceSaving estimates.",
        f"- Missing tokens, matched case-insensitively: {', '.join(md_code(token) for token in sorted(MISSING_TOKENS))}.",
        "- Datetimes are parsed with pandas' explicit mixed-format mode; ambiguous numeric dates use month-first interpretation, and parsed timestamps are reported in UTC.",
        "- Column roles are heuristic. Confirm identifier, categorical, boolean, and datetime classifications using domain knowledge.",
        "- Numeric parsing does not automatically normalize currency symbols, thousands separators, or locale-specific decimal marks.",
        "- Representative rows are illustrative only. Use the original CSV for exact row-level questions or calculations.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    path = CSV_FILE.expanduser()
    if not path.is_file():
        print(f"CSV file not found: {path}", file=sys.stderr)
        return 1
    if path.suffix.lower() not in {".csv", ".txt"}:
        print(f"Warning: expected a .csv file, received {path.suffix or 'a file without an extension'}.", file=sys.stderr)
    output_path = path.with_name(f"{path.stem}_profile.md")
    encoding = CSV_ENCODING or detect_encoding(path)
    delimiter = CSV_DELIMITER or detect_delimiter(path, encoding)
    rng = random.Random(RANDOM_SEED)
    profiles: dict[str, ColumnProfile] = {}
    row_sample: list[tuple[str, ...]] = []
    rows_seen = 0
    columns: list[str] = []
    try:
        reader = pd.read_csv(
            path,
            sep=delimiter,
            encoding=encoding,
            encoding_errors="replace",
            dtype="string",
            keep_default_na=False,
            na_filter=False,
            chunksize=CHUNK_SIZE,
            on_bad_lines="error",
            skip_blank_lines=False,
            low_memory=False,
        )
        for chunk in reader:
            if not profiles:
                columns = [str(column) for column in chunk.columns]
                profiles = initialize_profiles(chunk)
            rows_seen = process_chunk(chunk, profiles, rng, row_sample, rows_seen)
    except pd.errors.EmptyDataError:
        print("The CSV file is empty or has no readable header.", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"Could not profile the CSV file: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    if not profiles:
        try:
            header = pd.read_csv(
                path,
                sep=delimiter,
                encoding=encoding,
                encoding_errors="replace",
                dtype="string",
                keep_default_na=False,
                na_filter=False,
                nrows=0,
            )
            columns = [str(column) for column in header.columns]
            profiles = {
                name: ColumnProfile(name=name, date_candidate=bool(DATE_NAME_PATTERN.search(name)))
                for name in columns
            }
        except Exception as error:
            print(f"Could not read the CSV header: {type(error).__name__}: {error}", file=sys.stderr)
            return 1
    if not profiles:
        print("No columns were found in the CSV file.", file=sys.stderr)
        return 1
    report = build_markdown(
        path=path,
        encoding=encoding,
        delimiter=delimiter,
        columns=columns,
        profiles=profiles,
        row_sample=row_sample,
        total_rows=rows_seen,
        file_size=path.stat().st_size,
    )
    output_path.write_text(report, encoding="utf-8")
    print(f"Profile written to: {output_path.resolve()}")
    print(f"Rows: {rows_seen:,} | Columns: {len(columns):,} | Report size: {output_path.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
