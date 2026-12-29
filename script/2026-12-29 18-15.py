
import io
import re
import zipfile
from pathlib import Path

import pandas as pd
import requests
from tqdm.auto import tqdm


# ==================================================
# Configuration
# ==================================================

YEARS = 1

OUTPUT_DIR = Path("dataset/nyiso_data")

BASE_URL = "https://mis.nyiso.com/public/csv/pal/"

END_DATE = pd.Timestamp.today().normalize()
START_DATE = END_DATE - pd.DateOffset(years=YEARS)

REQUIRED_COLUMNS = {
    "Time Stamp",
    "Time Zone",
    "Name",
    "PTID",
    "Load",
}


# ==================================================
# Helper functions
# ==================================================

def safe_name(name):
    """Convert a region name into a safe filename."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")


def validate_zone_mapping(df, ptid_to_name, name_to_ptid):
    """Ensure every PTID and Name has a consistent mapping."""

    if df[["Name", "PTID"]].isna().any().any():
        raise ValueError("Missing Name or PTID values.")

    df["Name"] = df["Name"].astype("string").str.strip()

    ptids = pd.to_numeric(df["PTID"], errors="raise")

    if (ptids % 1 != 0).any():
        raise ValueError("Non-integer PTID encountered.")

    df["PTID"] = ptids.astype("int64")

    mapping = df[["PTID", "Name"]].drop_duplicates()

    if mapping["PTID"].duplicated().any():
        raise ValueError("One PTID maps to multiple region names.")

    if mapping["Name"].duplicated().any():
        raise ValueError("One region name maps to multiple PTIDs.")

    for ptid, name in mapping.itertuples(index=False, name=None):

        ptid = int(ptid)

        if ptid in ptid_to_name and ptid_to_name[ptid] != name:
            raise ValueError(f"PTID {ptid} changed its region name.")

        if name in name_to_ptid and name_to_ptid[name] != ptid:
            raise ValueError(f"Region {name} changed its PTID.")

        ptid_to_name[ptid] = name
        name_to_ptid[name] = ptid

    return df


# ==================================================
# Main downloader
# ==================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Remove previous output files from this script
    for old_file in OUTPUT_DIR.glob("zone_*.csv"):
        old_file.unlink()

    months = pd.date_range(
        start=START_DATE.replace(day=1),
        end=END_DATE.replace(day=1),
        freq="MS",
    )

    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0"
    })

    ptid_to_name = {}
    name_to_ptid = {}

    initialized = set()
    zone_rows = {}

    total_rows = 0

    # --------------------------------------------------
    # Download monthly archives
    # --------------------------------------------------

    with tqdm(
        months,
        desc="Downloading NYISO",
        unit="month",
    ) as progress:

        for month in progress:

            filename = f"{month:%Y%m}01pal_csv.zip"
            url = BASE_URL + filename

            response = session.get(url, timeout=90)

            if response.status_code == 404:
                progress.set_postfix_str(f"{filename}: not found")
                continue

            response.raise_for_status()

            # --------------------------------------------------
            # Read daily CSV files inside the ZIP archive
            # --------------------------------------------------

            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:

                daily_files = sorted(
                    member for member in archive.namelist()
                    if re.fullmatch(
                        r"\d{8}pal\.csv",
                        Path(member).name
                    )
                )

                for daily_file in daily_files:

                    # Extract date from filename
                    file_date = pd.to_datetime(
                        Path(daily_file).name[:8],
                        format="%Y%m%d",
                    )

                    if not START_DATE <= file_date <= END_DATE:
                        continue

                    with archive.open(daily_file) as file:
                        df = pd.read_csv(file)

                    df.columns = df.columns.str.strip()

                    missing = REQUIRED_COLUMNS - set(df.columns)

                    if missing:
                        raise ValueError(
                            f"{daily_file}: missing columns {missing}"
                        )

                    if df.empty:
                        continue

                    # Validate region identifiers
                    df = validate_zone_mapping(
                        df,
                        ptid_to_name,
                        name_to_ptid,
                    )

                    # --------------------------------------------------
                    # Split data by PTID and append to region files
                    # --------------------------------------------------

                    for ptid, region_df in df.groupby(
                        "PTID",
                        sort=False,
                    ):

                        ptid = int(ptid)
                        name = ptid_to_name[ptid]

                        filename = (
                            f"zone_{safe_name(name)}_{ptid}.csv"
                        )

                        output_file = OUTPUT_DIR / filename

                        # Write header only once per region
                        first_write = ptid not in initialized

                        region_df.to_csv(
                            output_file,
                            mode="w" if first_write else "a",
                            header=first_write,
                            index=False,
                        )

                        initialized.add(ptid)

                        rows = len(region_df)

                        zone_rows[ptid] = (
                            zone_rows.get(ptid, 0) + rows
                        )

                        total_rows += rows

            progress.set_postfix(
                month=month.strftime("%Y-%m"),
                regions=len(initialized),
                rows=f"{total_rows:,}",
            )

    # ==================================================
    # Summary
    # ==================================================

    print("\nDownload completed!")
    print(f"Date range: {START_DATE.date()} to {END_DATE.date()}")
    print(f"Total rows: {total_rows:,}")
    print(f"Regions downloaded: {len(initialized)}")
    print(f"Output directory: {OUTPUT_DIR.resolve()}")

    print("\nRegion summary:")

    for ptid, rows in sorted(
        zone_rows.items(),
        key=lambda item: ptid_to_name[item[0]],
    ):

        name = ptid_to_name[ptid]

        print(f"  {name:10s} | PTID: {ptid} | Rows: {rows:,}")

    session.close()


if __name__ == "__main__":
    main()
