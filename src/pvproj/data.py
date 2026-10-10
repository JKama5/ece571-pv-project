"""Load the PV workbook into clean, consistently named DataFrames.

Every sheet has 11 rows per day (10:00 to 15:00 every 30 minutes) and no missing days.
The 3-year sheets for Davis, Huron, Santa Barbara and La Jolla are exactly the last three
years (2014-2016) of the matching 6-year sheets.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_XLSX = ROOT / "data" / "raw" / "pv_data.xlsx"
PROCESSED = ROOT / "data" / "processed"

# (city, span) -> sheet name in the workbook
SHEETS = {
    ("amherst", "3yr"): "Amhst 5hr-daily '18-'20",
    ("davis", "3yr"): "Davis 5hr-daily '14-'16",
    ("huron", "3yr"): "Huron 5hr-daily '14-'16",
    ("santa_barbara", "3yr"): "Snt.Barb 5hr-daily '14-'16",
    ("la_jolla", "3yr"): "LaJolla 5hr-daily '14-'16",
    ("davis", "6yr"): "Davis 5hr-daily '11-'16",
    ("huron", "6yr"): "Huron 5hr-daily '11-'16",
    ("santa_barbara", "6yr"): "Snt.Barb 5hr-daily '11-'16",
    ("la_jolla", "6yr"): "LaJolla 5hr-daily '11-'16",
}
CITIES = ["amherst", "davis", "huron", "santa_barbara", "la_jolla"]

# workbook column -> snake_case name used everywhere in the code
COLUMNS = {
    "Year": "year", "Month": "month", "Day": "day", "Hour": "hour", "Minute": "minute",
    "DHI": "dhi", "DNI": "dni", "GHI": "ghi",
    "Clearsky DHI": "cs_dhi", "Clearsky DNI": "cs_dni", "Clearsky GHI": "cs_ghi",
    "Cloud Type": "cloud_type", "Dew Point": "dew_point", "Solar Zenith Angle": "zenith",
    "Surface Albedo": "albedo", "Wind Speed": "wind_speed", "Precipitable Water": "precip_water",
    "Wind Direction": "wind_dir", "Relative Humidity": "rel_humidity", "Temperature": "temperature",
    "Pressure": "pressure", "Output Power": "power",
}
TARGET = "power"
STEPS_PER_DAY = 11


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.loc[:, list(COLUMNS)].rename(columns=COLUMNS)  # also drops Amherst's empty 23rd column
    df.insert(0, "timestamp", pd.to_datetime(df[["year", "month", "day", "hour", "minute"]]))
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["date"] = df["timestamp"].dt.normalize()
    df["step"] = df.groupby("date").cumcount()  # 0 = 10:00, ..., 10 = 15:00

    # Amherst has 4 missing power readings. Fill each by linear interpolation in time,
    # within its own day only, and keep a flag so these rows can be left out of test metrics.
    df["power_imputed"] = df[TARGET].isna()
    if df["power_imputed"].any():
        df[TARGET] = df.groupby("date")[TARGET].transform(
            lambda s: s.interpolate(limit_direction="both"))
    assert df[TARGET].notna().all(), "NaN left in the target after interpolation"
    return df


def build_cache() -> None:
    """Read the workbook once (slow) and save each sheet as a parquet file (fast)."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    book = pd.read_excel(RAW_XLSX, sheet_name=None)
    for (city, span), sheet in SHEETS.items():
        _clean(book[sheet]).to_parquet(PROCESSED / f"{city}_{span}.parquet", index=False)


def load(city: str, span: str = "3yr") -> pd.DataFrame:
    """Clean data for one city and span ('3yr' or '6yr'), sorted by time."""
    if (city, span) not in SHEETS:
        raise KeyError(f"no sheet for {city} {span}; options: {sorted(SHEETS)}")
    path = PROCESSED / f"{city}_{span}.parquet"
    if not path.exists():
        build_cache()
    return pd.read_parquet(path)
