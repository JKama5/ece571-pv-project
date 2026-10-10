"""Engineered features, label definitions and the named feature sets each problem uses."""
import numpy as np
import pandas as pd

# Every cloud-type code seen in any sheet (0 = clear). The one-hot columns use this fixed list,
# so a model trained on one city gets the same columns as every other city. Some codes never
# appear in some cities, and 5 and 11 never appear at all.
CLOUD_TYPES = list(range(13))

RAW_WEATHER = ["dhi", "dni", "ghi", "cs_dhi", "cs_dni", "cs_ghi", "dew_point", "zenith", "albedo",
               "wind_speed", "precip_water", "rel_humidity", "temperature", "pressure"]
TIME_ENC = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
WIND_ENC = ["wind_dir_sin", "wind_dir_cos"]
CLOUD_ONEHOT = [f"cloud_{c}" for c in CLOUD_TYPES]
LAGS = ["power_lag1", "power_lag2"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Clear-sky index: measured GHI as a fraction of the clear-sky GHI. Guard against a 0 denominator.
    df["csi"] = df["ghi"] / df["cs_ghi"].where(df["cs_ghi"] > 0)
    df["csi"] = df["csi"].fillna(0.0).clip(0, 1.5)

    # Periodic time: 23:59 and 00:00 (or Dec 31 and Jan 1) should be neighbours, so map them onto a circle.
    hour = df["hour"] + df["minute"] / 60
    doy = df["timestamp"].dt.dayofyear
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    # Wind direction is an angle too: 359 degrees and 1 degree are almost the same wind.
    df["wind_dir_sin"] = np.sin(np.deg2rad(df["wind_dir"]))
    df["wind_dir_cos"] = np.cos(np.deg2rad(df["wind_dir"]))

    # Cloud type is a category, not a number: one-hot it with the fixed code list.
    for c in CLOUD_TYPES:
        df[f"cloud_{c}"] = (df["cloud_type"] == c).astype(np.int8)

    # Power lags WITHIN the same day. There is a 19-hour gap between 15:00 and 10:00 the next day,
    # so "the previous row" at 10:00 is yesterday afternoon, not 30 minutes ago. Those lags are NaN.
    g = df.groupby("date")["power"]
    df["power_lag1"], df["power_lag2"] = g.shift(1), g.shift(2)
    return df


# ---------- labels ----------
SKY_CLASSES = ["overcast", "partly_cloudy", "clear"]  # 0, 1, 2


def sky_label(df: pd.DataFrame) -> pd.Series:
    """Problem 1a: overcast (k < 0.4), partly cloudy (0.4 <= k < 0.85), clear (k >= 0.85).
    k above 1 happens (cloud-edge brightening) and counts as clear."""
    return pd.Series(np.digitize(df["csi"], [0.4, 0.85]), index=df.index, name="sky")


def regime_thresholds(train_power: pd.Series) -> tuple[float, float]:
    """Problem 1b: tercile cut points for Low / Medium / High power. Compute these on the
    TRAINING rows of one city only; computing them on all rows would leak test information."""
    q1, q2 = train_power.quantile([1 / 3, 2 / 3])
    return float(q1), float(q2)


def regime_label(power: pd.Series, thresholds: tuple[float, float]) -> pd.Series:
    return pd.Series(np.digitize(power, thresholds), index=power.index, name="regime")


# ---------- feature sets ----------
def regression_features(lags: bool = False) -> list[str]:
    """Problem 2 inputs: all weather and irradiance columns plus engineered features.
    The raw year is left out on purpose: it can't generalize to unseen years or cities."""
    cols = RAW_WEATHER + ["csi"] + TIME_ENC + WIND_ENC + CLOUD_ONEHOT
    return cols + LAGS if lags else cols


def sky_features(strict: bool = True) -> list[str]:
    """Problem 1a inputs. GHI, clear-sky GHI and the clear-sky index define the label, so they are
    always removed. GHI is roughly DNI * cos(zenith) + DHI, so DHI and DNI nearly rebuild the
    label too, and strict=True removes them as well. Report both versions and discuss the difference."""
    leak = {"ghi", "cs_ghi", "csi"}
    if strict:
        leak |= {"dhi", "dni"}
    return [c for c in regression_features(lags=False) if c not in leak]
