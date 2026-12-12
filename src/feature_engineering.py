import numpy as np
import pandas as pd


CLASSIFIER_NUMERIC_FEATURES = [
    "year",
    "month",
    "day",
    "day_of_week",
    "dep_hour",
    "dep_minute",
    "arr_hour",
    "arr_minute",
    "crs_elapsed_time",
    "distance",
]

CLASSIFIER_CATEGORICAL_FEATURES = [
    "op_unique_carrier",
    "origin",
    "origin_state_nm",
    "dest",
    "dest_state_nm",
]

CLASSIFIER_FEATURES = (
    CLASSIFIER_NUMERIC_FEATURES + CLASSIFIER_CATEGORICAL_FEATURES
)


def engineer_features(df):

    df = df.copy()

    # Converts date column
    df["fl_date"] = pd.to_datetime(df["fl_date"])

    # Date features
    df["year"] = df["fl_date"].dt.year
    df["month"] = df["fl_date"].dt.month
    df["day_of_month"] = df["fl_date"].dt.day
    df["day_of_week"] = df["fl_date"].dt.dayofweek + 1

    # Departure time
    df["dep_hour"] = df["crs_dep_time"] // 100
    df["dep_minute"] = df["crs_dep_time"] % 100

    # Arrival time
    df["arr_hour"] = df["crs_arr_time"] // 100
    df["arr_minute"] = df["crs_arr_time"] % 100

    # Peak hour
    df["is_peak_hour"] = (
        ((df["dep_hour"] >= 7) & (df["dep_hour"] <= 10))
        |
        ((df["dep_hour"] >= 17) & (df["dep_hour"] <= 20))
    ).astype(int)

    return df


def prepare_classifier_features(df):
    dates = pd.to_datetime(df["fl_date"], errors="coerce")
    features = pd.DataFrame(index=df.index)
    features["year"] = dates.dt.year
    features["month"] = dates.dt.month
    features["day"] = dates.dt.day
    features["day_of_week"] = dates.dt.dayofweek

    departure = pd.to_numeric(df["crs_dep_time"], errors="coerce")
    arrival = pd.to_numeric(df["crs_arr_time"], errors="coerce")
    features["dep_hour"] = np.floor(departure / 100)
    features["dep_minute"] = departure % 100
    features["arr_hour"] = np.floor(arrival / 100)
    features["arr_minute"] = arrival % 100
    features["crs_elapsed_time"] = pd.to_numeric(
        df["crs_elapsed_time"],
        errors="coerce",
    )
    features["distance"] = pd.to_numeric(df["distance"], errors="coerce")

    for column in CLASSIFIER_CATEGORICAL_FEATURES:
        features[column] = df[column].astype("category")
    for column in CLASSIFIER_NUMERIC_FEATURES:
        features[column] = features[column].astype("float32")

    return features[CLASSIFIER_FEATURES]