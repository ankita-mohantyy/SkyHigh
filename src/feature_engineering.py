import pandas as pd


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