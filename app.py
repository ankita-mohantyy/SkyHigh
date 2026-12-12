from datetime import date

from flask import Flask, jsonify, render_template, request
import pandas as pd

from src.pipeline.predict_pipeline import PredictPipeline


app = Flask(__name__)

DATA_PATH = "data/flight_data_2024.csv"
FLIGHT_COLUMNS = [
    "fl_date",
    "op_unique_carrier",
    "origin",
    "origin_city_name",
    "origin_state_nm",
    "dest",
    "dest_city_name",
    "dest_state_nm",
    "crs_dep_time",
    "crs_arr_time",
    "crs_elapsed_time",
    "distance",
]
CATEGORICAL_COLUMNS = [
    "fl_date",
    "op_unique_carrier",
    "origin",
    "origin_city_name",
    "origin_state_nm",
    "dest",
    "dest_city_name",
    "dest_state_nm",
]
FLIGHT_DTYPES = {
    **{column: "category" for column in CATEGORICAL_COLUMNS},
    "crs_dep_time": "float32",
    "crs_arr_time": "float32",
    "crs_elapsed_time": "float32",
    "distance": "float32",
}
df = pd.read_csv(DATA_PATH, usecols=FLIGHT_COLUMNS, dtype=FLIGHT_DTYPES)

airline_map = {
    "AA": "American Airlines",
    "AS": "Alaska Airlines",
    "B6": "JetBlue Airways",
    "DL": "Delta Air Lines",
    "F9": "Frontier Airlines",
    "G4": "Allegiant Air",
    "HA": "Hawaiian Airlines",
    "NK": "Spirit Airlines",
    "UA": "United Airlines",
    "WN": "Southwest Airlines",
    "MQ": "Envoy Air",
    "OH": "PSA Airlines",
    "OO": "SkyWest Airlines",
    "YX": "Republic Airways",
    "9E": "Endeavor Air",
}
MONTHS = [
    (1, "Jan"),
    (2, "Feb"),
    (3, "Mar"),
    (4, "Apr"),
    (5, "May"),
    (6, "Jun"),
    (7, "Jul"),
    (8, "Aug"),
    (9, "Sep"),
    (10, "Oct"),
    (11, "Nov"),
    (12, "Dec"),
]
DAYS = list(range(1, 32))


def valid_flight_date(month, day):
    try:
        return date(2024, int(month), int(day)).isoformat()
    except (TypeError, ValueError):
        return None


def render_home(
    error_message=None,
    prediction=None,
    selected_month=None,
    selected_day=None,
    selected_airline=None,
    selected_route=None,
):
    return render_template(
        "index.html",
        months=MONTHS,
        days=DAYS,
        error_message=error_message,
        prediction=prediction,
        selected_month=selected_month,
        selected_day=selected_day,
        selected_airline=selected_airline,
        selected_route=selected_route,
    )


@app.route("/")
def home():
    return render_home()


@app.route("/get_airlines/<int:month>/<int:day>")
def get_airlines(month, day):
    flight_date = valid_flight_date(month, day)
    if flight_date is None:
        return jsonify({"error": "Select a valid month and day."}), 400

    airlines = sorted(
        df.loc[df["fl_date"] == flight_date, "op_unique_carrier"]
        .dropna()
        .astype(str)
        .unique()
    )
    return jsonify(
        [
            {"value": code, "label": airline_map.get(code, code)}
            for code in airlines
        ]
    )


@app.route("/get_routes/<int:month>/<int:day>/<airline>")
def get_routes(month, day, airline):
    flight_date = valid_flight_date(month, day)
    if flight_date is None or not airline.strip():
        return jsonify({"error": "Select a valid date and airline."}), 400

    routes = (
        df.loc[
            (df["fl_date"] == flight_date)
            & (df["op_unique_carrier"] == airline),
            [
                "origin",
                "dest",
                "origin_city_name",
                "dest_city_name",
            ],
        ]
        .drop_duplicates(subset=["origin", "dest"])
        .sort_values(["origin", "dest"])
    )
    return jsonify(
        [
            {
                "value": f"{row.origin}|{row.dest}",
                "label": (
                    f"{row.origin_city_name} ({row.origin}) → "
                    f"{row.dest_city_name} ({row.dest})"
                ),
            }
            for row in routes.itertuples(index=False)
        ]
    )


@app.route("/predict", methods=["POST"])
def predict():
    month_value = request.form.get("month")
    day_value = request.form.get("day")
    flight_date = valid_flight_date(month_value, day_value)
    if flight_date is None:
        return (
            render_home(
                error_message="Please select a valid month and day.",
                selected_month=month_value,
                selected_day=day_value,
            ),
            400,
        )

    airline = (request.form.get("op_unique_carrier") or "").strip()
    if not airline:
        return (
            render_home(
                error_message="Please select an airline.",
                selected_month=int(month_value),
                selected_day=int(day_value),
            ),
            400,
        )

    route = (request.form.get("route") or "").strip()
    route_parts = route.split("|")
    if len(route_parts) != 2 or not all(part.strip() for part in route_parts):
        return (
            render_home(
                error_message="Please select a valid route.",
                selected_month=int(month_value),
                selected_day=int(day_value),
                selected_airline=airline_map.get(airline, airline),
            ),
            400,
        )
    origin, dest = (part.strip() for part in route_parts)

    matching_flights = df.loc[
        (df["fl_date"] == flight_date)
        & (df["op_unique_carrier"] == airline)
        & (df["origin"] == origin)
        & (df["dest"] == dest)
    ]
    if matching_flights.empty:
        return (
            render_home(
                error_message=(
                    "No scheduled flight matches that date, airline, and "
                    "route. Please choose from the available options."
                ),
                selected_month=int(month_value),
                selected_day=int(day_value),
                selected_airline=airline_map.get(airline, airline),
            ),
            400,
        )

    flight = matching_flights.iloc[[0]]
    flight_info = flight.iloc[0]
    prediction = PredictPipeline().predict(flight)
    selected_route = (
        f"{flight_info['origin_city_name']} ({origin}) → "
        f"{flight_info['dest_city_name']} ({dest})"
    )
    return render_home(
        prediction=prediction,
        selected_month=int(month_value),
        selected_day=int(day_value),
        selected_airline=airline_map.get(airline, airline),
        selected_route=selected_route,
    )


if __name__ == "__main__":
    app.run(debug=True)
