from flask import Flask, request, render_template, jsonify

from src.pipeline.predict_pipeline import PredictPipeline, CustomData

import pandas as pd

app = Flask(__name__)

df = pd.read_csv("data/flight_data_2024.csv")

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
    "9E": "Endeavor Air"
}

@app.route("/")
def home():

    months = [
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
        (12, "Dec")
    ]
    days = list(range(1, 32))

    return render_template(
        "index.html",
        months=months,
        days=days
    )

@app.route("/get_airlines/<int:month>/<int:day>")
def get_airlines(month, day):

    date = f"2024-{month:02d}-{day:02d}"

    airlines = sorted(

        df[df["fl_date"] == date]["op_unique_carrier"]
        .dropna()
        .unique()

    )

    return jsonify([
        {
            "value": code,
            "label": airline_map.get(code, code)
        }
        for code in airlines
    ])

@app.route("/get_routes/<int:month>/<int:day>/<airline>")
def get_routes(month, day, airline):

    date = f"2024-{month:02d}-{day:02d}"

    routes = (
        df[
            (df["fl_date"] == date) &
            (df["op_unique_carrier"] == airline)
        ][
            [
                "origin",
                "dest",
                "origin_city_name",
                "dest_city_name"
            ]
        ]
        .drop_duplicates()
        .sort_values(["origin","dest"])
    )

    route_list = [

        {
            "value": f"{row.origin}|{row.dest}",
            "label": f"{row.origin_city_name} ({row.origin}) → {row.dest_city_name} ({row.dest})"
        }

        for row in routes.itertuples()

    ]

    return jsonify(route_list)


@app.route("/predict", methods=["POST"])
def predict():

    try:

        months = [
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
            (12, "Dec")
        ]
        days = list(range(1,32))

        month = int(request.form.get("month"))
        day = int(request.form.get("day"))

        fl_date = f"2024-{month:02d}-{day:02d}"

        route = request.form.get("route")

        if not route:
            raise Exception("Please select a route.")

        origin, dest = route.split("|")

        flight = (
            df[
                (df["origin"] == origin) &
                (df["dest"] == dest) &
                (df["op_unique_carrier"] == request.form.get("op_unique_carrier"))
            ]
            .drop_duplicates(subset=["origin","dest"])
            .iloc[0]
        )

        selected_airline = airline_map.get(
            request.form.get("op_unique_carrier"),
            request.form.get("op_unique_carrier")
        )

        selected_route = (
            f"{flight['origin_city_name']} ({origin}) → "
            f"{flight['dest_city_name']} ({dest})"
        )

        data = CustomData(

            fl_date=fl_date,

            op_unique_carrier=request.form.get("op_unique_carrier"),

            origin=origin,

            dest=dest

        )
        pred_df = data.get_data_as_dataframe()

        predictor = PredictPipeline()

        prediction = predictor.predict(pred_df)

        return render_template(
            "index.html",
            months=months,
            days=days,
            selected_month=month,
            selected_day=day,
            selected_airline=selected_airline,
            selected_route=selected_route,
            prediction=prediction[0]
        )

    except Exception as e:

        return str(e)


if __name__ == "__main__":
    app.run(debug=True)