import os

import numpy as np
import pandas as pd

from src.feature_engineering import prepare_classifier_features
from src.utils import load_object


RAW_FEATURE_COLUMNS = [
    "fl_date",
    "op_unique_carrier",
    "origin",
    "origin_state_nm",
    "dest",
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
    "origin_state_nm",
    "dest",
    "dest_state_nm",
]
NUMERIC_DTYPES = {
    "crs_dep_time": "float32",
    "crs_arr_time": "float32",
    "crs_elapsed_time": "float32",
    "distance": "float32",
}


class PredictPipeline:
    def __init__(self):
        self.model_path = os.path.join("artifacts", "model_clf.pkl")
        self.preprocessor_path = os.path.join(
            "artifacts",
            "preprocessor_clf.pkl",
        )

    def predict(self, features):
        if not isinstance(features, pd.DataFrame):
            raise ValueError("Flight features must be provided as a DataFrame.")
        if features.empty:
            raise ValueError("No flight features were provided.")
        if len(features) != 1:
            raise ValueError("Provide features for exactly one flight.")

        missing_columns = [
            column
            for column in RAW_FEATURE_COLUMNS
            if column not in features.columns
        ]
        if missing_columns:
            raise ValueError(
                "Missing required flight inputs: "
                + ", ".join(missing_columns)
            )

        model = load_object(self.model_path)
        preprocessor = load_object(self.preprocessor_path)
        if not hasattr(model, "named_steps") or "classifier" not in model.named_steps:
            raise ValueError(
                "The saved classification model does not contain a classifier."
            )

        prepared_features = prepare_classifier_features(features)
        encoded_features = preprocessor.transform(prepared_features)
        classifier = model.named_steps["classifier"]
        probabilities = classifier.predict_proba(encoded_features)
        classes = np.asarray(classifier.classes_)
        delayed_indices = np.flatnonzero(classes == 1)
        if delayed_indices.size != 1:
            raise ValueError(
                "The saved classifier does not have a delayed-flight class."
            )

        threshold = getattr(model, "decision_threshold_", None)
        if threshold is None or not 0 <= float(threshold) <= 1:
            raise ValueError(
                "The saved classifier has no valid decision threshold."
            )

        delay_probability = float(probabilities[0, delayed_indices[0]])
        return {
            "label": (
                "Likely delayed"
                if delay_probability >= float(threshold)
                else "Likely on time"
            ),
            "probability": delay_probability,
            "threshold": float(threshold),
        }


class CustomData:
    def __init__(
        self,
        fl_date,
        op_unique_carrier,
        origin,
        dest,
    ):
        self.fl_date = fl_date
        self.op_unique_carrier = op_unique_carrier
        self.origin = origin
        self.dest = dest

    def get_data_as_dataframe(self):
        dtypes = {
            column: "category"
            for column in CATEGORICAL_COLUMNS
        }
        dtypes.update(NUMERIC_DTYPES)

        for chunk in pd.read_csv(
            os.path.join("data", "flight_data_2024.csv"),
            usecols=RAW_FEATURE_COLUMNS,
            dtype=dtypes,
            chunksize=50_000,
        ):
            matches = chunk[
                (chunk["fl_date"] == self.fl_date)
                & (chunk["op_unique_carrier"] == self.op_unique_carrier)
                & (chunk["origin"] == self.origin)
                & (chunk["dest"] == self.dest)
            ]
            if not matches.empty:
                return matches.iloc[[0]]

        raise ValueError(
            "No scheduled flight matches the selected date, airline, and route."
        )
