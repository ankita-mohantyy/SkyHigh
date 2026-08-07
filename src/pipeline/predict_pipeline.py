import os
import sys
import pandas as pd

from src.exception import CustomException
from src.utils import load_object
from src.feature_engineering import engineer_features

class PredictPipeline:

    def __init__(self):

        self.model_path = os.path.join(
            "artifacts",
            "model.pkl"
        )

        self.preprocessor_path = os.path.join(
            "artifacts",
            "preprocessor.pkl"
        )


    def predict(self, features):

        try:

            model = load_object(self.model_path)

            preprocessor = load_object(self.preprocessor_path)

            features = engineer_features(features)

            data_scaled = preprocessor.transform(features)

            prediction = model.predict(data_scaled)

            return prediction

        except Exception as e:
            raise CustomException(e, sys)


class CustomData:

    def __init__(
        self,
        fl_date,
        op_unique_carrier,
        origin,
        dest
    ):

        self.fl_date = fl_date
        self.op_unique_carrier = op_unique_carrier
        self.origin = origin
        self.dest = dest


    def get_data_as_dataframe(self):

        try:

            df = pd.read_csv("data/flight_data_2024.csv")

            flight = df[
                (df["fl_date"] == self.fl_date) &
                (df["op_unique_carrier"] == self.op_unique_carrier) &
                (df["origin"] == self.origin) &
                (df["dest"] == self.dest)
            ]

            if flight.empty:
                raise Exception("No matching flight found.")

            # Use the first scheduled flight if multiple exist
            flight = flight.iloc[[0]]

            return flight

        except Exception as e:
            raise CustomException(e, sys)