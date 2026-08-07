import os
import sys
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object
from src.feature_engineering import engineer_features

class DataTransformation:

    def __init__(self):
        self.preprocessor_path = os.path.join(
            "artifacts",
            "preprocessor.pkl"
        )

    def get_data_transformer_object(self):
        try:

            numerical_columns = [

                "year",
                "month",
                "day_of_month",
                "day_of_week",

                "dep_hour",
                "dep_minute",
                "arr_hour",
                "arr_minute",
                "is_peak_hour",

                "crs_elapsed_time",
                "distance"
            ]

            categorical_columns = [
                "op_unique_carrier",
                "origin",
                "origin_state_nm",
                "dest",
                "dest_state_nm"
            ]


            num_pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(strategy="median")
                    ),
                    (
                        "scaler",
                        StandardScaler()
                    )
                ]
            )


            cat_pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(strategy="most_frequent")
                    ),
                    (
                        "one_hot_encoder",
                        OneHotEncoder(
                            handle_unknown="ignore"
                        )
                    )
                ]
            )


            preprocessor = ColumnTransformer(
                transformers=[
                    (
                        "num_pipeline",
                        num_pipeline,
                        numerical_columns
                    ),
                    (
                        "cat_pipeline",
                        cat_pipeline,
                        categorical_columns
                    )
                ]
            )


            return preprocessor


        except Exception as e:
            raise CustomException(e, sys)  

    def initiate_data_transformation(self, train_path, test_path):

        try:

            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info("Train and test data loaded")

            train_df = engineer_features(train_df)
            test_df = engineer_features(test_df)

            train_df = train_df.dropna(subset=["arr_delay"])
            test_df = test_df.dropna(subset=["arr_delay"])

            drop_columns = [

                "fl_date",
                "crs_dep_time",
                "crs_arr_time",

                "op_carrier_fl_num",
                "origin_city_name",
                "dest_city_name",

                "dep_delay",
                "dep_time",
                "wheels_off",
                "wheels_on",
                "taxi_in",
                "actual_elapsed_time",
                "air_time",

                "carrier_delay",
                "weather_delay",
                "nas_delay",
                "security_delay",
                "late_aircraft_delay",

                "cancellation_code"
            ]

            target_column = "arr_delay"


            # Separate target feature

            X_train = train_df.drop(
                columns=[target_column]
            )

            y_train = train_df[target_column]


            X_test = test_df.drop(
                columns=[target_column]
            )

            y_test = test_df[target_column]


            # Remove rows where target is missing

            train_mask = y_train.notna()

            X_train = X_train[train_mask]
            y_train = y_train[train_mask]


            test_mask = y_test.notna()

            X_test = X_test[test_mask]
            y_test = y_test[test_mask]


            # Drop unwanted columns

            X_train.drop(
                columns=drop_columns,
                inplace=True
            )

            X_test.drop(
                columns=drop_columns,
                inplace=True
            )


            logging.info("Obtaining preprocessing object")

            preprocessing_obj = self.get_data_transformer_object()


            X_train_arr = preprocessing_obj.fit_transform(X_train)

            X_test_arr = preprocessing_obj.transform(X_test)


            logging.info("Applying preprocessing object")


            save_object(
                self.preprocessor_path,
                preprocessing_obj
            )

            y_train = y_train.clip(-30, 300)
            y_test = y_test.clip(-30, 300)

            return (
                X_train_arr,
                X_test_arr,
                y_train,
                y_test
            )


        except Exception as e:
            raise CustomException(e, sys)      


   