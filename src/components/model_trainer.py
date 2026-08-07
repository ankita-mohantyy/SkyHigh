import os
import sys
import numpy as np

from sklearn.linear_model import LinearRegression, Ridge, Lasso

from src.exception import CustomException
from src.logger import logging
from src.utils import (
    save_object,
    evaluate_models
)

class ModelTrainer:

    def __init__(self):
        self.model_path = os.path.join(
            "artifacts",
            "model.pkl"
        )


    def initiate_model_trainer(
            self,
            X_train,
            y_train,
            X_test,
            y_test
    ):

        try:

            logging.info("Model training started")

            models = {

                "Linear Regression": LinearRegression(),

                "Ridge Regression": Ridge(),

                "Lasso Regression": Lasso()

            }

            model_report = evaluate_models(
                X_train,
                y_train,
                X_test,
                y_test,
                models
            )

            print(model_report)

            best_model_name = max(
                model_report,
                key=model_report.get
            )

            best_model_score = model_report[best_model_name]

            best_model = models[best_model_name]

            print(f"Best Model: {best_model_name}")
            print(f"Best R2 Score: {best_model_score}")

            save_object(
                self.model_path,
                best_model
            )

            return best_model_score


        except Exception as e:
            raise CustomException(e, sys)