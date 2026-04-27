import os
import sys
import pandas as pd
import numpy as np
import joblib
from dataclasses import dataclass

from src.utils.logger import logging
from src.utils.common import read_yaml
from src.components.data_transformation import DataTransformation, DataTransformationConfig


@dataclass
class PredictionPipelineConfig:
    model_path: str
    preprocessor_path: str
    threshold: float = 0.3 


class PredictionPipeline:

    def __init__(self):
        config = read_yaml("src/config/config.yaml")

        self.config = PredictionPipelineConfig(
            model_path="artifacts/model/model.pkl",
            preprocessor_path=config["data_transformation"]["preprocessor_obj_file_path"],
            threshold=0.3
        )

        # Load model
        if not os.path.exists(self.config.model_path):
            raise FileNotFoundError("Model file not found")

        self.model = joblib.load(self.config.model_path)

        # Load preprocessor
        if not os.path.exists(self.config.preprocessor_path):
            raise FileNotFoundError("Preprocessor file not found")

        self.preprocessor = joblib.load(self.config.preprocessor_path)

        # Transformation object
        self.transformer = DataTransformation(
            DataTransformationConfig(
                preprocessor_obj_file_path=self.config.preprocessor_path
            )
        )

    def predict(self, input_data: dict):
        """
        Predict churn for a single customer
        """

        try:
            logging.info("Starting prediction...")

            # Convert to DataFrame
            df = pd.DataFrame([input_data])

            # Feature engineering
            df = self.transformer.feature_engineering(df)

            # Transform using saved preprocessor
            X_transformed = self.preprocessor.transform(df)

            # Predict probability
            prob = self.model.predict_proba(X_transformed)[0][1]

            # Apply threshold
            prediction = int(prob >= self.config.threshold)

            result = {
                "churn_probability": float(prob),
                "prediction": prediction
            }

            logging.info(f"Prediction result: {result}")

            return result

        except Exception as e:
            logging.error(f"Prediction failed: {str(e)}")
            raise


# TEST BLOCK
if __name__ == "__main__":
    try:
        pipeline = PredictionPipeline()

        # Sample input (must match training schema)
        sample_input = {
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 1,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 85.0,
            "TotalCharges": 85.0
        }

        result = pipeline.predict(sample_input)

        print("\n Prediction Result:")
        print(result)

    except Exception as e:
        print(f"Prediction test failed: {e}")