import sys
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Tuple, Dict, Any


import joblib
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from xgboost import XGBClassifier  
import os
import sys

from src.utils.logger import logging

@dataclass
class ModelTrainerConfig:
    test_size: float = 0.2
    random_state: int = 42
    model_output_path : str = 'artifacts/model/model.pkl'


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig):
        self.config = config

    def split_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        try:
            logging.info("Starting train-test split...")

            if "customerID" in df.columns:
                df = df.drop(columns=['customerID'])

            if "Churn" not in df.columns:
                raise ValueError("Target column 'churn' not found.")

            df ["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

            if df["Churn"].isnull().any():
                raise ValueError("Missing values found in target column.")

            X = df.drop(columns=["Churn"])
            y = df["Churn"]             

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=self.config.test_size, random_state=self.config.random_state, stratify=y
            )

            logging.info("Train-test split completed successfully.")
            return X_train, X_test, y_train, y_test

        except Exception as e:
            logging.error(f"Error during train-test split: {str(e)}")
            raise e
    
    
    
    # MODEL TRAINING
    def get_models_and_params(self) -> Dict[str, Dict[str, Any]]:
        try:
            models = {
                "logistic_regression": LogisticRegression(max_iter=1000,class_weight="balanced", random_state=42),
                "random_forest": RandomForestClassifier(class_weight="balanced", random_state=42),
                "xgboost": XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)
            }

            params = {
                "logistic_regression": {
                    "C": [0.01, 0.1, 1, 10]
                },
                "random_forest": {
                    "n_estimators": [100, 200],
                    "max_depth": [5, 10, None]
                },
                "xgboost": {
                    "n_estimators": [100, 200],
                    "learning_rate": [0.01, 0.1],
                    "max_depth": [3, 6]
                }
            }

            return {"models": models, "params": params}

        except Exception as e:
            logging.error(f"Model config error: {str(e)}")
            raise e

    def train_and_select_best_model(
    self,
    X_train,
    X_test,
    y_train,
    y_test
    ):
        try:
            logging.info("Starting advanced model training...")

            # Handle Class Imbalance
            scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])

            logging.info(f"scale_pos_weight: {scale_pos_weight}")

            # Models with imbalance handling
            models = {
                "logistic_regression": LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced"
                ),
                "random_forest": RandomForestClassifier(
                    class_weight="balanced"
                ),
                "xgboost": XGBClassifier(
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="logloss",
                    use_label_encoder=False
                )
            }

            # Expanded Hyperparameter Space
            params = {
                "logistic_regression": {
                    "C": [0.01, 0.1, 1, 10, 50]
                },
                "random_forest": {
                    "n_estimators": [100, 200, 300],
                    "max_depth": [5, 10, 20, None],
                    "min_samples_split": [2, 5]
                },
                "xgboost": {
                    "n_estimators": [100, 200, 300],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "max_depth": [3, 5, 7],
                    "subsample": [0.8, 1.0],
                    "colsample_bytree": [0.8, 1.0]
                }
            }

            best_model = None
            best_score = -np.inf
            best_model_name = ""

            model_results = []

            mlflow.set_experiment("customer_churn_prediction")

            # Training Loop
            for model_name in models:
                logging.info(f"\n Training {model_name}...")

                with mlflow.start_run(run_name=f"improved_{model_name}"):

                    search = RandomizedSearchCV(
                        models[model_name],
                        params[model_name],
                        n_iter=10,
                        cv=5,
                        scoring="roc_auc",
                        verbose=2,
                        n_jobs=-1,
                        random_state=42
                    )

                    search.fit(X_train, y_train)

                    best_estimator = search.best_estimator_

                    # Probability Calibration
                    calibrated_model = CalibratedClassifierCV(
                        best_estimator,
                        cv=3,
                        method="sigmoid"
                    )

                    calibrated_model.fit(X_train, y_train)

                    # Evaluate
                    y_pred_proba = calibrated_model.predict_proba(X_test)[:, 1]
                    roc_auc = roc_auc_score(y_test, y_pred_proba)

                    # Log MLflow
                    mlflow.log_params(search.best_params_)
                    mlflow.log_metric("roc_auc", roc_auc)
                    mlflow.sklearn.log_model(calibrated_model, "model")

                    model_results.append({
                        "model": model_name,
                        "roc_auc": roc_auc,
                        "params": search.best_params_
                    })

                    logging.info(f"{model_name} ROC-AUC: {roc_auc:.4f}")
                    logging.info(f"{model_name} Params: {search.best_params_}")

                    if roc_auc > best_score:
                        best_score = roc_auc
                        best_model = calibrated_model
                        best_model_name = model_name

            # Print Comparison
            logging.info("\n MODEL COMPARISON SUMMARY:")
            for r in model_results:
                logging.info(
                    f"{r['model']} | ROC-AUC: {r['roc_auc']:.4f} | Params: {r['params']}"
                )

            # Save Best Model
            os.makedirs(os.path.dirname(self.config.model_output_path), exist_ok=True)
            joblib.dump(best_model, self.config.model_output_path)

            logging.info(f"\n Best model: {best_model_name} | ROC-AUC: {best_score:.4f}")
            logging.info(f"Model saved at: {self.config.model_output_path}")

            return best_model

        except Exception as e:
            logging.error(f"Advanced training failed: {str(e)}")
            raise e



if __name__ == "__main__":
    try:
        from src.components.data_ingestion import DataIngestion, DataIngestionConfig
        from src.utils.common import read_yaml
        import yaml

        # Load config
        config_path = os.path.join(os.path.dirname(__file__), '../../src/config/config.yaml')
        app_config = read_yaml(config_path)
        schema_path = os.path.join(os.path.dirname(__file__), '../../src/config/schema.yaml')
        with open(schema_path, 'r') as file:
            schema = yaml.safe_load(file)

        # Ingest data
        ingestion_config = DataIngestionConfig(schema=schema)
        data_ingestion = DataIngestion(config=ingestion_config)
        df = data_ingestion.load_data()

        # Feature Engineering
        from src.components.data_transformation import DataTransformation, DataTransformationConfig
        preprocessor_path = os.path.join(os.path.dirname(__file__), '../../', app_config['data_transformation']['preprocessor_obj_file_path'])
        transformation_config = DataTransformationConfig(preprocessor_obj_file_path=preprocessor_path)
        data_transformation = DataTransformation(config=transformation_config)
        df = data_transformation.feature_engineering(df)

        # Split data
        trainer_config = ModelTrainerConfig()
        model_trainer = ModelTrainer(config=trainer_config)
        X_train, X_test, y_train, y_test = model_trainer.split_data(df)

        # Transform data
        X_train_transformed, X_test_transformed = data_transformation.transform_data(X_train, X_test)

        # Train model
        best_model = model_trainer.train_and_select_best_model(X_train_transformed, X_test_transformed, y_train, y_test)

        print("\nModel Training Test Successful!")
        print(f"Best model: {type(best_model).__name__}")
        print(f"Model saved at: {trainer_config.model_output_path}")

    except Exception as e:
        print(f"Testing ModelTrainer failed: {e}")
