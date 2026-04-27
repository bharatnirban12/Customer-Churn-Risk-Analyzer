import os
import sys

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Tuple

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import joblib

from src.utils.logger import logging


@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path : str

class DataTransformation:
    def __init__(self, config: DataTransformationConfig):
        self.config = config
    
    def feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            logging.info("Starting feature engineering...")
        
            df = df.copy()

            df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

            # Tenure group
            df['tenure_group'] = pd.cut(df['tenure'], bins=[0, 12, 24, 48, 60, 100], labels=["0-1yr", "1-2yr", "2-4yr", "4-5yr", "5yr+"])
            
            # Avg Monthly spend
            df['avg_monthly_spend'] = df['TotalCharges'] / (df['tenure'] + 1)

            # contract Risk
            df["is_month_to_month"] = (
                df["Contract"] == "Month-to-month"
            ).astype(int)

           # Strategy: A customer is high value if they have already generated a lot of revenue (Top 25% TotalCharges)
           # OR if they are a high monthly spender who is locked into a long-term contract (low flight risk).
            HIGH_VALUE_TOTAL_CHARGES = 3794.74    # 75th pct from training data
            HIGH_VALUE_MONTHLY_CHARGES = 89.85    # 75th pct from training data

            df["is_high_value"] = (
                (df["TotalCharges"] > HIGH_VALUE_TOTAL_CHARGES) | 
                ((df["MonthlyCharges"] > HIGH_VALUE_MONTHLY_CHARGES) & (df["tenure"] > 12))
            ).astype(int)


            # Number of services
            service_cols = [
                "PhoneService", "MultipleLines", "InternetService",
                "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies"
            ]

            df["num_services"] = df[service_cols].apply(
                lambda x: sum(x == "Yes"), axis=1
            )

            logging.info("Feature engineering completed successfully.")

            return df

        except Exception as e:
            logging.error(f"Feature engineering failed: {str(e)}")
            raise

    # PREPROCESSOR

    def get_preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        
        try:
            logging.info("Starting preprocessing pipeline creation...")
            
            num_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
            cat_features = X.select_dtypes(include=["object"]).columns.tolist()

            logging.info(f"Numerical features : {num_features}")
            logging.info(f"Categorical features : {cat_features}")

            # Numerical pipeline
            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]
            )

            # Categorical pipeline
            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))
                ]
            )

            # Combine pipelines
            preprocessor = ColumnTransformer(
                transformers=[
                    ("num", num_pipeline, num_features),
                    ("cat", cat_pipeline, cat_features)
                ]
            )

            logging.info("Preprocessing pipeline created successfully.")
            return preprocessor

        except Exception as e:
            logging.error(f"Error during preprocessing pipeline creation: {str(e)}")
            raise

    # TRANSFORM DATA
    def transform_data(self, X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:

        try:
            logging.info("Starting data Transformation...")

            preprocessor = self.get_preprocessor(X_train)

            X_train_transformed = preprocessor.fit_transform(X_train)
            X_test_transformed = preprocessor.transform(X_test)

            logging.info("Data transformation completed.")

            os.makedirs(os.path.dirname(self.config.preprocessor_obj_file_path), exist_ok=True)
            joblib.dump(preprocessor, self.config.preprocessor_obj_file_path)
            logging.info(F"Preprocessor saved at {self.config.preprocessor_obj_file_path}")

            return X_train_transformed, X_test_transformed
        
        except Exception as e:
            logging.error(f"Error during data transformation: {str(e)}")
            raise



if __name__ == "__main__":
    import yaml
    try:
        from src.components.data_ingestion import DataIngestion, DataIngestionConfig
        from src.components.model_trainer import ModelTrainer, ModelTrainerConfig

        # Load schema for Ingestion to correctly map data
        schema_path = os.path.join(os.path.dirname(__file__), '../../src/config/schema.yaml')
        with open(schema_path, 'r') as file:
            schema = yaml.safe_load(file)
            
        # cleaned dataframe
        ingestion_config = DataIngestionConfig(schema=schema)
        data_ingestion = DataIngestion(config=ingestion_config)
        df = data_ingestion.load_data()
        
        # Test Trainer Split
        trainer_config = ModelTrainerConfig()
        model_trainer = ModelTrainer(config=trainer_config)
        
        X_train, X_test, y_train, y_test = model_trainer.split_data(df)
        
        # Test Transformation
        from src.utils.common import read_yaml
        config_path = os.path.join(os.path.dirname(__file__), '../../src/config/config.yaml')
        app_config = read_yaml(config_path)
        
        preprocessor_path = os.path.join(os.path.dirname(__file__), '../../', app_config['data_transformation']['preprocessor_obj_file_path'])
        
        transformation_config = DataTransformationConfig(
            preprocessor_obj_file_path=preprocessor_path
        )
        data_transformation = DataTransformation(config=transformation_config)
        
        X_train_transformed, X_test_transformed = data_transformation.transform_data(X_train, X_test)
        
        print("\nData Transformation Test Successful!")
        print(f"X_train_transformed shape: {X_train_transformed.shape}")
        print(f"X_test_transformed shape: {X_test_transformed.shape}")
        print(f"Preprocessor saved at: {transformation_config.preprocessor_obj_file_path}")
        
    except Exception as e:
        print(f"Testing DataTransformation failed: {e}")