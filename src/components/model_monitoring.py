# File: src/components/model_monitoring.py

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
import sys
import os

from src.utils.logger import logging


class DriftDetector:

    def detect_data_drift(self, reference_df: pd.DataFrame, current_df: pd.DataFrame):
        try:
            logging.info("Checking data drift...")

            drift_report = {}

            for col in reference_df.columns:
                if pd.api.types.is_numeric_dtype(reference_df[col]):

                    stat, p_value = ks_2samp(
                        reference_df[col].dropna(),
                        current_df[col].dropna()
                    )

                    drift_report[col] = {
                        "p_value": p_value,
                        "drift_detected": p_value < 0.05
                    }

            logging.info("Data drift check completed.")

            return drift_report

        except Exception as e:
            logging.error(f"Data drift detection failed: {str(e)}")
            raise


    def detect_prediction_drift(self, y_pred_ref, y_pred_current):
        try:
            logging.info("Checking prediction drift...")

            stat, p_value = ks_2samp(y_pred_ref, y_pred_current)

            drift = p_value < 0.05

            logging.info(f"Prediction drift detected: {drift}")

            return {
                "p_value": p_value,
                "drift_detected": drift
            }

        except Exception as e:
            logging.error(f"Prediction drift detection failed: {str(e)}")
            raise


if __name__ == "__main__":
    try:
        from src.components.data_ingestion import DataIngestion, DataIngestionConfig


        # Load reference (old) data
        ingestion_config = DataIngestionConfig(
            data_path="data/raw/Telco-Customer-Churn.csv"
        )
        ingestion = DataIngestion(config=ingestion_config)

        df_ref = ingestion.load_data()


        # Simulate new incoming data
        df_current = ingestion.load_data().sample(frac=0.8, random_state=42)

        detector = DriftDetector()

        # DATA DRIFT
        data_drift = detector.detect_data_drift(df_ref, df_current)

        print("\n Data Drift Report:")
        for col, result in data_drift.items():
            print(f"{col}: {result}")


        # PREDICTION DRIFT (SIMULATED)
        y_pred_ref = np.random.rand(len(df_ref))
        y_pred_current = np.random.rand(len(df_current))

        pred_drift = detector.detect_prediction_drift(
            y_pred_ref,
            y_pred_current
        )

        print("\n Prediction Drift:")
        print(pred_drift)

    except Exception as e:
        print(f"Monitoring test failed: {e}")