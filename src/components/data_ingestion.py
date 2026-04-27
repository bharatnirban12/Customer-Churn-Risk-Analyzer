import os
import sys

import pandas as pd
import yaml
from dataclasses import dataclass
from typing import Optional, Dict, Any
from src.utils.logger import logging

@dataclass
class DataIngestionConfig:
    data_path: str = os.path.join("data", "raw", "Telco-Customer-Churn.csv")
    schema: Optional[Dict[str, Any]] = None

class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        self.config = config

    def load_data(self) -> pd.DataFrame:
        try:
            logging.info("Starting data ingestion process...")        

            # check file path exists
            if not os.path.exists(self.config.data_path):
                raise FileNotFoundError(
                    f"Data file not found at path: {self.config.data_path}"
                )

            # Check file format
            if not self.config.data_path.endswith(".csv"):
                raise ValueError("Invalid file format. Only CSV files are supported.")

            # Loading data
            df = pd.read_csv(self.config.data_path)

            # Dynamically coerce datatypes based on the schema if provided
            if self.config.schema and "columns" in self.config.schema:
                logging.info("Schema provided. Dynamically enforcing datatypes...")
                for col, rules in self.config.schema["columns"].items():
                    if col in df.columns:
                        if rules.get("dtype") == "numerical":
                            df[col] = pd.to_numeric(df[col], errors="coerce")
                        elif rules.get("dtype") == "categorical":
                            df[col] = df[col].astype("object")

            # Check if empty
            if df.empty:
                raise ValueError("Loaded dataset is empty.")

            logging.info(f"Data loaded successfully with shape: {df.shape}")

            return df

        except Exception as e:
            logging.error(f"Error occurred during data ingestion: {str(e)}")
            raise e

if __name__ == "__main__":
    try:
        # Loading schema dynamically
        schema_path = os.path.join(os.path.dirname(__file__), '../../src/config/schema.yaml')
        with open(schema_path, 'r') as file:
            schema = yaml.safe_load(file)
            
        config = DataIngestionConfig(schema=schema)
        data_ingestion = DataIngestion(config=config)
        df = data_ingestion.load_data()
        
        print(f"Data loading completed successfully! Shape of dataframe: {df.shape}")
        print(df.head())
    except Exception as e:
        print(f"Data Ingestion failed: {e}")