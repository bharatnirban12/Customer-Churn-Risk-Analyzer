import sys
import yaml
import pandas as pd
from dataclasses import dataclass
from typing import Dict, Any, Tuple
import os

from src.utils.logger import logging


@dataclass
class DataValidationConfig:
    schema: Dict[str, Any]

class DataValidation:
    def __init__(self, config: DataValidationConfig):
        self.config = config

    def validate(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, dict[str, Any]]:
        
        try:
            logging.info("Starting data validation process...")
            
            report = {
                "missing_columns":[],
                "unexpected_columns":[],
                "dtype_mismatch":[],
                "missing_values":{},
                "constraint_violation": []
            }
    
            schema_columns = self.config.schema["columns"]

            # column validation
            df_columns = set(df.columns)
            expected_columns = set(schema_columns.keys())

            report["missing_columns"] = list(expected_columns - df_columns)
            report["unexpected_columns"] = list(df_columns -expected_columns)

            if report["missing_columns"]:
                raise ValueError(f"Missing columns: {report['missing_columns']}")

            # data type validation
            for col, rules in schema_columns.items():
                expected_dtype = rules["dtype"]

                if col in df.columns:

                    # Numerical columns
                    if expected_dtype == "numerical":
                        if not pd.api.types.is_numeric_dtype(df[col]):
                            
                            try:
                                df[col] = pd.to_numeric(df[col], errors="coerce")
                                logging.info(f"Converted column '{col}' to numeric.")
                                
                                # check NANs introduced
                                null_count = df[col].isnull().sum()
                                if null_count > 0:
                                    logging.warning(
                                        f"{col} has {null_count} missing values after conversion."
                                    )

                            except Exception:
                                report["dtype_mismatch"].append(col)
                    
                    # Categorical columns
                    elif expected_dtype == "categorical":
                        if not (
                            pd.api.types.is_object_dtype(df[col]) or
                            pd.api.types.is_categorical_dtype(df[col])
                        ):
                            try:
                                df[col] = df[col].astype("object")
                                logging.info(f"Column '{col}' converted to categorical.")
                            except Exception:
                                report["dtype_mismatch"].append(col)

            if report["dtype_mismatch"]:
                raise ValueError(f"Dtype mismatch found: {report['dtype_mismatch']}")


            # missing values check
            for col in df.columns:
                null_count = df[col].isnull().sum()
                if null_count > 0:
                    report["missing_values"][col] = int(null_count)

            # constraint validation
            for col, rules in schema_columns.items():
                if "allowed_values" in rules:
                    invalid_values = df[~df[col].isin(rules["allowed_values"])][col].unique()

                    if len(invalid_values) > 0:
                        report["constraint_violation"].append({
                            "column": col,
                            "invalid_values": invalid_values.tolist()
                        })

            if report["constraint_violation"]:
                raise ValueError(f"Constraint violation found: {report['constraint_violation']}")

            logging.info("Data validation completed successfully!")
            
            return df, report

        except Exception as e:
            logging.error(f"Error occurred during data validation: {str(e)}")
            raise e


if __name__ == "__main__":
    try:
        schema_path = os.path.join(os.path.dirname(__file__), '../../src/config/schema.yaml')
        with open(schema_path, 'r') as file:
            schema = yaml.safe_load(file)
            
        config = DataValidationConfig(schema=schema)
        data_validation = DataValidation(config=config)

        from src.components.data_ingestion import DataIngestion, DataIngestionConfig
        
        ingestion_config = DataIngestionConfig(schema=schema)
        data_ingestion = DataIngestion(config=ingestion_config)
        df = data_ingestion.load_data()
        df, report = data_validation.validate(df)
        
        print("Data validation completed successfully!")
        print("Validation Report:")
        for key, value in report.items():
            print(f"  {key}: {value}")
            
    except Exception as e:
        print(f"Data validation failed: {e}")