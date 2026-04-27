import sys
import numpy as np
from dataclasses import dataclass
from typing import Dict, Any

from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix)

import joblib
import os
import sys

from src.utils.logger import logging


@dataclass
class ModelEvaluationConfig:
    model_path: str 

class ModelEvaluation:
    def __init__(self, config: ModelEvaluationConfig):
        self.config = config

    def evaluate(
        self, 
        X_test,
        y_test
    ) -> Dict[str, Any]:

        try:
            logging.info("Starting model evaluation...")

            if not os.path.exists(self.config.model_path):
                raise FileNotFoundError(f"Model not found at {self.config.model_path}")
            
            model = joblib.load(self.config.model_path)

            y_pred_proba = model.predict_proba(X_test)[:, 1]
            y_pred = (y_pred_proba >= 0.3).astype(int)

            # Metrics
            cm = confusion_matrix(y_test, y_pred)
            tn, fp, fn, tp = cm.ravel()

            metrics = {
                "precision": precision_score(y_test, y_pred),
                "recall": recall_score(y_test, y_pred),
                "f1": f1_score(y_test, y_pred),
                "roc_auc": roc_auc_score(y_test, y_pred_proba),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp)
            }

            logging.info(f"Evaluation metrics: {metrics}")

            logging.info("\n Threshold Optimization")  

            best_threshold = 0.5
            best_score = 0

            for t in np.arange(0.1, 0.9, 0.05):
                preds = (y_pred_proba >= t).astype(int)
                
                
                precision_t = precision_score(y_test, preds)
                recall_t = recall_score(y_test, preds)

                score = 0.6 * recall_t + 0.4 * precision_t

                logging.info(f"Threshold: {t:.2f} | Precision: {precision_t:.4f} | Recall: {recall_t:.4f}")

                if score > best_score:
                    best_score = score
                    best_threshold = t

            logging.info(f"Best threshold: {best_threshold} with F1-score: {best_score}")

            return metrics
        
        
        
        except Exception as e:
            logging.error(f"Error during model evaluation: {str(e)}")
            raise e


if __name__ == "__main__":
    import yaml
    try:
        from src.components.data_ingestion import DataIngestion, DataIngestionConfig
        from src.components.data_transformation import DataTransformation, DataTransformationConfig
        from src.components.model_trainer import ModelTrainer, ModelTrainerConfig
        
        # 1. Load Schema for DataIngestion
        schema_path = os.path.join(os.path.dirname(__file__), '../../src/config/schema.yaml')
        with open(schema_path, 'r') as file:
            schema = yaml.safe_load(file)
            
        # 2. Ingest Data
        ingestion_config = DataIngestionConfig(schema=schema)
        data_ingestion = DataIngestion(config=ingestion_config)
        df = data_ingestion.load_data()
        
        # 3. Feature Engineering (BEFORE split)
        transformation_config = DataTransformationConfig(
            preprocessor_obj_file_path=os.path.join(os.path.dirname(__file__), '../../artifacts/preprocessor/preprocessor.pkl')
        )
        data_transformation = DataTransformation(config=transformation_config)
        df = data_transformation.feature_engineering(df)
        
        # 4. Train Test Split
        trainer_config = ModelTrainerConfig()
        model_trainer = ModelTrainer(config=trainer_config)
        X_train, X_test, y_train, y_test = model_trainer.split_data(df)
        
        # 5. Transform Data (reuse data_transformation)
        _, X_test_transformed = data_transformation.transform_data(X_train, X_test)
        
        # 6. Evaluate Model
        model_path = os.path.join(os.path.dirname(__file__), '../../artifacts/model_trainer/grid_search_best_model.pkl')
        if not os.path.exists(model_path):
             model_path = os.path.join(os.path.dirname(__file__), '../../artifacts/model/model.pkl')
             
        evaluator = ModelEvaluation(ModelEvaluationConfig(model_path=model_path))
        metrics = evaluator.evaluate(X_test_transformed, y_test)
        
        print("\n--- Final Evaluation Metrics ---")
        for k, v in metrics.items():
            print(f"  {k}: {v}")
            
    except Exception as e:
        print(f"Testing ModelEvaluation failed: {e}")
