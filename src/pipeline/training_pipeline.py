import os
import sys

from src.utils.logger import logging
from src.utils.common import read_yaml

from src.components.data_ingestion import DataIngestion, DataIngestionConfig
from src.components.data_validation import DataValidation, DataValidationConfig
from src.components.data_transformation import DataTransformation, DataTransformationConfig
from src.components.model_trainer import ModelTrainer, ModelTrainerConfig
from src.components.model_evaluation import ModelEvaluation, ModelEvaluationConfig


class TrainingPipeline:

    def __init__(self):
        self.config = read_yaml("src/config/config.yaml")

    def run_pipeline(self):
        try:
            logging.info("Starting Training Pipeline...")

            # 1. DATA INGESTION
            ingestion_config = DataIngestionConfig(
                data_path=self.config["data_ingestion"]["data_path"]
            )
            data_ingestion = DataIngestion(ingestion_config)
            df = data_ingestion.load_data()

            # 2. DATA VALIDATION
            validation_config = DataValidationConfig(
                schema=read_yaml("src/config/schema.yaml")
            )
            data_validation = DataValidation(validation_config)

            df, validation_report = data_validation.validate(df)
            logging.info(f"Validation Report: {validation_report}")

            # 3. TRAIN-TEST SPLIT
            trainer_config = ModelTrainerConfig(
                test_size=self.config["model_trainer"]["test_size"],
                random_state=self.config["model_trainer"]["random_state"],
                model_output_path="artifacts/model/model.pkl"
            )
            model_trainer = ModelTrainer(trainer_config)

            X_train, X_test, y_train, y_test = model_trainer.split_data(df)

            # 4. DATA TRANSFORMATION
            transformation_config = DataTransformationConfig(
                preprocessor_obj_file_path=self.config["data_transformation"]["preprocessor_obj_file_path"]
            )
            data_transformation = DataTransformation(transformation_config)

            X_train_transformed, X_test_transformed = data_transformation.transform_data(
                X_train, X_test
            )

            # 5. MODEL TRAINING
            model = model_trainer.train_and_select_best_model(
                X_train_transformed,
                X_test_transformed,
                y_train,
                y_test
            )

            # 6. MODEL EVALUATION
            evaluation_config = ModelEvaluationConfig(
                model_path="artifacts/model/model.pkl"
            )
            evaluator = ModelEvaluation(evaluation_config)

            metrics = evaluator.evaluate(X_test_transformed, y_test)

            logging.info(f"Final Metrics: {metrics}")

            logging.info(" Training Pipeline Completed Successfully!")

            return metrics

        except Exception as e:
            logging.error(f"Training Pipeline Failed: {str(e)}")
            raise


# ENTRY POINT   
if __name__ == "__main__":
    try:
        pipeline = TrainingPipeline()
        results = pipeline.run_pipeline()

        print("\n FINAL RESULTS:")
        for k, v in results.items():
            print(f"{k}: {v}")

    except Exception as e:
        print(f"Pipeline execution failed: {e}")