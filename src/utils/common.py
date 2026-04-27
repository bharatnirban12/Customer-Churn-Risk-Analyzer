import yaml
import os
import sys

from src.utils.logger import logging


def read_yaml(file_path: str) -> dict:
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"YAML file not found: {file_path}")

        with open(file_path, "r") as file:
            content = yaml.safe_load(file)

        logging.info(f"YAML file loaded: {file_path}")
        return content

    except Exception as e:
        logging.error(f"Error reading YAML file: {str(e)}")
        raise e


if __name__ == "__main__":
    try:
        config_path = os.path.join(os.path.dirname(__file__), '../../src/config/config.yaml')
        config_content = read_yaml(config_path)
        
        print("\nConfig successfully loaded:")
        print("----------------------------")
        print(yaml.dump(config_content, default_flow_style=False))
    except Exception as e:
        print(f"Failed to read config: {e}")
