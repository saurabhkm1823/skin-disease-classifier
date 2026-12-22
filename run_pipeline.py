"""
Runs the full pipeline end to end: download -> prepare -> train -> export.

Usage:
    python run_pipeline.py
"""

from src import download_data, export_model, prepare_dataset, train

if __name__ == "__main__":
    download_data.load_kaggle_credentials()
    download_data.download_dataset()
    download_data.print_structure()

    prepare_dataset.create_output_dirs()
    prepare_dataset.split_and_copy()

    train.train()

    export_model.export()
