"""
Strip commas out of every CSV in a directory and write cleaned copies to an
output directory. Used to sanitize comma-formatted numeric fields before the
CSVs are parsed downstream in the flu-forecasting pipeline.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config import PROJECT_ROOT


def remove_commas_from_csvs(input_dir, output_dir):
    for file in os.listdir(input_dir):
        if file.endswith('.csv'):
            df = pd.read_csv(os.path.join(input_dir, file))
            df = df.replace(r',', '', regex=True)
            df.to_csv(os.path.join(output_dir, file), index=False)


if __name__ == '__main__':
    remove_commas_from_csvs(
        PROJECT_ROOT,
        os.path.join(PROJECT_ROOT, 'cleaned_csvs'),
    )
