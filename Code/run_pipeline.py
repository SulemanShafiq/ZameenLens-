"""Run the whole ZameenLens pipeline: clean, split, add features, compare models.

Usage:
    python run_pipeline.py zameen-updated.csv
"""
import sys
import pandas as pd

from data_cleaning import load_and_clean, split_data
from features import add_new_features
from models import trim_outliers, compare_models


def main(csv_path):
    df = load_and_clean(csv_path)
    train, test = split_data(df)
    print('Train/test:', train.shape, test.shape)

    train, test = add_new_features(train, test)
    train_t, test_t = trim_outliers(train, test)
    print('After trimming | train:', len(train_t), '| test:', len(test_t))

    results = compare_models(train_t, test_t)
    pd.options.display.float_format = '{:,.3f}'.format
    print(results)
    results.to_csv('results_python_files.csv', index=False)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'zameen-updated.csv')
