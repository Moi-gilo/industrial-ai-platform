"""
load_data.py

load dataset

Author:
wenjie wang
"""

import pandas as pd


def load_data(file_path):
    """
    Load csv dataset
    """

    dataframe = pd.read_csv(file_path)

    return dataframe
