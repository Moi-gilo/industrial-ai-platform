"""
filter.py

Dataset filter functions.

Author:
Wenjie Wang

Project:
Project Atlas

Created:
2026

Version:
0.1.0
"""
import pandas as pd 

# pd.set_option("display.max_columns", None)
# pd.set_option("display.width", None)
# pd.set_option("display.max_colwid", None)


def machine_failure_data(df):
    """
    
    """
    failures = df[df["Machine failure"] == 1]
    return failures



if __name__ == "__main__":
    df = pd.read_csv("data/ai4i2020.csv")
