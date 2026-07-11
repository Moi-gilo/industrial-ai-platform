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

def check_missing(df):
    """
    Show missing values in the dataset

    Parameters
    ----------
    df : pandas.DataFrame

    Returns
    -------
    str
        Formatted missing value
    report
    """
    missing_value = df.isnull().sum()
    return missing_value

def check_duplicate(df):
    """
    Show duplicated values in the dataset

    Parameters
    ----------
    df : pandas.DataFrame

    Returns
    -------
    str
        Formatted duplicated values
    report
    """
    duplicate = df.duplicated().sum()
    return duplicate

def check_dtype(df):
    """
    Show the type of data in the dataset

    Parameters
    ----------
    df : pandas.DataFrame

    Returns
    -------
    str
        Formatted dtype
    reportt
    """
    dtypes = df.dtypes
    return dtypes

if __name__ == "__main__":
    df = pd.read_csv("data/ai4i2020.csv")
