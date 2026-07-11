"""
statistics.py

Dataset statistics functions.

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
from src.preprocessing.filter import machine_failure_data

# pd.set_option("display.max_columns", None)
# pd.set_option("display.width", None)
# pd.set_option("display.max_colwid", None)

def calculate_correlation(df):
    """
    Calculate correlation matrix

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    correlation = df.corr(numeric_only = True)
    
    return correlation

def target_correlation(df, target):
    """
    search for target in correlation matrix

    Parameters
    ----------
    df : df.DataFrame
    target : str

    Return
    ------
    Pd.DataFrame
    """
    correlation = calculate_correlation(df)
    target_result = correlation[target]
    return target_result

EXCLUDE_COLUMNS = [
    "Machine failure",
    "OSF",
    "RNF",
    "HDF",
    "PWF",
    "TWF"
]

def select_correlation(df, target, exclude_columns, top_n):
    """
    Filter top_n data in the target_correlation

    Parameters
    ----------
    df : pd.DataFrame
    target : str
    exclude_columns : str
    top_n : number

    Return
    ------
    Pd.DataFrame
    """
    target_result = target_correlation(df, target)
    ranked_result = target_result.sort_values(ascending = False)
    features = ranked_result.drop(exclude_columns, errors="ignore")
    top_features = features.head(top_n)
    return top_features




if __name__ == "__main__":
    df = pd.read_csv("data/ai4i2020.csv")

    target_result = select_correlation(df, "Machine failure", EXCLUDE_COLUMNS, 4)
    print(target_result)
