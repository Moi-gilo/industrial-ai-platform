"""
quality.py

Dataset check functions.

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

def missing_summary(df):
    """
    Show missing values in the dataset

    Parameters
    ----------
    df : pandas.DataFrame

    Returns
    -------
    dict
        Missing values summary
    """
    missing_counts = df.isnull().sum()
    total_missing_value = missing_counts.sum()
    total_cells = df.shape[0] * df.shape[1]
    missing_rate = round((total_missing_value / total_cells), 2)
    return {
        "total_missing": int(total_missing_value),
        "missing_columns" : int((missing_counts > 0).sum()),
        "missing_rate" : missing_rate
    }

def duplicate_summary(df):
    """
    Show duplicated values in the dataset

    Parameters
    ----------
    df : pandas.DataFrame

    Returns
    -------
    dict
        Duplicated values summary
    """
    duplicate_rows = df.duplicated().sum()
    total_rows = df.shape[0]
    duplicate_rate = round((duplicate_rows / total_rows), 2)
    return {
        "duplicate_rows": int(duplicate_rows),
        "duplicate_rate": float(duplicate_rate)
    }

def dtype_summary(df):
    """
    Show the type of data in the dataset

    Parameters
    ----------
    df : pandas.DataFrame

    Returns
    -------
    dict
        Data type summary
    """
    dtypes = df.dtypes.astype(str).to_dict()
    numeric_columns = len(df.select_dtypes(include = "number").columns)
    categorical_columns = len(df.select_dtypes(exclude = "number").columns)
    return {
        "column_dtypes": dtypes,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns
    }

def quality_summary(df):
    """
    Show overall data quality summary.

    Parameters
    ----------
    df : pandas.DataFrame

    Returns
    -------
    dict
        Overall data quality summary.
    """
    missing = missing_summary(df)
    duplicate = duplicate_summary(df)
    dtype = dtype_summary(df)
    return {
        "missing": missing,
        "duplicate": duplicate,
        "dtype": dtype
    }


if __name__ == "__main__":
    df = pd.read_csv("data/ai4i2020.csv")
    result = quality_summary(df)
    print(result)