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
# pd.set_option("display.max_columns", None)
# pd.set_option("display.width", None)
# pd.set_option("display.max_colwid", None)

    # exclude_attr =   [
    #         "Machine failure",
    #         "TWF",
    #         "HDF",
    #         "PWF",
    #         "OSF",
    #         "RNF",
    #         "UDI"
    #     ]
def calculate_statistics(df, exclude_attr=None):
    """
    Show all kinds of parameters in dataset

    Parameter
    ---------
    df: pd.DataFrame

    Returns
    the description of dataset
    """
    if exclude_attr is None:
        exclude_attr = []
    statistics = df.describe().drop(columns = exclude_attr, errors = "ignore")
    return statistics

def calculate_group_statistics(df, group_column, columns, method):
    """
    Calculate grouped statstics

    Parameters
    ----------
    df : pd.DataFrame
    group_column : str
    columns : list
    method : str

    Return 
    ------
    pd.Dataframe
    """
    group = df.groupby(group_column)[columns]
    group_statistics = getattr(group, method)()
    return group_statistics

if __name__ == "__main__":
    import pandas as pd 
    from src.preprocessing.filter import machine_failure_data
    df = pd.read_csv("data/ai4i2020.csv")
    failure_df = machine_failure_data(df)
    reuslt = calculate_group_statistics(failure_df, "Type", ["Torque [Nm]", "Tool wear [min]"], "std")
    statistics = calculate_statistics(df)
    print(statistics)