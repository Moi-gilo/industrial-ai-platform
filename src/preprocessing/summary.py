"""
summary.py

Dataset summary functions.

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

def format_section(title,content):
    """
    Show title fotmat

    Parameters
    ----------
    title: the name of column in dataset
    content: the data that has been processed

    Returns
    ------
    str
        ====================
        Title
        ====================
    report
    """
    separator = "=" * 20
    result = f"{separator}\n{title}\n{separator}\n{content}"
    return result

def generate_report(data):
    """
    Show report due to dataset

    Parameters
    data: other functios got 

    Returns
    str
        the content that has been processed
    """
    report = ""
    for column, value in data.items():
        report += f"{column:<25}{value}\n"
    return report

def dataset_summary(df):
    """
    Show basic information about a dataset

    Parameters
    ----------
    df : pandas.DataFrame

    Returns
    -------
    str
        rows and columns of dataset
    report
    """
    Rows = len(df)
    Columns = len(df.columns)
    content = (f"rows: {Rows}\n columns: {Columns}")
    return  format_section("Data Summary", content)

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
    content = generate_report(missing_value)
    return format_section("Missing Values", content)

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
    content = f"Duplicate Rows: {duplicate}"
    return format_section("Duplicated Values", content)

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
    report = generate_report(dtypes)
    return format_section("Data Type", report)

def check_parameters(df):
    """
    Show all kinds of parameters in dataset

    Parameter
    ---------
    df: pd.DataFrame

    Returns
    the description of dataset
    """
    description = df.describe()
    return description

def check_correlation(df, target):
    """
    Show the correlation between datasett

    Parameters
    ----------
    df: pd.DataFrame

    Returns
    -------
    correlation
    """
    correlation = df.corr(numeric_only = True)
    
    return correlation[target]

def machine_failure_data(df):
    """
    
    """
    failures = df[df["Machine failure"] == 1]
    return failures

def generate_failure_report(df):
    """
    Show the data that matchs the condition

    Parameters
    ----------
    df: DataFrame

    Returns
    -------
    failures_rate, average_torque, average_tool_wear
    """
    failures = machine_failure_data(df)
    failures_rate = (len(failures)/len(df)) * 100
    average_torque = failures["Torque [Nm]"].mean()
    average_tool_wear = failures["Tool wear [min]"].mean()
    return f"{failures_rate}%", average_torque, average_tool_wear

def compare_machine_type(df):
    """
    
    """
    machine_failure = machine_failure_data(df)
    type_analysis = machine_failure.groupby(["Type", "Machine failure"])[["Tool wear [min]", "Torque [Nm]"]].mean()
    return type_analysis

if __name__ == "__main__":
    df = pd.read_csv("data/ai4i2020.csv")

    # print(dataset_summary(df))
    # print()
    # print(check_missing(df))
    # print()
    # print(check_duplicate(df))
    # print()
    # print(check_dtype(df))
    # print()
    # print(check_parameters(df))
    # print()
    # print(check_correlation(df, "Machine failure")
    # print()
    # print(generate_failure_report(df))
    print(df.corr(numeric_only= True)["Machine failure"])
    print(compare_machine_type(df))