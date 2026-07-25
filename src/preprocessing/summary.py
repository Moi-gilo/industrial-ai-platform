"""
summary.py

Project:
Industrial AI Platform

Summary functions.

Author:
wenjie wang
"""

def print_summary(
        quality_result,
        overview_result,
        statistics_result,
        selected_features
):
    """
    Print all analysis results.
    """

    print("=" * 60)
    print("Data Quality")
    print(quality_result)
    print("=" * 60)
    print("Overview")
    print(overview_result)
    print("=" * 60)
    print("Statistics")
    print(statistics_result)
    print("=" * 60)
    print("TOP Features")
    print(selected_features)