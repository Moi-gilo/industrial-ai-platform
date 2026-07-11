import pandas as pd

from src.analysis.correlation import select_correlation
from src.analysis.statistics import calculate_statistics
from src.preprocessing.quality import check_missing, check_duplicate
from src.preprocessing.filter import machine_failure_data

def main():
    df = pd.read_csv("data/ai4i2020.csv")
    machine_failure_data_df = machine_failure_data(df)

    missing_result = check_missing(df)
    duplicate_result = check_duplicate(df)
    statistics_result = calculate_statistics(machine_failure_data_df)
    


    selected_features = select_correlation(
        df,
        "Machine failure",
        [
            "Machine failure",
            "TWF",
            "HDF",
            "PWF",
            "OSF",
            "RNF",
            "UDI"
        ],
        5
    )

    print(f"Missing values: \n{missing_result}")
    print(f"\nDuplicate rows: \n{duplicate_result}")
    print(f"\nStatistics: \n{statistics_result}")
    print(f"\nSelected_features: \n{selected_features}")

if __name__ == "__main__":
    main()